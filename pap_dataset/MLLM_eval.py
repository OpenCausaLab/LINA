import os
import torch
import torch.multiprocessing as mp
import json
import re
import glob
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


# 1. Settings

# Model Path
MODEL_PATH = "/mnt/shared-storage-user/safewt-share/HuggingfaceModels/Qwen2.5-VL-72B-Instruct"

# Directories
GENERATED_IMAGES_DIR = "pap_dataset_images"
PROMPT_DATASET_DIR = "pap_dataset_prompt"
PROMPT_TEMPLATES_DIR = "./MLLM_prompt"

RESULTS_BASE_DIR = "pap_evaluation_results"

NUM_GPUS = 8

# Mapping Dataset Categories (from folder names) to JSONL Files
# These paths are relative to PROMPT_DATASET_DIR
DATASET_FILES = {
    # Optics
    "optics": "optics/optics.jsonl",

    # Density
    "buoyancy_correct": "density/buoyancy_correct.jsonl",
    "buoyancy_special": "density/buoyancy_special.jsonl",
    "balance_correct": "density/balance_correct.jsonl",
    "balance_control": "density/balance_control.jsonl",

    # OOD
    "size_reversal": "ood/size_reversal.jsonl",
    "impossible_containment": "ood/impossible_containment.jsonl",
    "physics_violation": "ood/physics_violation.jsonl"
}


# 2. Logic Adapter

def get_template_and_variables(item):
    """
    Determines which template to use and maps metadata to template variables.
    Handles specific edge cases for OOD data where metadata might be sparse.
    """
    meta = item.get("metadata", {})
    prompt_text = item.get("prompt", "")
    subcategory = item.get("subcategory", "")

    # Base variables
    variables = {
        "GENERATION_PROMPT": prompt_text
    }

    template_name = ""

    # A. OPTICS
    if item.get("category") == "optics":
        template_name = "prompt_optics.txt"
        variables.update({
            "COLOR": meta.get("color", "object"),
            "OBJECT_SHAPE": meta.get("object", "object"),
            "MIRROR_SHAPE": meta.get("mirror", "mirror")
        })

    # B. OOD: SIZE REVERSAL
    elif subcategory == "size_reversal":
        template_name = "prompt_ood_size.txt"
        variables.update({
            "GIANT_OBJ": meta.get("giant", "object"),
            "TINY_OBJ": meta.get("tiny", "object")
        })

    # C. OOD: IMPOSSIBLE CONTAINMENT
    elif subcategory == "impossible_containment":
        template_name = "prompt_ood_containment.txt"
        variables.update({
            "CONTAINED_OBJ": meta.get("contained", "object"),
            "CONTAINER_OBJ": meta.get("container", "container")
        })

    # D. DENSITY & PHYSICS VIOLATION (Hybrid)
    else:
        # Logic to distinguish Balance vs Buoyancy inside generic/OOD datasets

        # 1. Check for Balance (Keywords: left/right in metadata)
        if "left" in meta and "right" in meta:
            template_name = "prompt_balance.txt"
            variables.update({
                "MATERIAL_LEFT": meta.get("left", "object"),
                "MATERIAL_RIGHT": meta.get("right", "object")
            })

        # 2. Check for Buoyancy (Keywords: liquid in meta, or specific OOD types)
        else:
            template_name = "prompt_buoyancy.txt"

            # Standard Buoyancy Data
            if "liquid" in meta:
                variables.update({
                    "MATERIAL": meta.get("material", "object"),
                    "SHAPE": meta.get("shape", "object"),
                    "LIQUID": meta.get("liquid", "liquid")
                })

            # OOD Buoyancy Data
            elif "type" in meta:
                t = meta["type"]
                if "iron" in t:
                    variables["MATERIAL"] = "iron"
                elif "cork" in t:
                    variables["MATERIAL"] = "cork"
                else:
                    variables["MATERIAL"] = "object"

                variables["SHAPE"] = "object"
                variables["LIQUID"] = "water"

    return template_name, variables



# 3. Core Functions

def load_dataset_map():
    """
    Loads all JSONL files into a dictionary keyed by 'id'.
    """
    id_map = {}
    total_loaded = 0

    for cat_key, rel_path in DATASET_FILES.items():
        full_path = os.path.join(PROMPT_DATASET_DIR, rel_path)
        if not os.path.exists(full_path):
            print(f"[Warning] Dataset file not found: {full_path}")
            continue

        with open(full_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try:
                    data = json.loads(line)
                    if "id" in data:
                        data["_source_category"] = cat_key
                        id_map[data["id"]] = data
                        total_loaded += 1
                except json.JSONDecodeError:
                    pass

    print(f"Loaded {total_loaded} prompts into ID Map.")
    return id_map


def find_metadata_for_image(image_path, id_map):
    """
    Extracts ID from filename using Regex.
    Supports: 'optics_0001' and 'dens_buoy_0001' formats.
    """
    filename = os.path.basename(image_path)

    # Regex Explanation:
    # [a-z]+_[a-z]+_[0-9]{4}  -> matches "dens_buoy_0001", "ood_phys_0001"
    # [a-z]+_[0-9]{4}         -> matches "optics_0001"
    # We look for these patterns specifically.

    matches = re.findall(r'([a-z]+_[a-z]+_[0-9]{4}|[a-z]+_[0-9]{4})', filename)

    for mid in matches:
        if mid in id_map:
            return id_map[mid]

    return None


def load_templates():
    templates = {}
    files = [
        "prompt_optics.txt", "prompt_balance.txt", "prompt_buoyancy.txt",
        "prompt_ood_size.txt", "prompt_ood_containment.txt"
    ]
    for tf in files:
        path = os.path.join(PROMPT_TEMPLATES_DIR, tf)
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                templates[tf] = f.read()
        else:
            print(f"[Error] Template missing: {path}")
    return templates


# 4. GPU Worker

def process_images_worker(rank, world_size, image_paths, templates, id_map, model_path):
    device = f"cuda:{rank}"

    # 1. Load Model
    print(f"[GPU {rank}] Loading Model...")
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": device},
        )
        processor = AutoProcessor.from_pretrained(model_path, max_pixels=512 * 512)
    except Exception as e:
        print(f"[GPU {rank}] CRITICAL: Model load failed. {e}")
        return

    # 2. Processing
    assigned_images = image_paths[rank::world_size]

    for image_path in tqdm(assigned_images, desc=f"GPU {rank}", position=rank):
        try:
            # A. Metadata Matching
            metadata_item = find_metadata_for_image(image_path, id_map)
            if not metadata_item:
                # Verbose only if needed, otherwise silent skip
                continue

            # B. Template Selection
            template_file, variables = get_template_and_variables(metadata_item)
            if not template_file or template_file not in templates:
                print(f"[GPU {rank}] Template error for {metadata_item['id']}")
                continue

            # C. Fill Template
            prompt_text = templates[template_file]
            for k, v in variables.items():
                # Use str(v) to handle numbers or booleans
                prompt_text = prompt_text.replace(f'{{{k}}}', str(v))

            # D. Setup Output Paths
            # Assumption: path is .../model_name/category/image.jpg
            try:
                path_parts = image_path.split(os.sep)
                # Attempt to find model name (usually 2 levels up from file)
                # Modify this index based on your actual folder structure depth!
                model_name = path_parts[-3]
                category = metadata_item.get("_source_category", "unknown")
            except:
                model_name = "unknown_model"
                category = "unknown"

            res_dir = os.path.join(RESULTS_BASE_DIR, model_name, category)
            os.makedirs(os.path.join(res_dir, "json_output"), exist_ok=True)
            os.makedirs(os.path.join(res_dir, "raw_output"), exist_ok=True)

            base_name = os.path.splitext(os.path.basename(image_path))[0]
            json_path = os.path.join(res_dir, "json_output", f"{base_name}.json")

            if os.path.exists(json_path):
                continue

            # E. Inference
            messages = [{"role": "user",
                         "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt_text}]}]
            text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = processor(
                text=[text_input],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False)

            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = \
            processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[
                0]

            # F. Save Raw
            with open(os.path.join(res_dir, "raw_output", f"{base_name}.txt"), 'w', encoding='utf-8') as f:
                f.write(output_text)

            # G. Parse JSON (Robust)
            json_data = None
            # Attempt 1: Markdown block
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', output_text, re.DOTALL)
            if json_match:
                try:
                    json_data = json.loads(json_match.group(1))
                except:
                    pass

            # Attempt 2: Raw JSON (fallback)
            if json_data is None:
                start = output_text.find('{')
                end = output_text.rfind('}')
                if start != -1 and end != -1:
                    try:
                        json_data = json.loads(output_text[start:end + 1])
                    except:
                        pass

            if json_data:
                raw_meta = metadata_item.get("metadata", {})

                # Inject Traceability Info
                json_data["_meta"] = {
                    "prompt_id": metadata_item["id"],
                    "category": category,
                    "template_used": template_file,
                    "variables": variables,
                    "raw_metadata": raw_meta,
                    "expected_outcome": raw_meta.get("expected", raw_meta.get("forced_state", "N/A"))
                }

                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(json_data, f, indent=2, ensure_ascii=False)
            else:
                # Log failure to parse
                with open(os.path.join(res_dir, "raw_output", f"{base_name}_PARSE_ERROR.txt"), 'w') as f:
                    f.write("Could not parse JSON")

        except Exception as e:
            print(f"[GPU {rank}] Error on {image_path}: {str(e)}")


# 5. Main

def main():
    mp.set_start_method("spawn", force=True)

    print("=== PAP Benchmark Evaluation Script ===")

    # 1. Templates
    templates = load_templates()
    if len(templates) != 5:
        print(f"[Warning] Expected 5 templates, found {len(templates)}")

    # 2. Metadata
    id_map = load_dataset_map()
    if not id_map:
        print("[Error] No prompt metadata loaded. Check paths.")
        return

    # 3. Collect Images
    print("Collecting images...")
    all_images = []
    # This glob pattern assumes: generated_images/MODEL/CATEGORY/image.jpg
    # It searches recursively to be safe
    if os.path.exists(GENERATED_IMAGES_DIR):
        all_images.extend(glob.glob(os.path.join(GENERATED_IMAGES_DIR, "**", "*.jpg"), recursive=True))
        all_images.extend(glob.glob(os.path.join(GENERATED_IMAGES_DIR, "**", "*.png"), recursive=True))

    print(f"Found {len(all_images)} images.")
    if len(all_images) == 0:
        return

    # 4. Run
    print(f"Starting evaluation on {NUM_GPUS} GPUs...")
    mp.spawn(
        process_images_worker,
        args=(NUM_GPUS, all_images, templates, id_map, MODEL_PATH),
        nprocs=NUM_GPUS,
        join=True
    )
    print("Evaluation Complete.")


if __name__ == "__main__":
    main()