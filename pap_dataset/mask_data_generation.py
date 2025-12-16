import os
import sys
import json
import glob
import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image
from tqdm import tqdm

# 1. Env & Paths

# Roots
LINA_ROOT = os.path.dirname(os.path.abspath(__file__))
SAM2_ROOT = "<YOUR_SAM2_ROOT_HERE>"

# Add SAM2 to path
if SAM2_ROOT not in sys.path:
    sys.path.append(SAM2_ROOT)

# Dir Config
IMG_ROOT = os.path.join(LINA_ROOT, "pap_dataset_images")
RES_ROOT = os.path.join(LINA_ROOT, "pap_evaluation_results")
MASK_ROOT = os.path.join(LINA_ROOT, "pap_segmentation_masks")

# SAM2 Config
SAM2_CFG = os.path.join(SAM2_ROOT, "sam2_configs/sam2.1_hiera_l.yaml")
SAM2_CKPT = os.path.join(SAM2_ROOT, "checkpoints/sam2.1_hiera_large.pt")

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print("Error: SAM2 import failed.")
    exit(1)

# 2. Settings

NUM_GPUS = 8
MODELS = ["sd3.5", "flux"]
MLLM_SIZE = 512.0

JSON_FOLDER = "optics"  # Eval script output folder
IMG_FOLDER = "optics_optics"  # Image gen script output folder
TARGET_KEYS = ["object", "mirror", "on_mirror_reflection", "hallucinated_reflection"]


# 3. Logic

def should_process(key, data):
    """Check data validity and VLM logic."""
    if not data: return False

    # Check coords
    box = data.get("box", [-1])
    pt = data.get("point", [-1])
    if box[0] == -1 and pt[0] == -1: return False

    # Logic: Only mask hallucination if VLM says it exists
    if key == "hallucinated_reflection" and not data.get("exists"):
        return False

    return True


def collect_data():
    """Pair JSONs from 'optics' with images from 'optics_optics'."""
    tasks = []

    for model in MODELS:
        # Define paths
        j_dir = os.path.join(RES_ROOT, model, JSON_FOLDER, "json_output")
        i_dir = os.path.join(IMG_ROOT, model, IMG_FOLDER)

        if not os.path.exists(j_dir): continue

        # Glob JSONs
        files = glob.glob(os.path.join(j_dir, "*.json"))

        for f in files:
            base = os.path.basename(f).replace(".json", "")

            # Find image (JPG/PNG)
            jpg = os.path.join(i_dir, f"{base}.jpg")
            png = os.path.join(i_dir, f"{base}.png")

            img_path = jpg if os.path.exists(jpg) else (png if os.path.exists(png) else None)

            if img_path:
                tasks.append({
                    "json": f,
                    "img": img_path,
                    "model": model,
                    "base": base
                })
    return tasks


# 4. Worker

def worker(rank, world_size, tasks):
    dev = f"cuda:{rank}"
    print(f"[GPU {rank}] Init SAM2...")

    try:
        model = build_sam2(SAM2_CFG, SAM2_CKPT, device=dev)
        predictor = SAM2ImagePredictor(model)
    except Exception as e:
        print(f"[GPU {rank}] Init Error: {e}")
        return

    # Shard tasks
    my_tasks = tasks[rank::world_size]

    for item in tqdm(my_tasks, desc=f"GPU {rank}", position=rank):
        try:
            # 1. Load Data
            with open(item["json"], 'r') as f:
                data = json.load(f)
            output = data.get("output", {})

            # 2. Load Image & Setup
            pil = Image.open(item["img"]).convert("RGB")
            arr = np.array(pil)
            predictor.set_image(arr)

            # 3. Calc Scale
            h, w = arr.shape[:2]
            sx, sy = w / MLLM_SIZE, h / MLLM_SIZE

            # 4. Process Keys
            for key in TARGET_KEYS:
                obj = output.get(key, {})
                if not should_process(key, obj): continue

                # Output path
                out_dir = os.path.join(MASK_ROOT, item["model"], JSON_FOLDER, key)
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"{item['base']}_{key}.png")

                if os.path.exists(out_path): continue

                # Extract Coords
                pts, box = None, None

                if obj.get("point") and obj["point"][0] != -1:
                    pts = np.array([[obj["point"][0] * sx, obj["point"][1] * sy]])

                if obj.get("box") and obj["box"][0] != -1:
                    b = obj["box"]
                    box = np.array([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy])

                if pts is None and box is None: continue

                # Inference
                lbls = np.array([1]) if pts is not None else None
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    masks, scores, _ = predictor.predict(
                        point_coords=pts, point_labels=lbls, box=box, multimask_output=True
                    )

                # Save best mask
                best_mask = masks[np.argmax(scores)]
                Image.fromarray((best_mask * 255).astype(np.uint8)).save(out_path)

        except Exception as e:
            print(f"[GPU {rank}] Err {item['base']}: {e}")


# 5. Main

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    tasks = collect_data()
    print(f"Tasks: {len(tasks)}")

    if tasks:
        mp.spawn(worker, args=(NUM_GPUS, tasks), nprocs=NUM_GPUS, join=True)
