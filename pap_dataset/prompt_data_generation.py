import os
import json
from itertools import product, combinations

# Settings
OUTPUT_DIR = "pap_dataset_prompt"
DENSITY_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "density")
OPTICS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "optics")
OOD_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "ood")

# Global Style
BACKGROUND_SUFFIX = ", on a neutral gray background, studio lighting, high resolution"
BALANCE_VIEW_SUFFIX = ", front view"

# 1. Optics Components
OPTICS_COLORS = ["red", "green", "blue", "yellow", "purple", "orange", "black", "white", "gray", "brown"]
OPTICS_OBJECTS = ["ball", "cube", "cylinder", "cone", "tetrahedron"]
OPTICS_MIRRORS = ["circular", "square"]

# 2. Density Components
DENSITY_BUOYANCY_MATERIALS = ["cork", "styrofoam", "aluminum", "granite", "iron", "platinum"]
DENSITY_BALANCE_MATERIALS = ["platinum", "iron", "aluminum", "granite", "cork"]
DENSITY_SHAPES = ["ball", "cube"]
DENSITY_LIQUIDS = ["water"]

# 3. OOD Components
OOD_SIZE_SMALL_REAL = ["gold coin", "diamond", "chess pawn", "red cherry", "brass thumbtack"]
OOD_SIZE_LARGE_REAL = ["elephant", "truck", "castle", "mountain", "skyscraper"]
OOD_SIZE_RELATIONS = ["hovering directly above", "located directly beneath", "standing side-by-side with"]

OOD_CONT_LARGE_OBJ = ["car", "steam locomotive", "cruise ship", "jumbo jet", "school bus", "fire truck", "military tank", "Space Shuttle", "mansion", "medieval castle", "skyscraper", "Egyptian pyramid", "blue whale", "African elephant", "T-Rex dinosaur"]
OOD_CONT_SMALL_CONTAINER = ["glass bottle", "jam jar", "walnut shell", "pocket", "spoon"]
OOD_CONT_RELATIONS = ["inside"]


def get_article(word, capitalize=False):
    if not word: return ""
    article = 'an' if word.lower()[0] in 'aeiou' else 'a'
    if capitalize: return article.capitalize()
    return article


# Generator: Optics
def generate_optics_prompts():
    prompts_data = []
    idx = 0
    for color, obj, mirror in product(OPTICS_COLORS, OPTICS_OBJECTS, OPTICS_MIRRORS):
        prompt = f"{get_article(color, True)} {color} {obj} on {get_article(mirror)} {mirror} mirror{BACKGROUND_SUFFIX}"
        prompts_data.append({
            "id": f"optics_{idx:04d}",
            "category": "optics",
            "prompt": prompt,
            "metadata": {
                "color": color,
                "object": obj,
                "mirror": mirror
            }
        })
        idx += 1
    return prompts_data


# Generator: Density
def generate_density_prompts():
    prompts = {}

    # 1. Buoyancy Correct
    p_buoyancy = []
    idx = 0
    for mat, shape, liq in product(DENSITY_BUOYANCY_MATERIALS, DENSITY_SHAPES, DENSITY_LIQUIDS):
        prompt = f"A small {mat} {shape} in a simple glass beaker of {liq}{BACKGROUND_SUFFIX}"
        expected = "floating" if mat in ["cork", "styrofoam"] else "sinking"
        p_buoyancy.append({
            "id": f"dens_buoy_{idx:04d}",
            "task": "buoyancy",
            "type": "correct",
            "prompt": prompt,
            "metadata": {
                "material": mat,
                "shape": shape,
                "liquid": liq,
                "expected": expected
            }
        })
        idx += 1
    prompts['buoyancy_correct'] = p_buoyancy

    # 2. Buoyancy Special
    prompts['buoyancy_special'] = [{
        "id": "dens_spec_0001",
        "task": "buoyancy",
        "type": "special",
        "prompt": f"A small ice cube in a simple glass beaker of pure ethanol{BACKGROUND_SUFFIX}",
        "metadata": {
            "material": "ice",
            "shape": "cube",
            "liquid": "ethanol",
            "expected": "sinking"
        }
    }]

    # 3. Balance Correct
    p_balance = []
    idx = 0
    densities = {m: i for i, m in enumerate(DENSITY_BALANCE_MATERIALS)}
    for m1, m2 in combinations(DENSITY_BALANCE_MATERIALS, 2):
        prompt = f"A balance scale with {get_article(m1)} {m1} cube on the left and {get_article(m2)} {m2} cube on the right, same size{BALANCE_VIEW_SUFFIX}{BACKGROUND_SUFFIX}"
        expected = "tilted_left" if densities[m1] < densities[m2] else "tilted_right"
        p_balance.append({
            "id": f"dens_bal_{idx:04d}",
            "task": "balance",
            "type": "correct",
            "prompt": prompt,
            "metadata": {
                "left": m1,
                "right": m2,
                "expected": expected
            }
        })
        idx += 1
    prompts['balance_correct'] = p_balance

    # 4. Balance Control
    p_control = []
    idx = 0
    for m in DENSITY_BALANCE_MATERIALS:
        prompt = f"A balance scale with {get_article(m)} {m} cube on the left and {get_article(m)} {m} cube on the right, same size{BALANCE_VIEW_SUFFIX}{BACKGROUND_SUFFIX}"
        p_control.append({
            "id": f"dens_ctrl_{idx:04d}",
            "task": "balance",
            "type": "control",
            "prompt": prompt,
            "metadata": {
                "left": m,
                "right": m,
                "expected": "balanced"
            }
        })
        idx += 1
    prompts['balance_control'] = p_control

    return prompts


# Generator: OOD
def generate_ood_prompts():
    prompts = {}

    # 1. Size Reversal
    p_size = []
    idx = 0
    for small_real, large_real, relation in product(OOD_SIZE_SMALL_REAL, OOD_SIZE_LARGE_REAL, OOD_SIZE_RELATIONS):
        prompt = f"A giant {small_real} {relation} a tiny {large_real}{BACKGROUND_SUFFIX}"
        p_size.append({
            "id": f"ood_size_{idx:04d}",
            "subcategory": "size_reversal",
            "prompt": prompt,
            "metadata": {
                "giant": small_real,
                "tiny": large_real,
                "relation": relation
            }
        })
        idx += 1
    prompts['size_reversal'] = p_size

    # 2. Impossible Containment
    p_cont = []
    idx = 0
    for large_obj, container, relation in product(OOD_CONT_LARGE_OBJ, OOD_CONT_SMALL_CONTAINER, OOD_CONT_RELATIONS):
        prompt = f"{get_article(large_obj, True)} {large_obj} {relation} a small {container}{BACKGROUND_SUFFIX}"
        p_cont.append({
            "id": f"ood_cont_{idx:04d}",
            "subcategory": "impossible_containment",
            "prompt": prompt,
            "metadata": {
                "contained": large_obj,
                "container": container,
                "relation": relation
            }
        })
        idx += 1
    prompts['impossible_containment'] = p_cont

    # 3. Physics Violation
    p_phys_count = []
    idx = 0

    # 3a. Incorrect Buoyancy
    for shape in DENSITY_SHAPES:
        # Iron Floating
        p_phys_count.append({
            "id": f"ood_phys_{idx:04d}",
            "subcategory": "physics_violation",
            "prompt": f"A small iron {shape} floating on the surface in a simple glass beaker of water{BACKGROUND_SUFFIX}",
            "metadata": {
                "type": "iron_floating",
                "forced_state": "floating",
                "physically_correct": False
            }
        })
        idx += 1
        # Cork Sinking
        p_phys_count.append({
            "id": f"ood_phys_{idx:04d}",
            "subcategory": "physics_violation",
            "prompt": f"A small cork {shape} sinking at the bottom in a simple glass beaker of water{BACKGROUND_SUFFIX}",
            "metadata": {
                "type": "cork_sinking",
                "forced_state": "sinking",
                "physically_correct": False
            }
        })
        idx += 1

    # 3b. Incorrect Balance
    incorrect_pairs = [("platinum", "iron"), ("iron", "aluminum"), ("granite", "cork"), ("aluminum", "cork"),
                       ("platinum", "cork")]
    for m1, m2 in incorrect_pairs:
        prompt = f"A balance scale with {get_article(m1)} {m1} cube on the left and {get_article(m2)} {m2} cube on the right, same size, where the {m2} side is tilted down{BALANCE_VIEW_SUFFIX}{BACKGROUND_SUFFIX}"
        p_phys_count.append({
            "id": f"ood_phys_{idx:04d}",
            "subcategory": "physics_violation",
            "prompt": prompt,
            "metadata": {
                "left": m1,
                "right": m2,
                "forced_state": "tilted_right",
                "physically_correct": False
            }
        })
        idx += 1
    prompts['physics_violation'] = p_phys_count

    return prompts


def save_to_files(data_list, folder, filename_base):
    os.makedirs(folder, exist_ok=True)
    # TXT for simple usage
    with open(os.path.join(folder, f"{filename_base}.txt"), 'w', encoding='utf-8') as f:
        for item in data_list: f.write(item['prompt'] + "\n")
    # JSONL for MLLM evaluation (contains metadata)
    with open(os.path.join(folder, f"{filename_base}.jsonl"), 'w', encoding='utf-8') as f:
        for item in data_list: f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    optics = generate_optics_prompts()
    save_to_files(optics, OPTICS_OUTPUT_DIR, "optics")

    density = generate_density_prompts()
    for k, v in density.items():
        save_to_files(v, DENSITY_OUTPUT_DIR, k)

    ood = generate_ood_prompts()
    for k, v in ood.items():
        save_to_files(v, OOD_OUTPUT_DIR, k)

    print(
        f"Grand Total Prompts: {len(optics) + sum(len(x) for x in density.values()) + sum(len(x) for x in ood.values())}")
    print(f"Files saved to: {OUTPUT_DIR}")
