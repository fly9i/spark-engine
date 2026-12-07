#!/usr/bin/env python3
"""Assemble a spark-engine weight directory for one of the two recommended Qwen4-35B-A3B recipes from downloaded parts:

  E6AH-X6  = official FP8 repo + 6-bit trunk overlay  E6AH/  + 6-bit routed experts X6/
  E4AH-X6  = official FP8 repo + 4-bit trunk overlay  E4AH/  + 6-bit routed experts X6/

  python3 assemble_recipe.py OFFICIAL_FP8_DIR TRUNK_DIR X6_DIR RECIPE_DIR OUT_DIR [--copy]

OFFICIAL_FP8_DIR : a download of Qwen/Qwen4-35B-A3B-FP8 (all files)
TRUNK_DIR        : the E6AH/ or E4AH/ folder of the trunk overlay repo (model-exl3-00001-of-00001.safetensors is used)
X6_DIR           : the X6/ folder (part-L00.safetensors .. part-L39.safetensors)
RECIPE_DIR       : this recipe's folder (config.json, model.safetensors.index.json)
OUT_DIR          : created; must not exist

Files are hard-linked (same file system) or copied with --copy; nothing in the inputs is modified. Renames:
  X6/part-L<xx>.safetensors -> OUT/model-x6-L<xx>.safetensors   (one file per layer)
  TRUNK/model-exl3-00001-of-00001.safetensors -> OUT/ (same name)
  RECIPE_DIR/config.json, model.safetensors.index.json -> OUT/ (replace the official ones)
Checks: every tensor of the recipe index is present in the file it names (safetensors headers); the official FP8 expert
tensors stay listed and are shadowed by the same-named .trellis tensors (the engine does not load them)."""
import sys, os, json, struct, shutil, glob


def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main():
    off, trunk, x6, recipe, out = sys.argv[1:6]
    put = shutil.copy2 if "--copy" in sys.argv else os.link
    assert not os.path.exists(out), f"{out} exists"
    os.makedirs(out)
    for name in sorted(os.listdir(off)):
        p = os.path.join(off, name)
        if name in ("config.json", "model.safetensors.index.json") or name.startswith("."):
            continue
        if os.path.isfile(p):
            put(p, os.path.join(out, name))
        elif os.path.isdir(p) and not name.startswith("__"):
            shutil.copytree(p, os.path.join(out, name), copy_function=put)
    put(os.path.join(trunk, "model-exl3-00001-of-00001.safetensors"), os.path.join(out, "model-exl3-00001-of-00001.safetensors"))
    parts = sorted(glob.glob(os.path.join(x6, "part-L*.safetensors")))
    assert len(parts) == 40, f"{len(parts)} X6 part files (want 40)"
    for p in parts:
        put(p, os.path.join(out, "model-x6-L" + os.path.basename(p)[len("part-L"):-len(".safetensors")] + ".safetensors"))
    for name in ("config.json", "model.safetensors.index.json"):
        shutil.copy2(os.path.join(recipe, name), os.path.join(out, name))
    wm = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
    by_file = {}
    for k, f in wm.items():
        by_file.setdefault(f, set()).add(k)
    for f, ks in sorted(by_file.items()):
        p = os.path.join(out, f)
        assert os.path.exists(p), f"missing file {f}"
        missing = ks - set(header(p))
        assert not missing, f"{f}: {len(missing)} indexed tensors missing, e.g. {sorted(missing)[:3]}"
    print(f"{out}: {len(wm)} tensors in {len(by_file)} files, index checked")


if __name__ == "__main__":
    main()
