#!/usr/bin/env python3
"""Build a Qwen4-35B-A3B weight directory with 6-bit EXL3 routed experts (X6) from an existing directory:

  python3 qwen4_build_x6.py SRC X6_DIR OUT

SRC    : a loadable Qwen4 directory (the official Qwen/Qwen4-35B-A3B-FP8 download, or one with a trunk overlay already
         added, e.g. official FP8 + E6AH/ or E4AH/); not modified
X6_DIR : the X6/ folder of fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk (part-L00.safetensors .. part-L39.safetensors;
         X6/FORMAT.md there)
OUT    : the new directory (must not exist)

Every file of SRC is hard-linked into OUT (subdirectories too; config.json and the index are written new), each
X6/part-Lxx.safetensors is hard-linked as OUT/model-x6-Lxx.safetensors (one file per layer, read as one range at load),
the index's weight_map gains the 30720 x 3 X6 keys (the official FP8 expert `.weight` / `.weight_scale_inv` stay listed and
are shadowed by the same-named `.trellis` tensors: the engine does not load them), and config.json gains a
"spark_experts" entry (format, bits, codebook, linear count, source).
Checks: the X6 keys match SRC's FP8 experts one to one (40 layers x 256 experts x gate/up/down, trellis / suh / svh
present with the right shapes and dtypes), the hard links share the sources' inodes, every index entry resolves.
Hard links need SRC, X6_DIR and OUT on one file system. No torch needed.
To assemble a recommended recipe from the downloaded parts use qwen4_assemble_recipe.py instead; both give the same
tensors."""
import sys, os, json, re, struct, glob, shutil

L, E = 40, 256
SHAPES = {  # K=6: trellis [K/16, N/16, 16*6] int16
    "gate": {"trellis": [128, 32, 96], "suh": [2048], "svh": [512]},
    "up": {"trellis": [128, 32, 96], "suh": [2048], "svh": [512]},
    "down": {"trellis": [32, 128, 96], "suh": [512], "svh": [2048]},
}
DT = {"trellis": "I16", "suh": "F16", "svh": "F16"}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def main():
    src, x6, out = sys.argv[1:4]
    assert not os.path.exists(out), f"{out} exists"
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    # X6 tensors: one file per layer
    files = sorted(glob.glob(os.path.join(x6, "part-L*.safetensors")))
    assert len(files) == L, f"{len(files)} part files"
    rx = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(trellis|suh|svh)$")
    add, total = {}, 0
    for f in files:
        lay = int(re.search(r"part-L(\d+)\.safetensors$", f).group(1))
        _, h = header(f)
        seen = set()
        for k, v in h.items():
            if k == "__metadata__":
                continue
            m = rx.match(k)
            assert m and int(m.group(1)) == lay, k
            e, p, t = int(m.group(2)), m.group(3), m.group(4)
            assert 0 <= e < E and v["shape"] == SHAPES[p][t] and v["dtype"] == DT[t], (k, v["shape"], v["dtype"])
            # the FP8 expert this shadows exists in SRC
            stem = k.rsplit(".", 1)[0]
            assert f"{stem}.weight" in wm and f"{stem}.weight_scale_inv" in wm, stem
            assert k not in wm, k
            seen.add(k)
            add[k] = f"model-x6-L{lay:02d}.safetensors"
            total += v["data_offsets"][1] - v["data_offsets"][0]
        assert len(seen) == E * 3 * 3, (f, len(seen))
    assert len(add) == L * E * 9
    os.makedirs(out)
    for name in sorted(os.listdir(src)):
        p = os.path.join(src, name)
        if os.path.isfile(p) and name not in ("config.json", "model.safetensors.index.json"):
            os.link(p, os.path.join(out, name))
        elif os.path.isdir(p) and not name.startswith((".", "__")):
            shutil.copytree(p, os.path.join(out, name), copy_function=os.link)
    for f in files:
        lay = int(re.search(r"part-L(\d+)\.safetensors$", f).group(1))
        os.link(f, os.path.join(out, f"model-x6-L{lay:02d}.safetensors"))
    wm.update(add)
    idx["metadata"]["total_size"] = idx["metadata"]["total_size"] + total
    json.dump(idx, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["spark_experts"] = {"format": "exl3", "bits": 6, "codebook": "mul1", "layers": L, "linears": L * E * 3,
                            "source": "X6/ folder (EXL3 K=6 routed experts quantized from the official BF16 weights; X6/FORMAT.md); files renamed part-Lxx -> model-x6-Lxx",
                            "note": "routed experts of the 40 layers as EXL3 trellis tensors shadowing the same-named FP8 .weight / .weight_scale_inv "
                                    "(not loaded); the MTP layer keeps its FP8 experts"}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2, ensure_ascii=False)
    # hard links really point at the sources
    for name in os.listdir(src):
        p = os.path.join(src, name)
        if os.path.isfile(p) and name not in ("config.json", "model.safetensors.index.json"):
            assert os.stat(p).st_ino == os.stat(os.path.join(out, name)).st_ino, name
    for f in files:
        lay = int(re.search(r"part-L(\d+)\.safetensors$", f).group(1))
        assert os.stat(f).st_ino == os.stat(os.path.join(out, f"model-x6-L{lay:02d}.safetensors")).st_ino, f
    # every index entry resolves to a file of OUT
    for k, fn in idx["weight_map"].items():
        assert os.path.exists(os.path.join(out, fn)), (k, fn)
    print(f"{out}: {L * E * 3} EXL3 expert linears ({len(add)} tensors, {total / 2**30:.3f} GiB) from {x6}; "
          f"{len(idx['weight_map'])} index entries; hard links OK")


if __name__ == "__main__":
    main()
