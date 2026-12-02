import json
import sys
import urllib.request

import numpy as np

REPO = "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/main/model.safetensors"
MODULE = "model.layers.0.self_attn.k_proj"
ROWS = 16


def fetch(lo, hi):
    req = urllib.request.Request(REPO, headers={"Range": f"bytes={lo}-{hi - 1}"})
    return urllib.request.urlopen(req).read()


def main(out):
    head = int.from_bytes(fetch(0, 8), "little")
    header = json.loads(fetch(8, 8 + head))
    base = 8 + head
    meta = {}
    for part in ("weight", "scales", "biases"):
        t = header[f"{MODULE}.{part}"]
        lo, hi = t["data_offsets"]
        cols = t["shape"][1]
        stop = lo + ROWS * cols * (4 if part == "weight" else 2)
        meta[part] = (t["dtype"], fetch(base + lo, base + stop))
    words = np.frombuffer(meta["weight"][1], dtype="<u4").reshape(ROWS, -1)
    scales = np.frombuffer(meta["scales"][1], dtype="<f2").reshape(ROWS, -1)
    biases = np.frombuffer(meta["biases"][1], dtype="<f2").reshape(ROWS, -1)
    shifts = (4 * np.arange(8, dtype=np.uint32))[None, None, :]
    q = ((words[:, :, None] >> shifts) & 15).reshape(ROWS, -1).astype(np.float32)
    group = q.shape[1] // scales.shape[1]
    s = np.repeat(scales.astype(np.float32), group, axis=1)
    b = np.repeat(biases.astype(np.float32), group, axis=1)
    want = (s * q + b).astype("<f4")
    open(f"{out}/weight.bin", "wb").write(meta["weight"][1])
    open(f"{out}/scales.bin", "wb").write(meta["scales"][1])
    open(f"{out}/biases.bin", "wb").write(meta["biases"][1])
    open(f"{out}/want.f32", "wb").write(want.tobytes())
    json.dump({"rows": ROWS, "k": int(q.shape[1]), "bits": 4, "group": int(group), "scale": "f16", "source": REPO, "module": MODULE}, open(f"{out}/meta.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1])
