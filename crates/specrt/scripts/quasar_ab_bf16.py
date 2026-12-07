import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def e4m3_table():
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            v = float("nan")
        elif e == 0:
            v = m / 8 * 2.0**-6
        else:
            v = (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if s else v
    return t


def dequant(packed, scale, gscale):
    rows, half = packed.shape
    codes = np.stack([packed & 15, packed >> 4], axis=-1).reshape(rows, half * 2)
    mag = E2M1[codes & 7] * np.where(codes & 8, -1.0, 1.0)
    s = e4m3_table()[scale] / gscale
    return (mag.reshape(rows, -1, 16) * s[:, :, None]).reshape(rows, half * 2)


def bf16_bits(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def write_bf16_safetensors(path, tensors):
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, a in tensors.items():
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [offset, offset + a.nbytes]}
        offset += a.nbytes
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for a in tensors.values():
            f.write(a.tobytes())


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    wm = index["weight_map"]
    modules = sorted({k[: -len(".weight_packed")] for k in wm if k.endswith(".weight_packed") and (".in_proj_a." in k or ".in_proj_b." in k)})
    out = {}
    for m in modules:
        parts = {}
        for suffix in ("weight_packed", "weight_scale", "weight_global_scale"):
            with safe_open(os.path.join(src, wm[f"{m}.{suffix}"]), "pt") as f:
                t = f.get_tensor(f"{m}.{suffix}")
                parts[suffix] = t.view(torch.uint8).numpy() if t.dtype == torch.float8_e4m3fn else t.numpy()
        w = dequant(parts["weight_packed"], parts["weight_scale"], float(parts["weight_global_scale"].reshape(-1)[0]))
        out[f"{m}.weight"] = bf16_bits(w)
    write_bf16_safetensors(os.path.join(dst, "model-ab.safetensors"), out)
    for k in list(wm):
        if any(k.startswith(m + ".") for m in modules):
            del wm[k]
    for k in out:
        wm[k] = "model-ab.safetensors"
    json.dump(index, open(os.path.join(dst, "model.safetensors.index.json"), "w"))
    config = json.load(open(os.path.join(src, "config.json")))
    config["quantization_config"]["ignore"].append("re:.*linear_attn.in_proj_[ab]")
    json.dump(config, open(os.path.join(dst, "config.json"), "w"), indent=1)
    for name in os.listdir(src):
        if not os.path.exists(os.path.join(dst, name)):
            os.symlink(os.path.realpath(os.path.join(src, name)), os.path.join(dst, name))
    print(len(modules), "modules rewritten")


main(sys.argv[1], sys.argv[2])
