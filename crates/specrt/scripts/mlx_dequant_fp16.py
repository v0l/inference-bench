import json
import os
import shutil
import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def main(src, out):
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(f"{src}/config.json"))
    q = cfg.pop("quantization")
    bits, group = q["bits"], q["group_size"]
    for name in os.listdir(src):
        if name.endswith(".safetensors") or name == "config.json" or name == "model.safetensors.index.json":
            continue
        if os.path.isfile(f"{src}/{name}"):
            shutil.copy(os.path.realpath(f"{src}/{name}"), f"{out}/{name}")
    cfg["torch_dtype"] = "float16"
    json.dump(cfg, open(f"{out}/config.json", "w"))
    tensors = {}
    shard = f"{src}/model.safetensors"
    with safe_open(shard, "np") as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if k.endswith(".scales") or k.endswith(".biases"):
                continue
            t = f.get_tensor(k)
            if k.endswith(".weight") and t.dtype == np.uint32 and k[:-7] + ".scales" in keys:
                words = t
                scales = f.get_tensor(k[:-7] + ".scales").astype(np.float32)
                biases = f.get_tensor(k[:-7] + ".biases").astype(np.float32)
                rows = words.shape[0]
                raw = np.frombuffer(words.tobytes(), dtype=np.uint8).reshape(rows, -1)
                cols = words.shape[1] * 32 // bits
                stream = np.unpackbits(raw, axis=1, bitorder="little")[:, : cols * bits].reshape(rows, cols, bits)
                qv = (stream * (1 << np.arange(bits))).sum(axis=2).astype(np.float32)
                dq = np.repeat(scales, group, axis=1) * qv + np.repeat(biases, group, axis=1)
                tensors[k] = dq.astype(np.float16)
            else:
                tensors[k] = t.astype(np.float16) if t.dtype == np.float32 or str(t.dtype) == "bfloat16" else t
    save_file(tensors, f"{out}/model.safetensors")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
