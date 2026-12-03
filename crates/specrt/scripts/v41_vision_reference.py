import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, sys.argv[2])
from image_processor import load_image

ARGS = SimpleNamespace(
    vision_patch_size=14,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
    vision_min_pixels=295936,
    vision_max_wh_ratio=None,
)

CASES = [("small", 60, 90, 1), ("wide", 300, 700, 2), ("tall", 900, 200, 3), ("big", 1500, 1100, 4)]
KEEP_PIXELS = {"small", "wide", "tall"}


def make_image(path, h, w, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), (x + y) * 255 // (h + w - 2)], axis=-1)
    noise = rng.integers(0, 6, size=(h, w, 3))
    Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8)).save(path)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, h, w, seed in CASES:
        path = out / f"{name}.png"
        make_image(path, h, w, seed)
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image({"data": path.read_bytes()}, ARGS)
        meta[name] = {"size": [h, w], "vit": [n_vit_h, n_vit_w], "llm": [n_llm_h, n_llm_w]}
        if name in KEEP_PIXELS:
            patches.contiguous().view(torch.int16).numpy().astype("<i2").tofile(out / f"{name}.bf16")
        else:
            path.unlink()
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


main()
