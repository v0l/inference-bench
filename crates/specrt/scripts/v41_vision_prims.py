import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

SEED = 7
OUT = Path(__file__).parent.parent / "tests/fixtures/v41_vision/prims.json"


def snapshot():
    base = Path.home() / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots"
    return next(base.iterdir()) / "inference"


sys.path.insert(0, str(snapshot()))
import vision  # noqa: E402


def flat(t):
    return t.detach().float().flatten().tolist()


def rand(g, *shape, scale=1.0):
    return torch.randn(*shape, generator=g) * scale


def rms_case(g):
    x, w = rand(g, 5, 16), 1.0 + 0.2 * rand(g, 16)
    norm = vision.RMSNorm(16)
    norm.weight.data = w
    return {"rows": 5, "width": 16, "eps": norm.eps, "x": flat(x), "w": flat(w), "out": flat(norm(x))}


def rope_case(g):
    n_h, n_w, heads, head_dim = 3, 4, 2, 16
    q = rand(g, n_h * n_w, heads, head_dim)
    cos, sin = vision.get_vision_cos_sin(n_h, n_w, head_dim // 2, 10000.0)
    return {"n_h": n_h, "n_w": n_w, "heads": heads, "head_dim": head_dim, "theta": 10000.0, "x": flat(q), "out": flat(vision.apply_rotary(q, cos, sin))}


def mlp_case(g):
    args = SimpleNamespace(vision_dim=8, vision_inter_dim=6)
    mlp = vision.MLP(args)
    mlp.w1.weight.data = rand(g, 12, 8, scale=0.4)
    mlp.w2.weight.data = rand(g, 8, 6, scale=0.4)
    x = rand(g, 4, 8)
    return {"rows": 4, "dim": 8, "inter": 6, "x": flat(x), "w1": flat(mlp.w1.weight), "w2": flat(mlp.w2.weight), "out": flat(mlp(x))}


def aligner_case(g):
    n_h, n_w, c, r, d = 4, 5, 4, 3, 6
    args = SimpleNamespace(vision_dim=c, vision_downsample_ratio=r, dim=d)
    al = vision.Aligner(args)
    for p in al.parameters():
        p.data = rand(g, *p.shape, scale=0.3)
    x = rand(g, n_h * n_w, c)
    return {
        "n_h": n_h,
        "n_w": n_w,
        "channels": c,
        "ratio": r,
        "out_dim": d,
        "x": flat(x),
        "w1": flat(al.w1.weight),
        "b1": flat(al.w1.bias),
        "w2": flat(al.w2.weight),
        "b2": flat(al.w2.bias),
        "out": flat(al(x, n_h, n_w)),
    }


def tower_case(g):
    n_h, n_w, dim, heads, inter, layers, patch = 3, 4, 16, 2, 8, 2, 2
    args = SimpleNamespace(
        vision_dim=dim,
        vision_n_heads=heads,
        vision_inter_dim=inter,
        vision_n_layers=layers,
        vision_patch_size=patch,
        vision_rope_theta=10000.0,
    )
    vit = vision.ViT(args)
    for name, p in vit.named_parameters():
        scale = 0.3 if p.dim() > 1 else 0.1
        mean = 1.0 if name.endswith("norm.weight") or "norm1" in name or "norm2" in name else 0.0
        p.data = mean + rand(g, *p.shape, scale=scale)
    patches = rand(g, n_h * n_w, 3 * patch * patch)
    weights = {name: flat(p) for name, p in vit.named_parameters()}
    return {"n_h": n_h, "n_w": n_w, "dim": dim, "heads": heads, "inter": inter, "layers": layers, "patch": patch, "patches": flat(patches), "weights": weights, "out": flat(vit(patches, n_h, n_w))}


def main():
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    out = {"rms": rms_case(g), "rope": rope_case(g), "mlp": mlp_case(g), "aligner": aligner_case(g), "tower": tower_case(g)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out))
    print("->", OUT)


if __name__ == "__main__":
    main()
