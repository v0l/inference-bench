import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests/fixtures/tiny-ergo"
NAME = "tiny-ergo"
SEED = 0
PROMPT = 30
DECODE = 4
HIDDEN_LAYERS = [0, 1, 3]
MAX_BYTES = 5 * 1024 * 1024
GROUP = 32
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

SIZES = dict(
    vocab_size=512,
    hidden_size=128,
    first_dense_intermediate_size=256,
    intermediate_size=32,
    moe_intermediate_size=32,
    shared_intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_experts=8,
    num_experts_per_tok=2,
    num_dense_blocks=1,
    max_position_embeddings=512,
    local_attention_window=8,
    global_attention_every_n_layers=4,
    rope_theta=10000.0,
)

CHECKPOINT_F32 = ("norm.weight", "_norm.weight", "q_norm.weight", "k_norm.weight", "residual.scale", "output_norm.scale", "router_bias", "tok_embeddings.weight")


def config_dict():
    return {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "global_attention_scale": None,
        "head_dim": SIZES["hidden_size"] // SIZES["num_attention_heads"],
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 8**0.5,
        "moe_routing_method": "sigmoid_topk",
        "quantization_config": {"quant_method": "mxfp4"},
        "rms_norm_eps": 1e-12,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        **SIZES,
    }


def checkpoint_shapes(c):
    h, e = c["hidden_size"], c["num_experts"]
    q, kv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    inter, shared, dense = c["moe_intermediate_size"], c["shared_intermediate_size"], c["first_dense_intermediate_size"]
    shapes = {"tok_embeddings.weight": (c["vocab_size"], h), "norm.weight": (h,), "output.weight": (c["vocab_size"], h)}
    for i in range(c["num_hidden_layers"]):
        p = f"layers.{i}."
        shapes[p + "attention.wqkv.weight"] = ((q + 2 * kv) * hd, h)
        shapes[p + "attention.wo.weight"] = (h, q * hd)
        shapes[p + "attention.q_norm.weight"] = (hd,)
        shapes[p + "attention.k_norm.weight"] = (hd,)
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            shapes[p + n + ".weight"] = (h,)
        shapes[p + "post_attention_residual.scale"] = (h,)
        shapes[p + "post_ffn_residual.scale"] = (h,)
        f = p + "feed_forward."
        if i < c["num_dense_blocks"]:
            shapes[f + "up.weight"] = (dense, h)
            shapes[f + "down.weight"] = (h, dense)
        else:
            shapes[f + "gate_kernel"] = (h, e)
            shapes[f + "router_bias"] = (e,)
            shapes[f + "up_proj"] = (e, inter, h)
            shapes[f + "down_proj"] = (e, h, inter)
            shapes[f + "expert_output_norm.scale"] = (e, h)
            shapes[f + "shared_up_proj"] = (h, shared)
            shapes[f + "shared_down_proj"] = (shared, h)
            shapes[f + "shared_expert_output_norm.scale"] = (h,)
    return shapes


def random_tensor(name, shape, g):
    randn = torch.randn(shape, generator=g)
    if name.endswith("residual.scale"):
        return 0.5 * randn
    if name.endswith("output_norm.scale") or name.endswith("_norm.weight") or name.endswith("norm.weight"):
        return 1.0 + 0.1 * randn
    if name.endswith("router_bias"):
        return 0.2 * randn
    if name == "tok_embeddings.weight" or name == "output.weight":
        return randn
    if name.endswith("gate_kernel"):
        return randn / shape[0] ** 0.5
    return randn / shape[-1] ** 0.5


def mxfp4(w):
    lead, k = w.shape[:-1], w.shape[-1]
    groups = w.float().reshape(*lead, k // GROUP, GROUP)
    amax = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax / 6.0))
    scaled = groups / torch.exp2(exp)
    a = scaled.abs()
    idx = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int() + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int()).to(torch.uint8)
    nib = idx | ((scaled < 0) & (idx != 0)).to(torch.uint8) << 3
    flat = nib.reshape(*lead, k)
    packed = (flat[..., 0::2] | (flat[..., 1::2] << 4)).to(torch.uint8)
    scales = (exp.reshape(*lead, k // GROUP) + 127).clamp(0, 254).to(torch.uint8)
    sign = torch.where(nib >= 8, -1.0, 1.0)
    deq = (E2M1[(nib & 7).long()] * sign * torch.exp2(exp)).reshape(*lead, k)
    return packed.contiguous(), scales.contiguous(), deq


def stored_dtype(name):
    return torch.float32 if name.endswith(CHECKPOINT_F32) else torch.bfloat16


def generate():
    from safetensors.torch import save_file

    c = config_dict()
    g = torch.Generator().manual_seed(SEED)
    tensors = {}
    for name, shape in sorted(checkpoint_shapes(c).items()):
        value = random_tensor(name, shape, g)
        if name.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
            tensors[name], tensors[name + "_scale"], _ = mxfp4(value)
        else:
            tensors[name] = value.to(stored_dtype(name)).contiguous()
    FIXTURE.mkdir(parents=True, exist_ok=True)
    save_file(tensors, FIXTURE / "model.safetensors", metadata={"format": "pt"})
    (FIXTURE / "config.json").write_text(json.dumps(c, indent=2) + "\n")


def internal_state(raw):
    out = {}
    simple = [
        ("tok_embeddings.weight", "model.embed_tokens.weight"),
        ("norm.weight", "model.norm.weight"),
        ("output.weight", "lm_head.weight"),
    ]
    for a, b in simple:
        out[b] = raw[a]
    layers = sorted({int(k.split(".")[1]) for k in raw if k.startswith("layers.")})
    renames = [
        (".attention_norm.", ".input_layernorm."),
        (".post_attention_norm.", ".post_attention_layernorm."),
        (".ffn_norm.", ".pre_feedforward_layernorm."),
        (".post_ffn_norm.", ".post_feedforward_layernorm."),
        (".post_attention_residual.scale", ".attention_residual_gate.weight"),
        (".post_ffn_residual.scale", ".feedforward_residual_gate.weight"),
        (".attention.wqkv.", ".self_attn.qkv_proj."),
        (".attention.wo.", ".self_attn.o_proj."),
        (".attention.q_norm.", ".self_attn.q_norm."),
        (".attention.k_norm.", ".self_attn.k_norm."),
        (".feed_forward.up.", ".mlp.up_proj."),
        (".feed_forward.down.", ".mlp.down_proj."),
        (".feed_forward.router_bias", ".mlp.gate.e_score_correction_bias"),
        (".feed_forward.expert_output_norm.scale", ".mlp.experts.post_expert_norm.weight"),
        (".feed_forward.shared_expert_output_norm.scale", ".mlp.shared_experts.norm.weight"),
    ]
    for i in layers:
        for k, v in raw.items():
            if not k.startswith(f"layers.{i}."):
                continue
            name = "model." + k
            if k.endswith(("up_proj_scale", "down_proj_scale")):
                continue
            if k.endswith("feed_forward.up_proj") or k.endswith("feed_forward.down_proj"):
                continue
            if k.endswith("feed_forward.gate_kernel"):
                out[f"model.layers.{i}.mlp.gate.linear.weight"] = v.t().contiguous()
                continue
            if k.endswith("feed_forward.shared_up_proj"):
                out[f"model.layers.{i}.mlp.shared_experts.up_proj.weight"] = v.t().contiguous()
                continue
            if k.endswith("feed_forward.shared_down_proj"):
                out[f"model.layers.{i}.mlp.shared_experts.down_proj.weight"] = v.t().contiguous()
                continue
            for a, b in renames:
                name = name.replace(a, b)
            out[name] = v
    return out


def dequantised(path):
    from safetensors.torch import load_file

    raw = load_file(path)
    out = {k: v.float() for k, v in raw.items() if not k.endswith(("feed_forward.up_proj", "feed_forward.down_proj", "_scale")) or k.endswith("residual.scale") or k.endswith("output_norm.scale")}
    experts = {}
    for k, v in raw.items():
        if k.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
            packed, scales = v, raw[k + "_scale"]
            lo, hi = packed & 0x0F, packed >> 4
            nib = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
            sign = torch.where(nib >= 8, -1.0, 1.0)
            exp = (scales.float() - 127).repeat_interleave(GROUP, dim=-1)
            deq = E2M1[(nib & 7).long()] * sign * torch.exp2(exp)
            i = int(k.split(".")[1])
            which = "up_proj" if k.endswith("up_proj") else "down_proj"
            experts[f"model.layers.{i}.mlp.experts.{which}"] = deq.transpose(1, 2).contiguous()
    return out, experts


def build_model():
    from transformers import ErgoConfig, ErgoForCausalLM

    cfg = ErgoConfig(**{k: v for k, v in config_dict().items() if k not in ("architectures", "model_type", "quantization_config", "torch_dtype")})
    cfg._attn_implementation = "eager"
    torch.manual_seed(SEED)
    model = ErgoForCausalLM(cfg).float().eval()
    raw, experts = dequantised(FIXTURE / "model.safetensors")
    state = internal_state(raw)
    state.update(experts)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    assert not missing and not unexpected, (missing, unexpected)
    return model


def prompt_tokens(vocab):
    g = torch.Generator().manual_seed(SEED + 3)
    return torch.randint(0, vocab, (PROMPT,), generator=g)


def logits_of(model, ids, **kw):
    out = model(input_ids=ids[None], **kw)
    return out.logits[0], out


def references(model):
    import transformers

    out = FIXTURE / "reference"
    out.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    ids = prompt_tokens(cfg.vocab_size)
    trace = {}
    handles = [model.model.layers[i].register_forward_hook(lambda _m, _a, o, i=i: trace.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[0].detach().clone())) for i in HIDDEN_LAYERS]
    with torch.inference_mode():
        prefill, state = logits_of(model, ids, use_cache=True)
        for h in handles:
            h.remove()
        hidden = torch.stack([trace[i] for i in HIDDEN_LAYERS])
        past = state.cache if getattr(state, "cache", None) is not None else state.past_key_values
        greedy = [int(prefill[-1].argmax())]
        steps = []
        for _ in range(DECODE):
            row, state = logits_of(model, torch.tensor([greedy[-1]]), cache=past, use_cache=True)
            past = state.cache if getattr(state, "cache", None) is not None else state.past_key_values
            steps.append(row[-1])
            greedy.append(int(row[-1].argmax()))
        decode = torch.stack(steps)
        full, _ = logits_of(model, torch.cat([ids, torch.tensor(greedy[:-1])]))
        recompute = float((full[PROMPT:] - decode).abs().max())
        prefill_gap = float((full[:PROMPT] - prefill).abs().max())
    for name, t in {"prefill": prefill, "decode": decode, "hidden": hidden}.items():
        assert torch.isfinite(t).all(), name
    assert recompute < 1e-3 and prefill_gap < 1e-3, (recompute, prefill_gap)
    prefill.float().numpy().astype(np.float32).tofile(out / f"{NAME}.ref.bin")
    decode.float().numpy().astype(np.float32).tofile(out / f"{NAME}.decode.logits.bin")
    hidden.float().numpy().astype(np.float32).tofile(out / f"{NAME}.hidden.bin")
    meta = {
        "tokens": ids.tolist(),
        "greedy": greedy,
        "vocab": cfg.vocab_size,
        "decode_steps": DECODE,
        "hidden_layers": HIDDEN_LAYERS,
        "hidden_size": cfg.hidden_size,
        "decode_vs_recompute": recompute,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    (out / f"{NAME}.ref.json").write_text(json.dumps(meta) + "\n")
    print(NAME, "prefill", tuple(prefill.shape), "greedy", greedy, "decode vs recompute", recompute)


def fixture_bytes():
    return sum(p.stat().st_size for p in FIXTURE.rglob("*") if p.is_file())


def main():
    torch.set_num_threads(4)
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command in ("all", "fixture"):
        generate()
    model = build_model()
    if command in ("all", "reference"):
        references(model)
    size = fixture_bytes()
    print(NAME, size, "bytes")
    assert size < MAX_BYTES, size


if __name__ == "__main__":
    main()
