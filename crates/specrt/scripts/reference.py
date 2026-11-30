import json
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

PROMPT = (
    "The spec-driven runtime reads a TOML file describing the model, renders CUDA "
    "templates for every operator, and compiles them at load time. A paged key value "
    "cache keeps the attention state between decode steps, so"
)
GREEDY = 32
TINY_SEED = 0
TINY_PREFILL = 1024
TINY_DECODE = 32
TINY_PROMPT = 48
TINY_GREEDY = 64


def tiny_config(head_dim=128):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        attn_output_gate=True,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        eos_token_id=None,
        bos_token_id=None,
        pad_token_id=None,
    )


def tiny_weights(model):
    g = torch.Generator().manual_seed(TINY_SEED)
    out = {}
    for name, p in sorted(model.state_dict().items()):
        if name.endswith("A_log"):
            v = torch.empty(p.shape).uniform_(-5.5, -1.0, generator=g)
        elif name.endswith("dt_bias"):
            v = 2.8 + 4.0 * torch.randn(p.shape, generator=g)
        elif name.endswith("linear_attn.norm.weight"):
            v = torch.empty(p.shape).uniform_(0.8, 1.0, generator=g)
        elif p.dim() == 1:
            v = 0.1 * torch.randn(p.shape, generator=g)
        elif "conv1d" in name:
            v = 0.3 * torch.randn(p.shape, generator=g)
        elif "embed_tokens" in name:
            v = torch.randn(p.shape, generator=g)
        else:
            v = torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5
        out[name] = v.to(torch.bfloat16).contiguous()
    return out


def tiny_model(fixture, head_dim=128):
    from safetensors.torch import load_file, save_file
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(TINY_SEED)
    config = tiny_config(head_dim)
    model = Qwen3_5ForCausalLM(config).float().eval()
    weights = fixture / "model.safetensors"
    if not weights.exists():
        fixture.mkdir(parents=True, exist_ok=True)
        save_file(tiny_weights(model), weights)
        config.to_json_file(fixture / "config.json")
    state = {k: v.float() for k, v in load_file(weights).items()}
    model.load_state_dict(state, strict=True)
    return model


def tiny_moe_config():
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    return Qwen3_5MoeTextConfig(
        vocab_size=1024,
        hidden_size=256,
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        attn_output_gate=True,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        eos_token_id=None,
        bos_token_id=None,
        pad_token_id=None,
    )


def tiny_moe_weights(model):
    g = torch.Generator().manual_seed(TINY_SEED)
    out = {}
    for name, p in sorted(model.state_dict().items()):
        if name.endswith("A_log"):
            v = torch.empty(p.shape).uniform_(-5.5, -1.0, generator=g)
        elif name.endswith("dt_bias"):
            v = 2.8 + 4.0 * torch.randn(p.shape, generator=g)
        elif name.endswith("linear_attn.norm.weight"):
            v = torch.empty(p.shape).uniform_(0.8, 1.0, generator=g)
        elif p.dim() == 1:
            v = 0.1 * torch.randn(p.shape, generator=g)
        elif "conv1d" in name:
            v = 0.3 * torch.randn(p.shape, generator=g)
        elif "embed_tokens" in name:
            v = torch.randn(p.shape, generator=g)
        elif name.endswith("mlp.gate.weight"):
            v = 3.0 * torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5
        else:
            v = torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5
        out[name] = v.to(torch.bfloat16).contiguous()
    return out


def split_experts(state):
    out = {}
    for name, w in state.items():
        if name.endswith("mlp.experts.gate_up_proj"):
            base = name[: -len("gate_up_proj")]
            inter = w.shape[1] // 2
            for e in range(w.shape[0]):
                out[f"{base}{e}.gate_proj.weight"] = w[e, :inter].contiguous()
                out[f"{base}{e}.up_proj.weight"] = w[e, inter:].contiguous()
        elif name.endswith("mlp.experts.down_proj"):
            base = name[: -len("down_proj")]
            for e in range(w.shape[0]):
                out[f"{base}{e}.down_proj.weight"] = w[e].contiguous()
        else:
            out[name] = w
    return out


def fuse_experts(state):
    out, pending = {}, {}
    for name, w in state.items():
        if ".mlp.experts." in name and name.endswith(".weight"):
            head, rest = name.split(".mlp.experts.")
            e, proj = rest.split(".")[0], rest.split(".")[1]
            pending.setdefault(head, {}).setdefault(proj, {})[int(e)] = w
        else:
            out[name] = w
    for head, projs in pending.items():
        count = len(projs["gate_proj"])
        out[f"{head}.mlp.experts.gate_up_proj"] = torch.stack([torch.cat([projs["gate_proj"][e], projs["up_proj"][e]]) for e in range(count)])
        out[f"{head}.mlp.experts.down_proj"] = torch.stack([projs["down_proj"][e] for e in range(count)])
    return out


def tiny_moe_model(fixture):
    from safetensors.torch import load_file, save_file
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(TINY_SEED)
    config = tiny_moe_config()
    model = Qwen3_5MoeForCausalLM(config).float().eval()
    weights = fixture / "model.safetensors"
    if not weights.exists():
        fixture.mkdir(parents=True, exist_ok=True)
        save_file(split_experts(tiny_moe_weights(model)), weights)
        config.to_json_file(fixture / "config.json")
    state = {k: v.float() for k, v in fuse_experts(load_file(weights)).items()}
    model.load_state_dict(state, strict=True)
    return model


FP8_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj")
FP8_BLOCK = 128
FP8_MAX = 448.0


def quantize_fp8_block(w):
    rows, cols = w.shape
    blocks = w.float().reshape(rows // FP8_BLOCK, FP8_BLOCK, cols // FP8_BLOCK, FP8_BLOCK)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.bfloat16)
    s = scale.float()[:, None, :, None]
    q = (blocks / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(rows, cols), scale


def dequantize_fp8_block(q, scale):
    rows, cols = q.shape
    s = scale.float().repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)
    return q.float() * s[:rows, :cols]


def is_fp8_projection(name):
    return name.endswith(".weight") and name.split(".")[-2] in FP8_PROJECTIONS


def write_fp8_shards(src, dst):
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    shards = {}
    for name, w in sorted(load_file(src / "model.safetensors").items()):
        parts = name.split(".")
        shard = f"layers-{parts[2]}.safetensors" if parts[1] == "layers" else "outside.safetensors"
        group = shards.setdefault(shard, {})
        if is_fp8_projection(name):
            group[name], group[name + "_scale_inv"] = quantize_fp8_block(w)
        else:
            group[name] = w
    weight_map = {}
    for shard, tensors in shards.items():
        save_file({k: v.contiguous() for k, v in tensors.items()}, dst / shard)
        weight_map.update({k: shard for k in tensors})
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2))


def dequantized_state(fixture):
    from safetensors.torch import load_file

    index = json.loads((fixture / "model.safetensors.index.json").read_text())
    raw = {}
    for shard in sorted(set(index["weight_map"].values())):
        raw.update(load_file(fixture / shard))
    state = {}
    for name, w in raw.items():
        if name.endswith("_scale_inv"):
            continue
        state[name] = dequantize_fp8_block(w, raw[name + "_scale_inv"]) if w.dtype == torch.float8_e4m3fn else w.float()
    return state


def quantize_activation_fp8(x):
    shape = x.shape
    blocks = x.float().reshape(*shape[:-1], shape[-1] // FP8_BLOCK, FP8_BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    q = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(shape).to(x.dtype)


def quantize_activation_fp8_token(x):
    amax = x.float().abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    return ((x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale).to(x.dtype)


def quantize_token_inputs(model, skip):
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in FP8_PROJECTIONS and name not in skip:
            module.register_forward_pre_hook(lambda _m, args: (quantize_activation_fp8_token(args[0]),))


def quantize_projection_inputs(model):
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in FP8_PROJECTIONS:
            module.register_forward_pre_hook(lambda _m, args: (quantize_activation_fp8(args[0]),))


def tiny_moe_fp8_model(fixture):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    src = fixture.parent / "tiny-qwen3.5-moe"
    if not (fixture / "model.safetensors.index.json").exists():
        write_fp8_shards(src, fixture)
    torch.manual_seed(TINY_SEED)
    model = Qwen3_5MoeForCausalLM(tiny_moe_config()).float().eval()
    state = {k: v.float() for k, v in fuse_experts(dequantized_state(fixture)).items()}
    model.load_state_dict(state, strict=True)
    return model


def write_fp8_channel_shards(src, dst):
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    shards = {}
    for name, w in sorted(load_file(src / "model.safetensors").items()):
        parts = name.split(".")
        shard = f"layers-{parts[2]}.safetensors" if parts[1] == "layers" else "outside.safetensors"
        group = shards.setdefault(shard, {})
        if is_fp8_projection(name):
            group[name], group[name[: -len(".weight")] + ".weight_scale"] = quantize_fp8_channel(w)
        else:
            group[name] = w
    weight_map = {}
    for shard, tensors in shards.items():
        save_file({k: v.contiguous() for k, v in tensors.items()}, dst / shard)
        weight_map.update({k: shard for k in tensors})
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    fp8 = {"num_bits": 8, "type": "float", "symmetric": True, "dynamic": False, "strategy": "channel", "group_size": None}
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {"group_0": {"format": "float-quantized", "weights": fp8, "input_activations": {**fp8, "dynamic": True, "strategy": "token"}, "targets": ["Linear"]}},
        "ignore": ["lm_head", "re:.*mlp.gate$", "re:.*shared_expert_gate$"],
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2))


def channel_state(fixture):
    from safetensors.torch import load_file

    index = json.loads((fixture / "model.safetensors.index.json").read_text())
    raw = {}
    for shard in sorted(set(index["weight_map"].values())):
        raw.update(load_file(fixture / shard))
    return {k: (w.float() * raw[k[: -len(".weight")] + ".weight_scale"].float() if w.dtype == torch.float8_e4m3fn else w.float()) for k, w in raw.items() if not k.endswith(".weight_scale")}


def tiny_moe_fp8_channel_model(fixture):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    src = fixture.parent / "tiny-qwen3.5-moe"
    if not (fixture / "model.safetensors.index.json").exists():
        write_fp8_channel_shards(src, fixture)
    torch.manual_seed(TINY_SEED)
    model = Qwen3_5MoeForCausalLM(tiny_moe_config()).float().eval()
    model.load_state_dict(fuse_experts(channel_state(fixture)), strict=True)
    return model


def tiny_fp8_model(fixture, act_quant=False):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    src = fixture.parent / "tiny-qwen3.5-hd256"
    if not (fixture / "model.safetensors.index.json").exists():
        write_fp8_shards(src, fixture)
    torch.manual_seed(TINY_SEED)
    model = Qwen3_5ForCausalLM(tiny_config(256)).float().eval()
    model.load_state_dict(dequantized_state(fixture), strict=True)
    if act_quant:
        quantize_projection_inputs(model)
    return model


NVFP4_MAX = 6.0
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
TINY_NVFP4_UNTIL = 2


def round_e2m1(x):
    a = x.abs()
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    idx = torch.bucketize(a, bounds, right=False)
    upper_tie = torch.isin(a, torch.tensor([0.75, 1.75, 3.5]))
    idx = torch.where(upper_tie, idx + 1, idx)
    return E2M1_GRID[idx] * torch.sign(x)


def nvfp4_qdq(x, global_scale):
    shape = x.shape
    g = x.float().reshape(*shape[:-1], shape[-1] // 16, 16)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = (amax / NVFP4_MAX * global_scale).clamp(max=FP8_MAX).to(torch.float8_e4m3fn).float()
    step = scale / global_scale
    q = round_e2m1(torch.where(step > 0, g / torch.where(step > 0, step, 1.0), torch.zeros_like(g)).clamp(-6, 6))
    return (q * step).reshape(shape)


def quantize_nvfp4(w, global_scale):
    from compressed_tensors.compressors.nvfp4.helpers import pack_fp4_to_uint8

    rows, cols = w.shape
    g = w.float().reshape(rows, cols // 16, 16)
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = (amax / NVFP4_MAX * global_scale).clamp(max=FP8_MAX).to(torch.float8_e4m3fn)
    step = scale.float() / global_scale
    q = round_e2m1(torch.where(step > 0, g / torch.where(step > 0, step, 1.0), torch.zeros_like(g)).clamp(-6, 6))
    return pack_fp4_to_uint8(q.reshape(rows, cols)), scale.reshape(rows, cols // 16)


def dequantize_nvfp4(packed, scale, global_scale):
    from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8

    rows, half = packed.shape
    q = unpack_fp4_from_uint8(packed, rows, half * 2, dtype=torch.float32)
    return (q.reshape(rows, -1, 16) * (scale.float() / global_scale)[..., None]).reshape(rows, half * 2)


def quantize_fp8_channel(w):
    amax = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.bfloat16)
    q = (w.float() / scale.float()).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def nvfp4_global(amax):
    return torch.tensor([FP8_MAX * NVFP4_MAX / max(float(amax), 1e-12)], dtype=torch.float32)


def calibrate_mlp_inputs(src, suffixes=("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")):
    model = tiny_model(src, 256)
    amax = {}

    def hook(name):
        def f(_m, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].abs().max()))
        return f

    for name, module in model.named_modules():
        if name.endswith(suffixes):
            module.register_forward_pre_hook(hook(name))
    with torch.inference_mode():
        model(tiny_tokens(TINY_PREFILL, 1)[None])
    return amax


def write_nvfp4_shards(src, dst):
    from safetensors.torch import load_file, save_file

    amax = calibrate_mlp_inputs(src)
    dst.mkdir(parents=True, exist_ok=True)
    weights = load_file(src / "model.safetensors")
    shards, targets = {}, {"group_0": [], "group_1": []}
    for name, w in sorted(weights.items()):
        parts = name.split(".")
        shard = f"layers-{parts[2]}.safetensors" if parts[1] == "layers" else "outside.safetensors"
        group = shards.setdefault(shard, {})
        module = name[: -len(".weight")]
        nvfp4 = module.split(".")[-1] in ("gate_proj", "up_proj", "down_proj") and int(parts[2]) < TINY_NVFP4_UNTIL
        target = "model.language_model." + module[len("model."):]
        if is_fp8_projection(name) and nvfp4:
            mlp = module.rsplit(".", 1)[0]
            peers = [module] if module.endswith("down_proj") else [mlp + ".gate_proj", mlp + ".up_proj"]
            wgs = nvfp4_global(max(float(weights[p + ".weight"].float().abs().max()) for p in peers))
            igs = nvfp4_global(amax[peers[0]])
            packed, scale = quantize_nvfp4(w, wgs)
            group[module + ".weight_packed"] = packed
            group[module + ".weight_scale"] = scale
            group[module + ".weight_global_scale"] = wgs
            group[module + ".input_global_scale"] = igs
            targets["group_1"].append(target)
        elif is_fp8_projection(name):
            group[name], group[module + ".weight_scale"] = quantize_fp8_channel(w)
            targets["group_0"].append(target)
        else:
            group[name] = w
    weight_map = {}
    for shard, tensors in shards.items():
        renamed = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v.contiguous() for k, v in tensors.items()}
        save_file(renamed, dst / shard)
        weight_map.update({k: shard for k in renamed})
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    fp8_args = {"num_bits": 8, "type": "float", "symmetric": True, "dynamic": False, "strategy": "channel", "group_size": None}
    fp4_args = {"num_bits": 4, "type": "float", "symmetric": True, "dynamic": False, "strategy": "tensor_group", "group_size": 16, "scale_dtype": "torch.float8_e4m3fn"}
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "group_0": {"format": "float-quantized", "weights": fp8_args, "input_activations": {**fp8_args, "dynamic": True, "strategy": "token"}, "targets": targets["group_0"]},
            "group_1": {"format": "nvfp4-pack-quantized", "weights": fp4_args, "input_activations": {**fp4_args, "dynamic": "local"}, "targets": targets["group_1"]},
        },
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2))


NVFP4_PEERS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("in_proj_qkv", "in_proj_z"))


def nvfp4_peers(module):
    parent, leaf = module.rsplit(".", 1)
    group = next((g for g in NVFP4_PEERS if leaf in g), (leaf,))
    return [f"{parent}.{p}" for p in group]


def write_nvfp4_all_shards(src, dst):
    from safetensors.torch import load_file, save_file

    amax = calibrate_mlp_inputs(src, tuple("." + p for p in FP8_PROJECTIONS))
    dst.mkdir(parents=True, exist_ok=True)
    weights = load_file(src / "model.safetensors")
    shards = {}
    for name, w in sorted(weights.items()):
        parts = name.split(".")
        shard = f"layers-{parts[2]}.safetensors" if parts[1] == "layers" else "outside.safetensors"
        group = shards.setdefault(shard, {})
        module = name[: -len(".weight")]
        if is_fp8_projection(name):
            peers = [p for p in nvfp4_peers(module) if p + ".weight" in weights]
            wgs = nvfp4_global(max(float(weights[p + ".weight"].float().abs().max()) for p in peers))
            igs = nvfp4_global(max(amax[p] for p in peers))
            packed, scale = quantize_nvfp4(w, wgs)
            group[module + ".weight_packed"] = packed
            group[module + ".weight_scale"] = scale
            group[module + ".weight_global_scale"] = wgs
            group[module + ".input_global_scale"] = igs
        else:
            group[name] = w
    weight_map = {}
    for shard, tensors in shards.items():
        renamed = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v.contiguous() for k, v in tensors.items()}
        save_file(renamed, dst / shard)
        weight_map.update({k: shard for k in renamed})
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    fp4_args = {"num_bits": 4, "type": "float", "symmetric": True, "dynamic": False, "strategy": "tensor_group", "group_size": 16, "scale_dtype": "torch.float8_e4m3fn"}
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {"group_0": {"format": "nvfp4-pack-quantized", "weights": fp4_args, "input_activations": {**fp4_args, "dynamic": "local"}, "targets": ["Linear"]}},
        "ignore": ["lm_head"],
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2))


def nvfp4_state(fixture):
    from safetensors.torch import load_file

    index = json.loads((fixture / "model.safetensors.index.json").read_text())
    raw = {}
    for shard in sorted(set(index["weight_map"].values())):
        raw.update(load_file(fixture / shard))
    return dequantize_compressed(raw)


def dequantize_compressed(raw):
    state, input_scales = {}, {}
    for name, w in raw.items():
        if name.endswith(".weight_packed"):
            m = name[: -len(".weight_packed")]
            state[m + ".weight"] = dequantize_nvfp4(w, raw[m + ".weight_scale"], raw[m + ".weight_global_scale"])
            input_scales[m] = raw[m + ".input_global_scale"]
        elif name.endswith((".weight_scale", "_global_scale", ".k_scale", ".v_scale")):
            continue
        elif w.dtype == torch.float8_e4m3fn:
            state[name] = w.float() * raw[name[: -len(".weight")] + ".weight_scale"].float()
        else:
            state[name] = w.float()
    return state, input_scales


def quantize_nvfp4_inputs(model, input_scales, prefix="model.language_model."):
    for name, module in model.named_modules():
        key = prefix + name[len("model."):] if name.startswith("model.") else name
        if key in input_scales:
            gs = input_scales[key]
            module.register_forward_pre_hook(lambda _m, args, gs=gs: (nvfp4_qdq(args[0], gs).to(args[0].dtype),))


def tiny_nvfp4_model(fixture, act_quant=False, every_linear=False):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    src = fixture.parent / "tiny-qwen3.5-hd256"
    if not (fixture / "model.safetensors.index.json").exists():
        (write_nvfp4_all_shards if every_linear else write_nvfp4_shards)(src, fixture)
    torch.manual_seed(TINY_SEED)
    model = Qwen3_5ForCausalLM(tiny_config(256)).float().eval()
    state, input_scales = nvfp4_state(fixture)
    model.load_state_dict({k.replace("model.language_model.", "model."): v for k, v in state.items() if not k.startswith("mtp.")}, strict=True)
    if act_quant:
        quantize_nvfp4_inputs(model, input_scales)
    return model


TINY_MTP_PROMPT = 96


def tiny_mtp_weights(config):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    g = torch.Generator().manual_seed(TINY_SEED + 7)
    h = config.hidden_size
    full = config.layer_types.index("full_attention")
    layer = Qwen3_5DecoderLayer(config, full)
    out = {}
    for name, p in sorted(layer.state_dict().items()):
        v = 0.1 * torch.randn(p.shape, generator=g) if p.dim() == 1 else torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5
        out[f"mtp.layers.0.{name}"] = v
    out["mtp.fc.weight"] = torch.randn((h, 2 * h), generator=g) / (2 * h) ** 0.5
    for n in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
        out[f"mtp.{n}.weight"] = 0.1 * torch.randn((h,), generator=g)
    return {k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}


def write_mtp_fixture(src, dst):
    import shutil
    from safetensors.torch import save_file

    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix == ".safetensors":
            shutil.copy(f, dst / f.name)
    config = json.loads((src / "config.json").read_text())
    config["mtp_num_hidden_layers"] = 1
    config["mtp_use_dedicated_embeddings"] = False
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    torch.manual_seed(TINY_SEED)
    weights = tiny_mtp_weights(tiny_config(256))
    save_file(weights, dst / "mtp.safetensors")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    index["weight_map"].update({k: "mtp.safetensors" for k in weights})
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))


class TinyMtp(torch.nn.Module):
    def __init__(self, config, state):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

        super().__init__()
        h = config.hidden_size
        self.full = config.layer_types.index("full_attention")
        self.layer = Qwen3_5DecoderLayer(config, self.full)
        self.fc = torch.nn.Linear(2 * h, h, bias=False)
        self.norm = Qwen3_5RMSNorm(h, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(h, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(h, eps=config.rms_norm_eps)
        own = {k[len("mtp."):].replace("layers.0.", "layer."): v.float() for k, v in state.items() if k.startswith("mtp.")}
        self.load_state_dict(own, strict=True)

    def forward(self, model, tokens, hidden, positions):
        from transformers.masking_utils import create_causal_mask

        e = self.pre_fc_norm_embedding(model.model.embed_tokens(tokens))
        x = self.fc(torch.cat([e, self.pre_fc_norm_hidden(hidden)], dim=-1))
        pos = positions[None]
        rope = model.model.rotary_emb(x, pos[None].expand(3, 1, -1))
        mask = create_causal_mask(config=model.config, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=pos)
        x = self.layer(x, position_embeddings=rope, attention_mask=mask, position_ids=pos)
        g = self.norm(x)
        return model.lm_head(g)[0], g[0]


def tiny_mtp(fixture, out_dir):
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    if not (fixture / "mtp.safetensors").exists():
        write_mtp_fixture(fixture.parent / "tiny-qwen3.5-nvfp4", fixture)
    model = tiny_nvfp4_model(fixture)
    mtp = TinyMtp(model.config, load_file(fixture / "mtp.safetensors")).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = {"torch": torch.__version__, "transformers": __import__("transformers").__version__}
    with torch.inference_mode():
        ids = tiny_tokens(TINY_MTP_PROMPT, 5)
        out = model.model(ids[None])
        hidden = out.last_hidden_state
        target = model.lm_head(hidden)[0]
        t = int(target[-1].argmax())
        nxt = torch.cat([ids[1:], torch.tensor([t])])
        logits, mtp_hidden = mtp(model, nxt[None], hidden, torch.arange(TINY_MTP_PROMPT))
        d1 = int(logits[-1].argmax())
        chain_tokens = torch.cat([nxt, torch.tensor([d1])])
        chain_hidden = torch.cat([hidden, mtp_hidden[None, -1:]], dim=1)
        chain, _ = mtp(model, chain_tokens[None], chain_hidden, torch.arange(TINY_MTP_PROMPT + 1))
    save(
        out_dir,
        "tinymtp-prompt",
        {"hidden": hidden[0], "target": target, "logits": logits, "chain": chain[-1]},
        {"tokens": ids.tolist(), "first": t, "draft": d1, "chain_draft": int(chain[-1].argmax()), **versions},
    )
    print("tiny mtp", fixture, "->", out_dir)


def tiny_tokens(n, salt):
    g = torch.Generator().manual_seed(TINY_SEED + salt)
    return torch.randint(0, 1024, (n,), generator=g)


def layer_outputs(model):
    seen = []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out: seen.append(out[0] if isinstance(out, tuple) else out))
        for layer in model.model.layers
    ]
    return seen, hooks


def linear_states(cache, model):
    conv, rec = [], []
    for i, kind in enumerate(model.config.layer_types):
        if kind == "linear_attention":
            layer = cache.layers[i]
            conv.append(layer.conv_states[0][0])
            rec.append(layer.recurrent_states[0][0])
    return torch.stack(conv), torch.stack(rec)


def save(out_dir, name, arrays, meta):
    for key, value in arrays.items():
        value.detach().float().numpy().astype(np.float32).tofile(out_dir / f"{name}.{key}.bin")
    (out_dir / f"{name}.json").write_text(json.dumps(meta))


def tiny(fixture, out_dir, head_dim=128, fp8=False, act_quant=False, nvfp4=False, moe=False, moe_fp8=False, nvfp4_all=False, moe_fp8_channel=False):
    from transformers import DynamicCache

    torch.set_num_threads(4)
    if moe_fp8_channel:
        model = tiny_moe_fp8_channel_model(fixture)
        prefix = "tinymoefp8ch"
    elif moe_fp8:
        model = tiny_moe_fp8_model(fixture)
        prefix = "tinymoefp8"
    elif moe:
        model = tiny_moe_model(fixture)
        prefix = "tinymoe"
    elif nvfp4_all:
        model = tiny_nvfp4_model(fixture, act_quant, every_linear=True)
        prefix = "tinynvfp4allact" if act_quant else "tinynvfp4all"
    elif nvfp4:
        model = tiny_nvfp4_model(fixture, act_quant)
        prefix = "tinynvfp4act" if act_quant else "tinynvfp4"
    else:
        model = tiny_fp8_model(fixture, act_quant) if fp8 else tiny_model(fixture, head_dim)
        prefix = ("tinyfp8act" if act_quant else "tinyfp8") if fp8 else "tiny" if head_dim == 128 else f"tiny{head_dim}"
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = {"torch": torch.__version__, "transformers": __import__("transformers").__version__}
    with torch.inference_mode():
        ids = tiny_tokens(TINY_PREFILL, 1)
        seen, hooks = layer_outputs(model)
        cache = DynamicCache(config=model.config)
        logits = model(ids[None], past_key_values=cache, use_cache=True).logits[0]
        for h in hooks:
            h.remove()
        conv, rec = linear_states(cache, model)
        save(
            out_dir,
            f"{prefix}-prefill",
            {"layers": torch.stack([s[0] for s in seen]), "logits": logits, "conv": conv, "state": rec},
            {"tokens": ids.tolist(), **versions},
        )
        ids = tiny_tokens(TINY_DECODE, 2)
        seen, hooks = layer_outputs(model)
        cache = DynamicCache(config=model.config)
        steps = []
        for t in ids:
            steps.append(model(t.view(1, 1), past_key_values=cache, use_cache=True).logits[0, -1])
        for h in hooks:
            h.remove()
        conv, rec = linear_states(cache, model)
        per_step = torch.stack([s[0, -1] for s in seen]).view(TINY_DECODE, -1, model.config.hidden_size)
        save(
            out_dir,
            f"{prefix}-decode",
            {"layers": per_step, "logits": torch.stack(steps), "conv": conv, "state": rec},
            {"tokens": ids.tolist(), **versions},
        )
        ids = tiny_tokens(TINY_PROMPT, 3)
        logits = model(ids[None]).logits[0]
        greedy = model.generate(ids[None], max_new_tokens=TINY_GREEDY, do_sample=False)[0, TINY_PROMPT:]
        save(out_dir, f"{prefix}-greedy", {"logits": logits}, {"tokens": ids.tolist(), "greedy": greedy.tolist(), **versions})
    print("tiny", fixture, "->", out_dir)


def snapshot_dir(repo):
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snaps = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
    return next(d for d in sorted(snaps.iterdir()) if (d / "model.safetensors.index.json").exists())


def real_prompt_ids(tok):
    return tok(PROMPT + " " + PROMPT).input_ids[:64]


def slice_rows(src, vocab):
    tok = AutoTokenizer.from_pretrained(src)
    used = sorted(set(real_prompt_ids(tok)))
    rest = [i for i in range(vocab) if i not in set(used)][: vocab - len(used)]
    return sorted(used + rest)


def real_slice(repo, dst, layers, vocab):
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = snapshot_dir(repo)
    rows = torch.tensor(slice_rows(src, vocab))
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    dst.mkdir(parents=True, exist_ok=True)
    keep = {}
    for name, shard in index.items():
        parts = name.split(".")
        if name.startswith("model.language_model.layers.") and int(parts[3]) < layers:
            keep.setdefault(f"layers-{parts[3]}.safetensors", []).append((name, shard))
        elif name in ("model.language_model.embed_tokens.weight", "lm_head.weight", "model.language_model.norm.weight"):
            keep.setdefault("outside.safetensors", []).append((name, shard))
    weight_map = {}
    for out, names in sorted(keep.items()):
        tensors = {}
        for name, shard in names:
            with safe_open(src / shard, "pt") as f:
                t = f.get_tensor(name)
            if name.endswith("embed_tokens.weight") or name == "lm_head.weight":
                t = t[rows]
            tensors[name] = t.contiguous()
            weight_map[name] = out
        save_file(tensors, dst / out)
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    config = json.loads((src / "config.json").read_text())
    text = config["text_config"]
    text["num_hidden_layers"] = layers
    text["layer_types"] = text["layer_types"][:layers]
    text["vocab_size"] = vocab
    q = config["quantization_config"]
    if q.get("quant_method") == "compressed-tensors":
        prefix = "model.language_model.layers."
        for g in q["config_groups"].values():
            g["targets"] = [t for t in g["targets"] if t.startswith(prefix) and int(t[len(prefix):].split(".")[0]) < layers]
        config["quantization_config"] = {k: q[k] for k in ("quant_method", "format", "config_groups")}
    else:
        config["quantization_config"] = {k: q[k] for k in ("activation_scheme", "fmt", "quant_method", "weight_block_size")}
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    for f in ("tokenizer.json", "tokenizer_config.json"):
        (dst / f).write_bytes((src / f).read_bytes())
    (dst / "vocab_rows.json").write_text(json.dumps(rows.tolist()))


def real_slice_reference(repo, fixture, out_dir, layers, vocab):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    if not (fixture / "model.safetensors.index.json").exists():
        real_slice(repo, fixture, layers, vocab)
    torch.set_num_threads(16)
    text = json.loads((fixture / "config.json").read_text())["text_config"]
    config = Qwen3_5TextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    compressed = json.loads((fixture / "config.json").read_text())["quantization_config"]["quant_method"] == "compressed-tensors"
    if compressed:
        from safetensors.torch import load_file

        index = json.loads((fixture / "model.safetensors.index.json").read_text())
        raw = {}
        for shard in sorted(set(index["weight_map"].values())):
            raw.update(load_file(fixture / shard))
        dequantised = dequantize_compressed(raw)[0]
    else:
        dequantised = dequantized_state(fixture)
    state = {k.replace("model.language_model.", "model."): v for k, v in dequantised.items()}
    model.load_state_dict(state, strict=True, assign=True)
    model = model.float().eval()
    model.model.rotary_emb.__init__(config)
    tok = AutoTokenizer.from_pretrained(fixture)
    rows = {r: i for i, r in enumerate(json.loads((fixture / "vocab_rows.json").read_text()))}
    ids = torch.tensor([rows[t] for t in real_prompt_ids(tok)])
    versions = {"torch": torch.__version__, "transformers": __import__("transformers").__version__}
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        seen, hooks = layer_outputs(model)
        logits = model(ids[None]).logits[0]
        for h in hooks:
            h.remove()
    save(out_dir, "real27b-slice" + ("-nvfp4" if compressed else ""), {"layers": torch.stack([s[0] for s in seen]), "logits": logits},
         {"tokens": ids.tolist(), "layers": layers, "vocab": vocab, **versions})
    print("real slice", fixture, len(ids), "tokens ->", out_dir)


REAL_PROMPTS = [
    "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable metal type, oil based ink and a screw press adapted from wine making. Within fifty years presses had spread to more than two hundred cities across Europe, and printers in Venice alone had issued several thousand editions. As paper mills multiplied and type founders sold standard fonts, the cost of a book fell",
    "def merge_sorted(a, b):\n    \"\"\"Merge two sorted lists into one sorted list in linear time.\"\"\"\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n",
    "Photosynthesis converts light energy into chemical energy. In the light dependent reactions, water is split and oxygen is released, while ATP and NADPH are produced. The Calvin cycle then uses that ATP and NADPH to fix carbon dioxide into three carbon sugars, regenerating the acceptor molecule ribulose bisphosphate on each turn. Measured against the sunlight that falls on a leaf, the overall efficiency of the process is",
    "Dear hiring committee, I am writing to apply for the position of senior network engineer. Over the past eight years I have designed and operated BGP edge routing for a regional provider, migrated two data centres to an EVPN fabric, and led the on call rotation for a team of six engineers across three time zones. In my current role",
    "Question: A train leaves the station at 9:00 travelling at 80 km/h. A second train leaves the same station at 10:30 on the same track travelling at 120 km/h. At what time does the second train catch the first? Answer: Let t be the time in hours after 10:30. The first train has a head start of",
]
REAL_PROMPT_LEN = 64
REAL_NEW = 32


def real_prompts(repo, out_dir):
    tok = AutoTokenizer.from_pretrained(snapshot_dir(repo))
    prompts = []
    for text in REAL_PROMPTS:
        ids = tok(text).input_ids
        assert len(ids) >= REAL_PROMPT_LEN, f"prompt has only {len(ids)} tokens"
        prompts.append(ids[:REAL_PROMPT_LEN])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real27b-prompts.json").write_text(json.dumps({"prompts": prompts, "new_tokens": REAL_NEW}))
    print("wrote", len(prompts), "prompts of", REAL_PROMPT_LEN, "tokens")


def real_full(repo, out_dir, seq_file, act_quant):
    from safetensors import safe_open
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding

    torch.set_num_threads(int(os.environ.get("REF_THREADS", "24")))
    src = snapshot_dir(repo)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    text = json.loads((src / "config.json").read_text())["text_config"]
    config = Qwen3_5TextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    config._attn_implementation = "sdpa"
    seqs = json.loads(seq_file.read_text())["sequences"]
    compressed = json.loads((src / "config.json").read_text())["quantization_config"]["quant_method"] == "compressed-tensors"
    handles = {}

    def tensor(name):
        shard = index[name]
        if shard not in handles:
            handles[shard] = safe_open(src / shard, "pt")
        return handles[shard].get_tensor(name)

    def weights(prefix):
        names = [n for n in index if n.startswith(prefix) and not n.endswith("_scale_inv")]
        if compressed:
            state, input_scales = dequantize_compressed({n: tensor(n) for n in names})
            return {k[len(prefix):]: v for k, v in state.items()}, {k[len(prefix):]: v for k, v in input_scales.items()}
        out = {}
        for n in names:
            w = tensor(n)
            out[n[len(prefix):]] = dequantize_fp8_block(w, tensor(n + "_scale_inv")) if w.dtype == torch.float8_e4m3fn else w.float()
        return out, {}

    root = "model.language_model."
    started = time.time()
    embed = tensor(root + "embed_tokens.weight")
    hidden = [embed[torch.tensor(s)].float()[None] for s in seqs]
    del embed
    rotary = Qwen3_5TextRotaryEmbedding(config)
    trace = []
    with torch.inference_mode():
        for i in range(config.num_hidden_layers):
            layer = Qwen3_5DecoderLayer(config, i).float().eval()
            state, input_scales = weights(f"{root}layers.{i}.")
            layer.load_state_dict(state, strict=True)
            if act_quant and compressed:
                quantize_nvfp4_inputs(layer, input_scales, prefix="")
                quantize_token_inputs(layer, skip=input_scales)
            elif act_quant:
                quantize_projection_inputs(layer)
            for p, h in enumerate(hidden):
                pos = torch.arange(h.shape[1])[None]
                emb = rotary(h, pos)
                hidden[p] = layer(h, position_embeddings=emb, attention_mask=None, position_ids=pos)
            trace.append(hidden[0][0, :REAL_PROMPT_LEN].clone())
            del layer
            print(f"layer {i} {time.time() - started:.0f}s", flush=True)
        norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.load_state_dict({"weight": tensor(root + "norm.weight").float()})
        head = tensor("lm_head.weight").float()
        logits = torch.stack([norm(h[0]) @ head.T for h in hidden])
    name = ("real27b-ref-act" if act_quant else "real27b-ref") + os.environ.get("REF_SUFFIX", "")
    versions = {"torch": torch.__version__, "transformers": __import__("transformers").__version__}
    save(out_dir, name, {"logits": logits, "layers": torch.stack(trace)},
         {"sequences": seqs, "argmax": logits.argmax(-1).tolist(), "act_quant": act_quant, "secs": time.time() - started, **versions})
    print(name, "done in", f"{time.time() - started:.0f}s")


NVFP4_REPO = "orcarouter/Qwen3.8-27B-Uncensored-NVFP4"
NVFP4_ROWS = {"gate_proj": [0, 1, 4095, 17407], "up_proj": [0, 9000], "down_proj": [0, 2561, 5119]}
NVFP4_LAYERS = [0, 30, 55]
FP8_CHANNEL_ROWS = [
    (56, "mlp.gate_proj", [0, 17407]),
    (63, "mlp.down_proj", [5119]),
    (0, "linear_attn.in_proj_qkv", [0, 10239]),
    (0, "linear_attn.in_proj_z", [6143]),
    (3, "self_attn.o_proj", [0, 4000]),
]


def real_mtp(repo, out_dir):
    from safetensors import safe_open
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    torch.set_num_threads(16)
    snap = snapshot_dir(repo)
    cfg = json.loads((snap / "config.json").read_text())["text_config"]
    cfg = {k: v for k, v in cfg.items() if k not in ("quantization_config",)}
    config = Qwen3_5TextConfig(**cfg)
    config._attn_implementation = "eager"
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(name):
        with safe_open(snap / index[name], "pt") as f:
            return f.get_tensor(name)

    state = {k: tensor(k) for k in index if k.startswith("mtp.")}
    mtp = TinyMtp(config, state).eval()
    embed = torch.nn.Embedding.from_pretrained(tensor("model.language_model.embed_tokens.weight").float())
    head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    head.weight.data = tensor("lm_head.weight").float()
    norm_w = tensor("model.language_model.norm.weight").float()
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    class Shell:
        pass

    model = Shell()
    model.config = config
    model.model = Shell()
    model.model.embed_tokens = embed
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)
    model.lm_head = head
    records = json.loads((out_dir / "real27b-mtp.json").read_text())
    report = []
    with torch.inference_mode():
        for r in records:
            ids = torch.tensor(r["tokens"])
            n = len(ids)
            x = torch.from_numpy(np.fromfile(out_dir / f"{r['name']}.hidden.bin", dtype=np.float32)).view(1, n, -1)
            var = x.pow(2).mean(-1, keepdim=True)
            hidden = x * torch.rsqrt(var + config.rms_norm_eps) * (1.0 + norm_w)
            first = int(head(hidden[0, -1]).argmax())
            nxt = torch.cat([ids[1:], torch.tensor([first])])
            logits, g = mtp(model, nxt[None], hidden, torch.arange(n))
            d1 = int(logits[-1].argmax())
            chain, _ = mtp(model, torch.cat([nxt, torch.tensor([d1])])[None], torch.cat([hidden, g[None, -1:]], dim=1), torch.arange(n + 1))
            ours = torch.from_numpy(np.fromfile(out_dir / f"{r['name']}.chain.bin", dtype=np.float32))
            p = torch.log_softmax(chain[-1], -1)
            q = torch.log_softmax(ours, -1)
            kl = float((p.exp() * (p - q)).sum())
            rel = float((ours - chain[-1]).abs().max() / chain[-1].abs().max())
            gen = slice(r["prompt"], n - 1)
            hits = (logits[:-1].argmax(-1) == nxt[1:])[gen]
            report.append({"name": r["name"], "drafts": [d1, int(chain[-1].argmax())], "specrt": r["drafts"], "kl": kl, "rel": rel, "generated_next_next": float(hits.float().mean())})
            print(report[-1], flush=True)
    (out_dir / "real27b-mtp-oracle.json").write_text(json.dumps(report))


def nvfp4_dequant(out_dir):
    from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
    from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8
    from compressed_tensors.quantization.lifecycle.forward import dequantize
    from safetensors import safe_open

    src = snapshot_dir(NVFP4_REPO)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(name):
        with safe_open(src / index[name], "pt") as f:
            return f.get_tensor(name)

    rows_f32, rows_bf16, entries = [], [], []
    for layer in NVFP4_LAYERS:
        for proj, rows in NVFP4_ROWS.items():
            p = f"model.language_model.layers.{layer}.mlp.{proj}"
            sd = {k: tensor(f"{p}.{k}") for k in ("weight_packed", "weight_scale", "weight_global_scale")}
            sel = {"weight_packed": sd["weight_packed"][rows], "weight_scale": sd["weight_scale"][rows], "weight_global_scale": sd["weight_global_scale"]}
            m, n = sel["weight_packed"].shape
            q = unpack_fp4_from_uint8(sel["weight_packed"], m, n * 2, dtype=torch.float32)
            w32 = dequantize(x_q=q, scale=sel["weight_scale"].to(torch.float32), global_scale=sel["weight_global_scale"], dtype=torch.float32)
            w16 = NVFP4PackedCompressor.decompress(dict(sel), scheme=None)["weight"]
            rows_f32.append(w32)
            rows_bf16.append(w16.float())
            entries.append({"kind": "nvfp4", "layer": layer, "proj": proj, "rows": rows, "cols": n * 2})
    for layer, proj, rows in FP8_CHANNEL_ROWS:
        p = f"model.language_model.layers.{layer}.{proj}"
        w, s = tensor(f"{p}.weight")[rows], tensor(f"{p}.weight_scale")[rows]
        w32 = dequantize(x_q=w, scale=s.to(torch.float32), dtype=torch.float32)
        rows_f32.append(w32)
        rows_bf16.append(w32.to(torch.bfloat16).float())
        entries.append({"kind": "fp8_channel", "layer": layer, "proj": proj, "rows": rows, "cols": w.shape[1]})
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cat([r.flatten() for r in rows_f32]).numpy().astype(np.float32).tofile(out_dir / "nvfp4-dequant.f32.bin")
    torch.cat([r.flatten() for r in rows_bf16]).numpy().astype(np.float32).tofile(out_dir / "nvfp4-dequant.bf16.bin")
    versions = {"torch": torch.__version__, "compressed_tensors": __import__("compressed_tensors").__version__}
    (out_dir / "nvfp4-dequant.json").write_text(json.dumps({"entries": entries, **versions}))
    print("nvfp4 dequant", len(entries), "tensors ->", out_dir)


def main():
    if sys.argv[1] == "nvfp4-dequant":
        nvfp4_dequant(Path(sys.argv[2]))
        return
    if sys.argv[1] == "real-prompts":
        real_prompts(sys.argv[2], Path(sys.argv[3]))
        return
    if sys.argv[1] == "real-full":
        real_full(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), len(sys.argv) > 5 and sys.argv[5] == "act")
        return
    if sys.argv[1] == "real-slice":
        real_slice_reference(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
        return
    if sys.argv[1] == "tiny":
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 128)
        return
    if sys.argv[1] == "tiny-moe":
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, moe=True)
        return
    if sys.argv[1] == "tiny-moe-fp8":
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, moe_fp8=True)
        return
    if sys.argv[1] == "tiny-moe-fp8-channel":
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, moe_fp8_channel=True)
        return
    if sys.argv[1] == "tiny-nvfp4":
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, nvfp4=True)
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, nvfp4=True, act_quant=True)
        return
    if sys.argv[1] == "tiny-nvfp4-all":
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, nvfp4_all=True)
        return
    if sys.argv[1] == "tiny-mtp":
        tiny_mtp(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if sys.argv[1] == "real-mtp":
        real_mtp(sys.argv[2], Path(sys.argv[3]))
        return
    if sys.argv[1] == "tiny-fp8":
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, fp8=True)
        tiny(Path(sys.argv[2]), Path(sys.argv[3]), 256, fp8=True, act_quant=True)
        return
    spec_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    spec = tomllib.loads(spec_path.read_text())
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(spec["repo"])
    config = AutoConfig.from_pretrained(spec["repo"])
    config.sliding_window = None
    scaling = spec["rope"].get("scaling")
    if scaling:
        original = getattr(config, "rope_parameters", None) or {}
        theta = original.get("rope_theta", getattr(config, "rope_theta", None))
        params = {
            "rope_theta": theta,
            "rope_type": scaling["kind"],
            "factor": scaling["factor"],
            **{k: v for k, v in scaling.items() if k not in ("kind", "factor", "original_max_positions", "yarn")},
            **scaling.get("yarn", {}),
            **({"original_max_position_embeddings": int(scaling["original_max_positions"])} if "original_max_positions" in scaling else {}),
        }
        config.rope_parameters = params
        config.rope_scaling = params
    if spec["mlp"]["activation"] == "geglu":
        config.hidden_act = "gelu_pytorch_tanh"
    model = AutoModelForCausalLM.from_pretrained(spec["repo"], config=config, torch_dtype=torch.float32)
    model.eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    with torch.inference_mode():
        logits = model(ids).logits[0].float().numpy()
        greedy = model.generate(ids, max_new_tokens=GREEDY, do_sample=False)[0, ids.shape[1]:]
    out_dir.mkdir(parents=True, exist_ok=True)
    name = spec["name"]
    logits.astype(np.float32).tofile(out_dir / f"{name}.ref.bin")
    meta = {
        "tokens": ids[0].tolist(),
        "vocab": logits.shape[1],
        "greedy": greedy.tolist(),
        "greedy_text": tok.decode(greedy),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
    }
    (out_dir / f"{name}.ref.json").write_text(json.dumps(meta))
    print(name, len(meta["tokens"]), "tokens", repr(meta["greedy_text"]))


if __name__ == "__main__":
    main()
