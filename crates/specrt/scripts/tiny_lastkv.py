import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import tiny_qwen4_exp as base

NAME = "tiny-lastkv"
FIXTURE = base.ROOT / "tests/fixtures" / NAME
ADAPTERS = "lastkv_alphas.safetensors"
SEED = 5
PROMPT = 60
DECODE = 6
RANK = 4

SHARED = dict(
    lastkv_chunk_size=8,
    lastkv_kv_policy="custom",
    lastkv_donor_layers=[2],
    lastkv_consumer_to_donor={"1": 2, "3": 2},
    lastkv_use_prev_chunk_blend=False,
    lastkv_prev_chunk_mode="sliding_1c",
    lastkv_keep_own_indexer=True,
    lastkv_sink_tokens=4,
    lastkv_use_cross_head_dual_donor=True,
    lastkv_use_dyn_adapter=True,
    lastkv_dyn_rank=RANK,
    lastkv_use_kv_adapter=True,
    lastkv_alphas_path=ADAPTERS,
)

base.NAME = NAME
base.FIXTURE = FIXTURE
base.PROMPT = PROMPT
base.TEXT = {
    **base.TEXT,
    "head_dim": 64,
    "ple_layer_ids": [1],
    "layer_types": ["linear_attention", "full_attention", "full_attention", "full_attention"],
}


TABLE = "ngram_embedding."
stock_real, stock_internal = base.to_real, base.to_internal


def to_real(name, value):
    if not name.endswith(TABLE + "weight"):
        return stock_real(name, value)
    parts = value.chunk(base.TEXT["split_ngram_parts"])
    return {f"{name.removesuffix('weight')}shard_{i}.weight": p.contiguous() for i, p in enumerate(parts)}


def to_internal(tensors):
    shards = {n: v for n, v in tensors.items() if TABLE + "shard_" in n}
    out = stock_internal({n: v for n, v in tensors.items() if n not in shards})
    order = sorted(shards, key=lambda n: int(n.split("shard_")[1].split(".")[0]))
    out[order[0].split("shard_")[0] + "weight"] = torch.cat([shards[n] for n in order])
    return out


base.to_real, base.to_internal = to_real, to_internal


def unit(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def rms(x):
    return torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def shared_queries(q, w, rope):
    rows, heads, dim = q.shape
    kv = w["mk_rope_a_hi"].shape[0]
    half, nope = rope // 2, dim - rope
    owner = torch.arange(heads, device=q.device) // (heads // kv)
    a, b = w["mk_rope_a_hi"][:, owner], w["mk_rope_b_hi"][:, owner]
    q0, q1 = q[..., :half].unsqueeze(1), q[..., half:rope].unsqueeze(1)
    first, second = a * q0 + b * q1, a * q1 - b * q0
    mix = w["mk_nope_hi"].view(kv * nope, kv, nope)[:, owner]
    flat = torch.einsum("rhk,ohk->rho", q[..., rope:], mix)
    u = unit(q[..., rope:])
    act = F.silu(torch.einsum("rhk,hkz->rhz", u, w["dynq_w1"])) * torch.einsum("rhk,hkz->rhz", u, w["dynq_w3"])
    delta = torch.einsum("rhz,hzo->rho", act, w["dynq_w2"])
    flat = flat + torch.tanh(delta) * rms(flat)
    tail = flat.view(rows, heads, kv, nope).transpose(1, 2)
    return torch.cat([first, second, tail], -1)


def combine(own, far, q, w, rope):
    rows, heads, dim = own.shape
    kv = far.shape[1]
    owner = torch.arange(heads, device=q.device) // (heads // kv)
    joined = far.transpose(1, 2).reshape(rows, heads, kv * dim)
    mix = w["mv_hi"].view(kv * dim, kv, dim)[:, owner]
    lin = torch.einsum("rhk,kho->rho", joined, mix)
    act = F.silu(torch.einsum("rhk,hkz->rhz", unit(joined), w["dyno_w1"])) * torch.einsum("rhk,hkz->rhz", unit(q[..., rope:]), w["dyno_wq"])
    delta = torch.einsum("rhz,hzo->rho", act, w["dyno_w2"])
    return own + lin + torch.tanh(delta) * rms(lin)


def attend(q, own_k, own_v, far_k, far_v, positions, selected, w, rope, window, sink):
    rows, heads, dim = q.shape
    kv, total, _ = own_k.shape
    owner = torch.arange(heads, device=q.device) // (heads // kv)
    at = torch.arange(total, device=q.device)
    near = (at[None] > positions[:, None] - window) | (at[None] < sink)
    pad = total - far_k.shape[1]
    far_k, far_v = F.pad(far_k, (0, 0, 0, pad)), F.pad(far_v, (0, 0, 0, pad))
    qs = shared_queries(q, w, rope)
    s_own = torch.einsum("rhd,htd->rht", q, own_k[owner])
    s_far = torch.einsum("rihd,itd->rht", qs, far_k)
    scores = torch.where(near[:, None], s_own, s_far) * dim**-0.5
    p = scores.masked_fill(~selected[:, None], float("-inf")).float().softmax(-1).to(q.dtype)
    own = torch.einsum("rht,htd->rhd", p * near[:, None], own_v[owner])
    far = torch.einsum("rht,itd->rihd", p * ~near[:, None], far_v)
    return combine(own, far, q, w, rope)


def share_kv(model, adapters, shared, window=None):
    from transformers.models.qwen4_exp import modeling_qwen4_exp as m

    readers = sorted(int(k) for k in shared["lastkv_consumer_to_donor"])
    stock = getattr(m.Qwen4ExpTextAttention.forward, "stock", m.Qwen4ExpTextAttention.forward)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if self.layer_idx not in readers:
            return stock(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        rank = readers.index(self.layer_idx)
        donor = shared["lastkv_consumer_to_donor"][str(self.layer_idx)]
        n = hidden_states.shape[1]
        selected = self.indexer(hidden_states, position_embeddings, attention_mask, cache)[0, 0]
        visible = attention_mask[0, 0] if attention_mask.dtype == torch.bool else attention_mask[0, 0] == 0
        cos, sin = (x[:, -n:] for x in position_embeddings)
        q, gate = self.q_proj(hidden_states).view(1, n, -1, self.head_dim * 2).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(1, n, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(1, n, -1, self.head_dim).transpose(1, 2)
        q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
        k, v = cache.update(k, v, self.layer_idx)
        near_k, near_v = (x[0] if window is None else x[0].to(window).to(x.dtype) for x in (k, v))
        far = cache.layers[donor]
        far_k = far.keys[0] if far.keys is not None and far.keys.numel() else k[0, :, :0]
        far_v = far.values[0] if far.keys is not None and far.keys.numel() else v[0, :, :0]
        total = k.shape[2]
        positions = torch.arange(total - n, total, device=q.device)
        w = {name: t[rank] for name, t in adapters.items()}
        out = attend(q[0].transpose(0, 1), near_k, near_v, far_k, far_v, positions, selected & visible, w, cos.shape[-1], shared["lastkv_chunk_size"], shared["lastkv_sink_tokens"])
        out = out * torch.sigmoid(gate[0])
        return self.o_proj(out.reshape(1, n, -1)), None

    forward.stock = stock
    m.Qwen4ExpTextAttention.forward = forward


def adapter_shapes(text):
    n, heads, kv, dim = len(SHARED["lastkv_consumer_to_donor"]), text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    rope = int(dim * text["rope_parameters"]["partial_rotary_factor"])
    nope = dim - rope
    return {
        "mk_rope_a_hi": (n, kv, kv, rope // 2),
        "mk_rope_b_hi": (n, kv, kv, rope // 2),
        "mk_nope_hi": (n, kv * nope, kv * nope),
        "mv_hi": (n, kv * dim, kv * dim),
        "dynq_w1": (n, heads, nope, RANK),
        "dynq_w3": (n, heads, nope, RANK),
        "dynq_w2": (n, heads, RANK, kv * nope),
        "dyno_w1": (n, heads, kv * dim, RANK),
        "dyno_wq": (n, heads, nope, RANK),
        "dyno_w2": (n, heads, RANK, dim),
    }


def write_adapters():
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(SEED + 1)
    tensors = {}
    for name, shape in adapter_shapes(base.TEXT).items():
        scale = 0.5 if name.startswith("mk_rope") else shape[-1] ** -0.5
        tensors[f"blend_params.{name}"] = (scale * torch.randn(shape, generator=g)).contiguous()
    save_file(tensors, FIXTURE / ADAPTERS, metadata={"format": "pt"})


def load_adapters(path, device="cpu", dtype=torch.float32):
    from safetensors.torch import load_file

    return {k.removeprefix("blend_params."): v.to(device, dtype) for k, v in load_file(path).items()}


def run(model, head, ids, chunk, cache=None):
    rows = []
    for start in range(0, len(ids), chunk):
        out = model(input_ids=ids[None, start : start + chunk], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        rows.append(head(out.last_hidden_state)[0])
    return torch.cat(rows), cache


def main():
    torch.set_num_threads(4)
    _, model, head = base.build_models()
    if len(sys.argv) < 2 or sys.argv[1] == "fixture":
        base.generate(model, head)
        config = base.fixture_config()
        config["text_config"] = {**base.TEXT, **SHARED, "layer_types": [t.replace("full", "indexed") for t in base.TEXT["layer_types"]]}
        (FIXTURE / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        write_adapters()
    base.load(model, head)
    adapters = load_adapters(FIXTURE / ADAPTERS)
    share_kv(model, adapters, SHARED)
    ids = base.prompt_tokens(base.TEXT["vocab_size"])
    window = SHARED["lastkv_chunk_size"]
    with torch.inference_mode():
        prefill, _ = run(model, head, ids, window)
        single, _ = run(model, head, ids, 1)
        gap = float((prefill - single).abs().max())
        share_kv(model, adapters, SHARED, torch.float16)
        prefill, cache = run(model, head, ids, window)
        greedy, steps = [int(prefill[-1].argmax())], []
        for _ in range(DECODE):
            row, cache = run(model, head, torch.tensor(greedy[-1:]), 1, cache)
            steps.append(row[0])
            greedy.append(int(row[0].argmax()))
    assert gap < 1e-3, gap
    out = FIXTURE / "reference"
    out.mkdir(parents=True, exist_ok=True)
    prefill.numpy().astype(np.float32).tofile(out / f"{NAME}.prefill.bin")
    torch.stack(steps).numpy().astype(np.float32).tofile(out / f"{NAME}.decode.bin")
    (out / f"{NAME}.json").write_text(json.dumps({"tokens": ids.tolist(), "greedy": greedy, "vocab": base.TEXT["vocab_size"], "chunk_gap": gap}) + "\n")
    size = base.fixture_bytes()
    print(NAME, size, "bytes, chunked against single", gap, "greedy", greedy)
    assert size < base.MAX_BYTES, size


if __name__ == "__main__":
    main()
