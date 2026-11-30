import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests/fixtures/tiny-hy4-flash"
NAME = "tiny-hy4-flash"
TRANSFORMERS_PR = "huggingface/transformers#50903"
TRANSFORMERS_COMMIT = "eb1d5db464b0df81793f914849142e9b82e056c7"
SEED = 0
PROMPT = 30
DECODE = 4
MAX_BYTES = 5 * 1024 * 1024
PAD = 2

TEXT = dict(
    architectures=["HYV4FlashForCausalLM"],
    model_type="hy_v4_flash",
    vocab_size=512,
    hidden_size=128,
    intermediate_size=128,
    moe_intermediate_size=32,
    routed_expert_hidden_size=64,
    num_hidden_layers=5,
    num_attention_heads=2,
    num_key_value_heads=2,
    swa_num_attention_heads=4,
    q_lora_rank=64,
    kv_lora_rank=64,
    qk_nope_head_dim=48,
    qk_rope_head_dim=16,
    qk_head_dim=64,
    v_head_dim=32,
    swa_qk_head_dim=64,
    swa_qk_nope_head_dim=48,
    swa_qk_rope_head_dim=16,
    swa_v_head_dim=32,
    head_dim=16,
    hidden_act="silu",
    n_routed_experts=8,
    num_experts_per_tok=2,
    n_shared_experts=1,
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
    routed_scaling_factor=2.5,
    moe_router_use_sigmoid=True,
    moe_router_enable_expert_bias=True,
    first_k_dense_replace=1,
    mlp_layer_types=["dense", "sparse", "sparse", "sparse", "sparse"],
    layer_types=["sliding_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention", "deepseek_sparse_attention"],
    swa_pattern=[1, 0, 1, 1, 0],
    sliding_window=8,
    window_size=[7, 0],
    use_mla=True,
    gated_mla=True,
    gating_type="elementwise",
    learnable_sink=True,
    learnable_sink_init=0.0,
    use_dsa=True,
    use_compressed_indexer=True,
    index_topk=12,
    index_head_dim=32,
    index_n_heads=4,
    compressed_indexer_compress_ratio=4,
    compressed_indexer_head_dim=32,
    compressed_indexer_num_attention_heads=4,
    compressed_indexer_candidate_topk=12,
    compressed_indexer_group_topk=3,
    compressed_indexer_key_pooling="gated",
    compressed_indexer_skip_fine_select=True,
    indexer_types=["full"] * 5,
    enable_ihc=True,
    hc_mult=4,
    hc_eps=1e-6,
    hc_magnitude=2.0,
    sandwich_norm=True,
    qk_norm=True,
    engram_layer_ids=[2, 4],
    engram_layer_head_vocab_sizes=None,
    engram_max_ngram_size=3,
    engram_n_head_per_ngram=8,
    engram_n_embed_per_ngram=64,
    engram_vocab_size=[100, 100],
    engram_pad_id=PAD,
    engram_seed=0,
    engram_fp8_embedding=False,
    engram_lookup_table_size=500,
    swiglu_limit=1.5,
    rms_norm_eps=1e-5,
    max_position_embeddings=4096,
    attention_bias=False,
    tie_word_embeddings=False,
    num_nextn_predict_layers=0,
    pad_token_id=PAD,
    bos_token_id=None,
    eos_token_id=None,
    rope_parameters={
        "sliding_attention": {"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_theta": 10000, "rope_type": "default"},
        "deepseek_sparse_attention": {"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_theta": 1000000, "rope_type": "default"},
    },
)

RENAMES = [
    (".self_attn.learnable_sink_param", ".self_attn.sinks"),
    (".self_attn.linear_gate.weight", ".self_attn.gate_proj.weight"),
    (".self_attn.post_proj_norm.weight", ".post_self_attn_layernorm.weight"),
    (".mlp.post_fc2_norm.weight", ".post_mlp_layernorm.weight"),
    (".mlp.routed_expert_down_proj.weight", ".mlp.pre_expert_proj.weight"),
    (".mlp.routed_expert_up_proj.weight", ".mlp.post_expert_proj.weight"),
    (".hc_attn_layer.hc_pre.hc_fn", ".attn_hc.fn"),
    (".hc_attn_layer.hc_pre.hc_base", ".attn_hc.base"),
    (".hc_attn_layer.hc_pre.hc_scale", ".attn_hc.scale"),
    (".hc_mlp_layer.hc_pre.hc_fn", ".ffn_hc.fn"),
    (".hc_mlp_layer.hc_pre.hc_base", ".ffn_hc.base"),
    (".hc_mlp_layer.hc_pre.hc_scale", ".ffn_hc.scale"),
    ("hc_head.hc_head_fn", "hc_head.hc_fn"),
    ("hc_head.hc_head_base", "hc_head.hc_base"),
    ("hc_head.hc_head_scale", "hc_head.hc_scale"),
]

F32 = ("sinks", "attn_hc.fn", "attn_hc.base", "attn_hc.scale", "ffn_hc.fn", "ffn_hc.base", "ffn_hc.scale", "hc_head.hc_fn", "hc_head.hc_base", "hc_head.hc_scale", "e_score_correction_bias", "key_value_projection.weight", "key_gate_projection.weight", "intra_group_ape")


def prime_chain(start, count):
    out, p = [], start
    while len(out) < count:
        p += 1
        if p > 1 and all(p % d for d in range(2, int(p**0.5) + 1)):
            out.append(p)
    return out


def head_vocab_sizes():
    heads = TEXT["engram_n_head_per_ngram"]
    orders = TEXT["engram_max_ngram_size"] - 1
    chain = iter(prime_chain(TEXT["engram_vocab_size"][0], len(TEXT["engram_layer_ids"]) * heads * orders))
    return {str(i): [[next(chain) for _ in range(heads)] for _ in range(orders)] for i in TEXT["engram_layer_ids"]}


TEXT["engram_layer_head_vocab_sizes"] = head_vocab_sizes()


def model_config():
    from transformers.models.hy_v4_flash.configuration_hy_v4_flash import HYV4FlashTextConfig

    keep = {k: v for k, v in TEXT.items() if k not in ("architectures", "model_type")}
    cfg = HYV4FlashTextConfig(**keep)
    cfg._attn_implementation = "eager"
    return cfg


def fixture_config():
    import transformers

    text = dict(TEXT)
    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": text,
        "tie_word_embeddings": False,
        "transformers_version": transformers.__version__,
    }


def renamed(name, pairs):
    for a, b in pairs:
        if name.endswith(a):
            return name[: len(name) - len(a)] + b
    return name


def to_internal(name):
    return renamed(name, RENAMES)


def to_real(name):
    return renamed(name, [(b, a) for a, b in RENAMES])


def build_models():
    from torch import nn
    from transformers.models.hy_v4_flash.modeling_hy_v4_flash import HYV4FlashTextModel

    cfg = model_config()
    torch.manual_seed(SEED)
    model = HYV4FlashTextModel(cfg).float().eval()
    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).float().eval()
    return cfg, model, head


def is_buffer(name):
    return name.endswith(("head_vocab_sizes", "hash_multipliers", "offsets")) or "inv_freq" in name


def random_tensor(name, shape, g):
    randn = lambda: torch.randn(shape, generator=g)
    if name.endswith("lookup_table"):
        return torch.randint(0, 300, shape, generator=g, dtype=torch.int32)
    if name.endswith("e_score_correction_bias"):
        return 0.2 * randn()
    if name.endswith(("sinks", "learnable_sink_param")):
        return 0.5 * randn()
    if name.endswith(("hc_base", "attn_hc.base", "ffn_hc.base")):
        return 0.5 * randn()
    if name.endswith(("hc_scale", "attn_hc.scale", "ffn_hc.scale")):
        return 0.5 + 0.1 * randn()
    if name.endswith("intra_group_ape"):
        return 0.5 * randn()
    if "unified_per_hc_scales" in name:
        return 0.5 * randn()
    if name.endswith(".bias"):
        return 0.1 * randn()
    if len(shape) == 1:
        return 1.0 + 0.1 * randn()
    if "embed_tokens" in name or name == "lm_head.weight" or "multi_head_embedding" in name:
        return randn()
    return randn() / shape[-1] ** 0.5


def stored_dtype(internal):
    if internal.endswith("lookup_table"):
        return torch.int32
    if internal.endswith(F32):
        return torch.float32
    return torch.bfloat16


def generate(model, head):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(SEED)
    tensors = {}
    for name, p in sorted(model.state_dict().items()):
        if is_buffer(name):
            continue
        real = "model." + to_real(name)
        tensors[real] = random_tensor(real, tuple(p.shape), g).to(stored_dtype(name)).contiguous()
    tensors["lm_head.weight"] = random_tensor("lm_head.weight", tuple(head.weight.shape), g).to(torch.bfloat16).contiguous()
    FIXTURE.mkdir(parents=True, exist_ok=True)
    save_file(tensors, FIXTURE / "model.safetensors", metadata={"format": "pt"})
    (FIXTURE / "config.json").write_text(json.dumps(fixture_config(), indent=2) + "\n")


def load(model, head):
    from safetensors.torch import load_file

    raw = load_file(FIXTURE / "model.safetensors")
    main = {}
    for k, v in raw.items():
        if k == "lm_head.weight":
            continue
        name = to_internal(k[len("model."):])
        main[name] = v if v.dtype == torch.int32 else v.float()
    missing = model.load_state_dict(main, strict=False)
    assert all(is_buffer(k) for k in missing.missing_keys), missing.missing_keys
    assert not missing.unexpected_keys, missing.unexpected_keys
    head.load_state_dict({"weight": raw["lm_head.weight"].float()}, strict=True)
    multipliers = {}
    for layer in model.layers:
        e = layer.engram_layer
        if e is None:
            continue
        vocab = int(e.lookup_table.max()) + 1
        e.hash_multipliers.copy_(e.draw_hash_multipliers(vocab))
        multipliers[e.layer_id] = {"compressed_vocab": vocab, "multipliers": e.hash_multipliers.tolist()}
    return multipliers


def prompt_tokens(vocab, seed=SEED + 3):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, vocab, (PROMPT,), generator=g)
    ids[11] = 505
    ids[17] = PAD
    return ids


def forward(model, head, ids, cache=None, history=None, layers=None, engram=True):
    full = ids if history is None else torch.cat([history, ids])
    ngram = model.build_ngram_tokens(full[None], None)[:, -ids.shape[0]:] if engram else None
    mask = (full != PAD)[None, -ids.shape[0]:] if engram else None
    trace = {}
    hooks = [model.layers[i].register_forward_hook(lambda _m, _a, o, i=i: trace.__setitem__(i, o[0].detach().clone())) for i in (layers or [])]
    out = model(input_ids=ids[None], cache=cache, use_cache=cache is not None, ngram_tokens=ngram, engram_mask=mask)
    for h in hooks:
        h.remove()
    return head(out.last_hidden_state)[0], out, trace


def ties_at_cut(model, head, ids):
    orig = torch.Tensor.topk
    ties = []

    def spy(self, k, dim=-1, *a, **kw):
        r = orig(self, k, dim, *a, **kw)
        if self.dim() == 3 and k < self.shape[-1]:
            kth = torch.sort(self, dim=-1, descending=True).values
            live = torch.isfinite(kth[..., k - 1]) & (kth[..., k - 1] == kth[..., k])
            ties.extend(live.nonzero().tolist())
        return r

    torch.Tensor.topk = spy
    try:
        for engram in (True, False):
            run(model, head, ids, engram)
    finally:
        torch.Tensor.topk = orig
    return ties


def untied_prompt(model, head, vocab):
    for seed in range(SEED + 3, SEED + 64):
        ids = prompt_tokens(vocab, seed)
        if not ties_at_cut(model, head, ids):
            return seed, ids
    raise AssertionError("no prompt seed without an indexer tie")


def run(model, head, ids, engram):
    from transformers.cache_utils import DynamicCache

    cfg = model.config
    layers = list(range(cfg.num_hidden_layers))
    with torch.inference_mode():
        cache = DynamicCache(config=cfg)
        prefill, res, trace = forward(model, head, ids, cache=cache, layers=layers, engram=engram)
        greedy = [int(prefill[-1].argmax())]
        steps = []
        history = ids
        for _ in range(DECODE):
            tok = torch.tensor([greedy[-1]])
            logits, res, _ = forward(model, head, tok, cache=cache, history=history, engram=engram)
            history = torch.cat([history, tok])
            steps.append(logits[-1])
            greedy.append(int(logits[-1].argmax()))
        decode = torch.stack(steps)
        whole, _, _ = forward(model, head, torch.cat([ids, torch.tensor(greedy[:-1])]), engram=engram)
    hidden = torch.stack([trace[i] for i in layers])
    recompute = float((whole[PROMPT:] - decode).abs().max())
    prefill_gap = float((whole[:PROMPT] - prefill).abs().max())
    for k, t in {"prefill": prefill, "decode": decode, "hidden": hidden}.items():
        assert torch.isfinite(t).all(), k
    assert recompute < 1e-3 and prefill_gap < 1e-3, (recompute, prefill_gap)
    return prefill, decode, hidden, greedy, recompute


def set_fp8(model, on):
    for layer in model.layers:
        if layer.engram_layer is not None:
            layer.engram_layer.fp8_embedding = on


def references(model, head, multipliers):
    import transformers

    out = FIXTURE / "reference"
    out.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    prompt_seed, ids = untied_prompt(model, head, cfg.vocab_size)
    set_fp8(model, True)
    assert not ties_at_cut(model, head, ids), "the fp8 round trip ties an indexer cut on the untied prompt"
    set_fp8(model, False)
    engram = {}
    with torch.inference_mode():
        ngram = model.build_ngram_tokens(ids[None], None)
        for layer in model.layers:
            e = layer.engram_layer
            if e is not None:
                hashed = e.hash_ngrams(ngram)[0] + e.multi_head_embedding.offsets
                engram[str(e.layer_id)] = hashed.tolist()
    (out / f"{NAME}.engram_ids.json").write_text(json.dumps(engram) + "\n")
    meta = {"tokens": ids.tolist(), "prompt_seed": prompt_seed, "vocab": cfg.vocab_size, "decode_steps": DECODE, "hidden_layers": list(range(cfg.num_hidden_layers))}
    for suffix, engram, fp8 in (("", True, False), (".noengram", False, False), (".fp8", True, True)):
        set_fp8(model, fp8)
        prefill, decode, hidden, greedy, recompute = run(model, head, ids, engram)
        set_fp8(model, False)
        prefill.float().numpy().astype(np.float32).tofile(out / f"{NAME}{suffix}.ref.bin")
        decode.float().numpy().astype(np.float32).tofile(out / f"{NAME}{suffix}.decode.logits.bin")
        hidden.float().numpy().astype(np.float32).tofile(out / f"{NAME}{suffix}.hidden.streams.bin")
        meta[f"greedy{suffix}"] = greedy
        meta[f"decode_vs_recompute{suffix}"] = recompute
        meta["hidden_shape"] = list(hidden.shape)
        print(NAME + suffix, "greedy", greedy, "decode vs recompute", recompute)
    meta["engram"] = multipliers
    meta["transformers"] = {"pr": TRANSFORMERS_PR, "commit": TRANSFORMERS_COMMIT, "version": transformers.__version__}
    meta["torch"] = torch.__version__
    (out / f"{NAME}.ref.json").write_text(json.dumps(meta) + "\n")



def fixture_bytes():
    return sum(p.stat().st_size for p in FIXTURE.rglob("*") if p.is_file())


def main():
    torch.set_num_threads(4)
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    _, model, head = build_models()
    if command in ("all", "fixture"):
        generate(model, head)
    multipliers = load(model, head)
    if command in ("all", "reference"):
        references(model, head, multipliers)
    size = fixture_bytes()
    print(NAME, size, "bytes")
    assert size < MAX_BYTES, size


if __name__ == "__main__":
    main()
