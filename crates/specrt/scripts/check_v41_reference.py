import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import tiny_deepseek_v41 as ref

from vllm.models.deepseek_v41.common.engram import EngramLayout, compute_hash_multipliers, _fused_engram_post_wkv_kernel, _hash_ids_kernel
from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import fused_save_compress_norm
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks, apply_candidate_mask


def check(name, got, want, tol):
    err = (got.float().cpu() - want.float().cpu()).abs().max().item()
    print(f"{name}: max abs {err:.3g}")
    assert err <= tol, f"{name} differs by {err}"


def compressor(dev):
    g = torch.Generator().manual_seed(1)
    hd, eps = 512, 1e-6
    for ratio in (1, 2):
        t = 10
        raw = torch.randn(t, ratio * hd, generator=g)
        if ratio == 2:
            raw[:, hd:] *= 3
        w = 1 + 0.1 * torch.randn(hd, generator=g)
        pos = torch.arange(t)
        latent = torch.zeros(t, hd, dtype=torch.bfloat16, device=dev)
        if ratio == 1:
            fused_save_compress_norm(raw.to(dev), pos.to(dev), None, torch.arange(t, device=dev), None, None, w.to(dev, torch.bfloat16), eps, 1, latent)
            want = torch.stack([ref.rms(raw[e], w.bfloat16().float(), eps) for e in range(t)])
            rows = range(t)
        else:
            state = torch.zeros(1, 2, 2 * hd, device=dev)
            fused_save_compress_norm(raw.to(dev), pos.to(dev), state, pos.to(dev) % 2, torch.tensor([0, t], device=dev, dtype=torch.int32), torch.zeros(t, dtype=torch.int32, device=dev), w.to(dev, torch.bfloat16), eps, 2, latent)
            want = torch.stack([ref.rms((raw[2 * e : 2 * e + 2, :hd] * raw[2 * e : 2 * e + 2, hd:].softmax(0)).sum(0), w.bfloat16().float(), eps) for e in range(t // 2)])
            rows = [2 * e + 1 for e in range(t // 2)]
        check(f"compressor ratio {ratio}", latent[list(rows)], want, 2e-2)


def candidates(dev):
    g = torch.Generator().manual_seed(2)
    rows, width, bs, kb = 6, 40, 4, 3
    logits = torch.randn(rows, width, generator=g)
    ends = torch.tensor([3, 9, 17, 26, 33, 40], dtype=torch.int32)
    out = torch.full((rows, kb), -1, dtype=torch.int32, device=dev)
    select_candidate_blocks(logits.to(dev), None, ends.to(dev), kb, bs, out)
    for i in range(rows):
        n = int(ends[i])
        blocks = (n + bs - 1) // bs
        if blocks <= kb:
            want = set(range(blocks))
        else:
            sc = [logits[i, b * bs : min(n, b * bs + bs)].max().item() for b in range(blocks)]
            sc[blocks - 1] = float("inf")
            want = set(sorted(range(blocks), key=lambda b: (-sc[b], b))[:kb])
        got = set(x for x in out[i].tolist() if x >= 0)
        assert got == want, f"candidate row {i}: {got} != {want}"
    masked = logits.clone().to(dev)
    apply_candidate_mask(masked, None, ends.to(dev), out, bs)
    for i in range(rows):
        keep = set(out[i].tolist())
        for c in range(int(ends[i])):
            assert (c // bs in keep) == (masked[i, c].item() != float("-inf")), f"mask row {i} col {c}"
    print("candidate blocks: equal")


def engram(dev):
    folder = ref.FIXTURES / ref.NAME
    c = json.loads((folder / "config.json").read_text())["text_config"]
    from tokenizers import Tokenizer

    tmap, size = ref.token_map(Tokenizer.from_file(str(folder / "tokenizer.json")))
    from types import SimpleNamespace

    layout = EngramLayout(SimpleNamespace(**c))
    assert [list(map(list, p)) for p in layout.primes] == ref.engram_layout(c), "prime layout"
    mult = compute_hash_multipliers(tuple(c["engram_layer_ids"]), c["engram_max_ngram_size"], size)
    for i, m in enumerate(ref.multipliers(c["engram_layer_ids"], c["engram_max_ngram_size"], size)):
        assert mult[i].tolist() == m.tolist(), "multipliers"
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(3, ref.VOCAB, (40,), generator=g)
    n_max, heads = c["engram_max_ngram_size"], c["engram_n_heads"]
    out = torch.empty(40, len(c["engram_layer_ids"]), (n_max - 1) * heads, dtype=torch.int32, device=dev)
    look = torch.full((1, n_max - 1), -1, dtype=torch.int64, device=dev)
    _hash_ids_kernel[(2, len(c["engram_layer_ids"]))](
        ids.to(dev), torch.tensor(tmap, dtype=torch.int32, device=dev), torch.zeros(40, dtype=torch.bool, device=dev), torch.arange(40, device=dev), torch.tensor([0, 40], dtype=torch.int32, device=dev),
        mult.to(dev), torch.tensor(layout.primes, device=dev), layout.offsets.to(dev), look, torch.zeros_like(look, dtype=torch.bool), out, 40, tmap[c["engram_pad_token_id"]],
        1, 1, 1, 1, 1, MAX_NGRAM=n_max, num_heads=heads, BLOCK_T=32, BLOCK_H=max(2, heads), dead_id=-1, lookback_depth=n_max - 1, lookback_row_stride=n_max - 1, lookback_col_stride=1, lookback_mask_row_stride=n_max - 1, lookback_mask_col_stride=1,
    )
    for slot in range(len(c["engram_layer_ids"])):
        want = ref.engram_hashes(ids.tolist(), tmap, c, slot)
        assert torch.equal(out[:, slot].cpu().long(), want.long()), f"hashes of engram slot {slot}"
    print("engram hashes: equal")
    t, n, h = 7, c["hc_mult"], c["hidden_size"]
    hid = torch.randn(t, n, h, generator=g)
    kv = torch.randn(t, (n + 1) * h, generator=g)
    q = 1 + 0.1 * torch.randn(n, h, generator=g)
    k = 1 + 0.1 * torch.randn(n, h, generator=g)
    res = torch.empty(t, n, h, device=dev)
    hd_, kv_, q_, k_ = hid.to(dev), kv.to(dev), q.to(dev, torch.bfloat16), k.to(dev, torch.bfloat16)
    _fused_engram_post_wkv_kernel[(t * n,)](hd_, kv_, q_, k_, hd_, res, t, *hd_.stride(), *kv_.stride(), *q_.stride(), *k_.stride(), 0, *res.stride(), c["rms_norm_eps"], 1e-6, DIM=h, HC_MULT=n, BLOCK_SIZE=h, HAS_MASK=False, num_warps=4)
    want = hid.clone()
    qf, kf = q.bfloat16().float(), k.bfloat16().float()
    for s in range(n):
        key, x = kv[:, s * h : (s + 1) * h], hid[:, s]
        dot = (x * qf[s] * kf[s] * key).sum(-1) * torch.rsqrt(x.pow(2).mean(-1) + c["rms_norm_eps"]) * torch.rsqrt(key.pow(2).mean(-1) + c["rms_norm_eps"]) / h ** 0.5
        gg = torch.sqrt(dot.abs().clamp(min=1e-6)) * torch.sign(dot)
        want[:, s] = x + torch.sigmoid(gg)[:, None] * kv[:, n * h :]
    check("engram post wkv", res, want, 1e-4)


if __name__ == "__main__":
    dev = "cuda"
    compressor(dev)
    candidates(dev)
    engram(dev)
