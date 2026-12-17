import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SEED = 0
PROMPT = 96
GREEDY = 32
FIXTURES = Path(os.environ.get("V41_FIXTURES") or Path(__file__).parent.parent / "tests/fixtures")
NAME = "tiny-deepseek-v41"
VOCAB = 512
PAD = 2
IMAGE_TOKEN = 511
DSPARK_LAYERS = 2
DSPARK_BLOCK = 5
DSPARK_NOISE = 3
DSPARK_TARGETS = [3, 4, 5]
DSPARK_RANK = 32
DSPARK_STEPS = 4


def config():
    ratios = [0, 2, 2, 2, 1, 1] + [0] * DSPARK_LAYERS
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": PAD,
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": VOCAB,
            "hidden_size": 256,
            "moe_intermediate_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "qk_rope_head_dim": 16,
            "q_lora_rank": 64,
            "o_lora_rank": 32,
            "o_groups": 2,
            "hidden_act": "silu",
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-6,
            "attention_bias": False,
            "tie_word_embeddings": False,
            "max_position_embeddings": 512,
            "rope_theta": 10000,
            "rope_scaling": {"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 128},
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": 16,
            "compress_ratios": ratios,
            "compress_rope_theta": 160000,
            "kv_source_layer_ids": [1, 4],
            "index_source_layer_ids": [1, 3, 4],
            "index_n_heads": 8,
            "index_head_dim": 32,
            "index_topk": 6,
            "candidate_source_layer_id": 1,
            "candidate_topk_blocks": 3,
            "candidate_block_size": 4,
            "hc_mult": 2,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "engram_layer_ids": [2, 4],
            "engram_num_embeddings": [0, 0],
            "engram_max_ngram_size": 4,
            "engram_vocab_size": 97,
            "engram_n_heads": 2,
            "engram_head_dim": 16,
            "engram_pad_token_id": PAD,
            "engram_compressed_vocab_size": 0,
            "num_nextn_predict_layers": DSPARK_LAYERS,
            "dspark_block_size": DSPARK_BLOCK,
            "dspark_noise_token_id": DSPARK_NOISE,
            "dspark_target_layer_ids": DSPARK_TARGETS,
            "dspark_markov_rank": DSPARK_RANK,
            "dspark_n_routed_experts": 4,
            "dspark_num_experts_per_tok": 2,
        },
        "image_token_id": IMAGE_TOKEN,
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "intermediate_size": 96,
            "patch_size": 14,
            "rope_theta": 10000,
            "downsample_ratio": 3,
            "max_image_tokens": 64,
            "min_pixels": 7056,
            "max_wh_ratio": None,
        },
    }


NORMALIZER = {
    "type": "Sequence",
    "normalizers": [
        {"type": "NFKC"},
        {"type": "NFD"},
        {"type": "StripAccents"},
        {"type": "Lowercase"},
        {"type": "Replace", "pattern": {"Regex": "[ \\t\\r\\n]+"}, "content": " "},
        {"type": "Replace", "pattern": {"Regex": "^ $"}, "content": "\ue000"},
        {"type": "Strip", "strip_left": True, "strip_right": True},
        {"type": "Replace", "pattern": {"String": "\ue000"}, "content": " "},
    ],
}


def tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    words = ["<s>", "</s>", "<pad>"]
    stems = ["the", "a", "cat", "dog", "run", "sat", "on", "mat", "big", "red", "blue", "sun", "sky", "sea", "tree", "bird"]
    g = np.random.default_rng(SEED)
    while len(words) < VOCAB:
        stem = stems[len(words) % len(stems)]
        form = g.integers(0, 6)
        w = [stem, stem.upper(), stem.capitalize(), " " + stem, stem + "\u0301", stem + str(len(words))][form]
        if w not in words:
            words.append(w)
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    tok.pre_tokenizer = WhitespaceSplit()
    return tok


def token_map(tok):
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    n = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    keys, out = {}, []
    for i in range(tok.get_vocab_size()):
        text = tok.decode([i], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(i)
        else:
            s = n.normalize_str(text)
            key = s if s else text
        out.append(keys.setdefault(key, len(keys)))
    return out, len(keys)


def is_prime(n):
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def engram_layout(c):
    primes, seen = [], set()
    for _ in c["engram_layer_ids"]:
        per = []
        for _ in range(c["engram_max_ngram_size"] - 1):
            sizes, cur = [], c["engram_vocab_size"] - 1
            for _ in range(c["engram_n_heads"]):
                cur += 1
                while not is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        primes.append(per)
    return primes


def multipliers(layer_ids, max_ngram, vocab):
    bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
    return [np.random.default_rng(10007 * l).integers(0, bound, size=(max_ngram,), dtype=np.int64) * 2 + 1 for l in layer_ids]


def mul64(a, b):
    return int(np.int64(a) * np.int64(b))


def srem(a, b):
    q = abs(a) // abs(b)
    r = abs(a) - q * abs(b)
    return -r if a < 0 else r


def engram_hashes(ids, tmap, c, slot, dead=None):
    n_max = c["engram_max_ngram_size"]
    pad = tmap[c["engram_pad_token_id"]]
    primes = engram_layout(c)[slot]
    mult = multipliers(c["engram_layer_ids"], n_max, c["engram_compressed_vocab_size"])[slot]
    flat = [p for per in primes for p in per]
    offsets = np.cumsum([0] + flat[:-1])
    out = []
    for p in range(len(ids)):
        row, rolling, blocked = [], 0, False
        for k in range(n_max):
            if p - k < 0 or (dead is not None and dead[p - k]):
                blocked = True
            v = pad if blocked else tmap[ids[p - k]]
            rolling = int(np.int64(rolling) ^ np.int64(mul64(v, int(mult[k]))))
            if k > 0:
                for h in range(c["engram_n_heads"]):
                    col = (k - 1) * c["engram_n_heads"] + h
                    prime = primes[k - 1][h]
                    row.append(srem(rolling, prime) + int(offsets[col]))
        out.append(row)
    return torch.tensor(out)


def rms(x, w, eps):
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def yarn_inv_freq(rot, base, factor, orig, beta_fast, beta_slow):
    pos = base ** (torch.arange(0, rot, 2, dtype=torch.float) / rot)
    extra, inter = 1.0 / pos, 1.0 / (factor * pos)
    if factor <= 1:
        return extra
    dim = lambda r: (rot * math.log(orig / (r * 2 * math.pi))) / (2 * math.log(base))
    low, high = max(math.floor(dim(beta_fast)), 0), min(math.ceil(dim(beta_slow)), rot - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(rot // 2, dtype=torch.float) - low) / (high - low)).clamp(0, 1)
    mask = 1 - ramp
    return inter * (1 - mask) + extra * mask


def rope(x, pos, inv, inverse=False):
    rot = 2 * inv.shape[0]
    ang = pos.float()[:, None] * inv[None]
    c, s = ang.cos(), ang.sin()
    if inverse:
        s = -s
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [inv.shape[0]]
    c, s = c.view(shape), s.view(shape)
    head, tail = x[..., :-rot], x[..., -rot:].float()
    a, b = tail[..., 0::2], tail[..., 1::2]
    out = torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)
    return torch.cat([head.float(), out], -1)


class Model:
    def __init__(self, c, w, tmap):
        self.c, self.w, self.tmap = c, w, tmap
        rot = c["qk_rope_head_dim"]
        sc = c["rope_scaling"]
        self.inv_main = yarn_inv_freq(rot, c["rope_theta"], 1.0, c["max_position_embeddings"], 32, 1)
        self.inv_comp = yarn_inv_freq(rot, c["compress_rope_theta"], sc["factor"], sc["original_max_position_embeddings"], sc["beta_fast"], sc["beta_slow"])

    def p(self, name):
        return self.w[name].float()

    def hc(self, x, l, site, pre_in):
        c = self.c
        n, h = c["hc_mult"], c["hidden_size"]
        fn, base, scale = self.p(f"layers.{l}.hc_{site}_fn"), self.p(f"layers.{l}.hc_{site}_base"), self.p(f"layers.{l}.hc_{site}_scale")
        flat = x.flatten(1)
        mix = (flat @ fn.T) * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + c["rms_norm_eps"])
        pre = torch.sigmoid(mix[:, :n] * scale[0] + base[:n]) + c["hc_eps"]
        post = 2 * torch.sigmoid(mix[:, n : 2 * n] * scale[1] + base[n : 2 * n])
        comb = (mix[:, 2 * n :] * scale[2] + base[2 * n :]).view(-1, n, n).softmax(-1) + c["hc_eps"]
        comb = comb / (comb.sum(-2, keepdim=True) + c["hc_eps"])
        for _ in range(c["hc_sinkhorn_iters"] - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + c["hc_eps"])
            comb = comb / (comb.sum(-2, keepdim=True) + c["hc_eps"])
        collapsed = (pre_in[:, :, None] * x).sum(1)
        return collapsed, post, comb, pre

    def engram(self, x, ids, l, owned=None):
        c = self.c
        slot = c["engram_layer_ids"].index(l)
        hashes = engram_hashes(ids, self.tmap, c, slot, None if owned is None else ~owned)
        rows = self.p(f"layers.{l}.engram.embed.weight")[hashes].flatten(1)
        kv = rows @ self.p(f"layers.{l}.engram.wkv.weight").T
        n, h = c["hc_mult"], c["hidden_size"]
        q, k = self.p(f"layers.{l}.engram.q_weight"), self.p(f"layers.{l}.engram.k_weight")
        out = x.clone()
        value = kv[:, n * h :]
        for s in range(n):
            key = kv[:, s * h : (s + 1) * h]
            hid = x[:, s]
            dot = (hid * q[s] * k[s] * key).sum(-1)
            dot = dot * torch.rsqrt(hid.pow(2).mean(-1) + c["rms_norm_eps"]) * torch.rsqrt(key.pow(2).mean(-1) + c["rms_norm_eps"]) / math.sqrt(h)
            g = torch.sqrt(dot.abs().clamp(min=1e-6)) * torch.sign(dot)
            g = torch.where(dot == 0, torch.sqrt(torch.tensor(1e-6)), g)
            out[:, s] = hid + torch.sigmoid(g)[:, None] * value
        if owned is not None:
            out = torch.where(owned[:, None, None], out, x)
        return out

    def attention(self, x, l, pos, state):
        c = self.c
        a = f"layers.{l}.attn"
        r = c["compress_ratios"][l]
        heads, hd, eps = c["num_attention_heads"], c["head_dim"], c["rms_norm_eps"]
        inv = self.inv_comp if r > 0 else self.inv_main
        t = x.shape[0]
        qr = rms(x @ self.p(f"{a}.wq_a.weight").T, self.p(f"{a}.q_norm.weight"), eps)
        kv = rms(x @ self.p(f"{a}.wkv.weight").T, self.p(f"{a}.kv_norm.weight"), eps)
        q = rope((qr @ self.p(f"{a}.wq_b.weight").T).view(t, heads, hd), pos, inv)
        kv = rope(kv, pos, inv)
        if l in c["kv_source_layer_ids"]:
            raw = x @ self.p(f"{a}.compressor.wkv.weight").T
            gate = x @ self.p(f"{a}.compressor.wgate.weight").T if r > 1 else None
            groups = t // r
            latents = []
            for e in range(groups):
                if r == 1:
                    pooled = raw[e]
                else:
                    sl = slice(e * r, e * r + r)
                    pooled = (raw[sl] * gate[sl].softmax(0)).sum(0)
                latents.append(rms(pooled, self.p(f"{a}.compressor.norm.weight"), eps))
            lat = torch.stack(latents) if latents else torch.zeros(0, hd)
            gp = torch.arange(groups) * r
            state["comp"][l] = rope(lat, gp, inv)
            kpre = lat @ self.p(f"{a}.indexer.wk.weight").T
            state["ikey"][l] = rope(rms(kpre, self.p(f"{a}.indexer.k_norm.weight"), eps), gp, inv)
        idx = None
        if r > 0:
            src = max(s for s in c["kv_source_layer_ids"] if s <= l)
            comp, keys = state["comp"][src], state["ikey"][src]
            if l in c["index_source_layer_ids"]:
                ih, id_ = c["index_n_heads"], c["index_head_dim"]
                iq = rope((qr @ self.p(f"{a}.indexer.wq_b.weight").T).view(t, ih, id_), pos, inv)
                wts = x @ self.p(f"{a}.indexer.weights_proj.weight").T
                scores = torch.relu(torch.einsum("thd,ed->the", iq, keys)) * id_ ** -0.5
                scores = (scores * (wts * ih ** -0.5)[:, :, None]).sum(1)
                visible = (pos + 1) // r
                ent = torch.arange(keys.shape[0])
                scores = scores.masked_fill(ent[None] >= visible[:, None], float("-inf"))
                cand_src = c["candidate_source_layer_id"]
                bs, kb = c["candidate_block_size"], c["candidate_topk_blocks"]
                if l == cand_src:
                    cands = []
                    for i in range(t):
                        n = int(visible[i])
                        blocks = (n + bs - 1) // bs
                        if blocks > kb:
                            bsc = torch.stack([scores[i, b * bs : min(n, b * bs + bs)].max() for b in range(blocks)])
                            bsc[blocks - 1] = float("inf")
                            order = sorted(range(blocks), key=lambda b: (-float(bsc[b]), b))[:kb]
                            cands.append(set(order))
                        else:
                            cands.append(set(range(blocks)))
                    state["cand"] = cands
                elif cand_src >= 0 and l > cand_src:
                    for i in range(t):
                        keep = state["cand"][i]
                        for e in range(int(visible[i])):
                            if e // bs not in keep:
                                scores[i, e] = float("-inf")
                k = min(c["index_topk"], keys.shape[0])
                idx = []
                for i in range(t):
                    row = scores[i]
                    order = sorted(range(row.shape[0]), key=lambda e: (-float(row[e]), e))[:k]
                    idx.append([e for e in order if row[e] != float("-inf")])
                state["idx"] = idx
            else:
                idx = state["idx"]
        window = c["sliding_window"]
        out = torch.zeros(t, heads, hd)
        sinks = self.p(f"{a}.attn_sink")
        for i in range(t):
            lo = max(0, i - window + 1)
            keys = [kv[lo : i + 1]]
            if r > 0:
                sel = [e for e in (state["idx"] if idx is None else idx)[i] if e < (int(pos[i]) + 1) // r]
                if sel:
                    keys.append(comp[sel])
            kk = torch.cat(keys)
            s = torch.einsum("hd,kd->hk", q[i], kk) * hd ** -0.5
            s = torch.cat([s, sinks[:, None]], -1)
            p = (s - s.max(-1, keepdim=True).values).softmax(-1)[:, :-1]
            out[i] = p @ kk
        out = rope(out, pos, inv, inverse=True)
        g = c["o_groups"]
        grouped = out.reshape(t, g, -1)
        wa = self.p(f"{a}.wo_a.weight").view(g, -1, grouped.shape[-1])
        z = torch.einsum("tgi,goi->tgo", grouped, wa).flatten(1)
        return z @ self.p(f"{a}.wo_b.weight").T

    def ffn(self, x, l, image=None):
        c = self.c
        f = f"layers.{l}.ffn"
        limit = c["swiglu_limit"]
        logits = x @ self.p(f"{f}.gate.weight").T
        scores = torch.sqrt(F.softplus(logits))
        bias = self.p(f"{f}.gate.bias")
        if image is not None:
            bias = torch.where(image[:, None], self.p(f"{f}.gate.bias_vl"), bias[None])
        choose = torch.topk(scores + bias, c["num_experts_per_tok"], -1).indices
        wts = scores.gather(1, choose)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * c["routed_scaling_factor"]

        def mlp(x, p):
            g = (x @ self.p(f"{p}.w1.weight").T).clamp(max=limit)
            u = (x @ self.p(f"{p}.w3.weight").T).clamp(min=-limit, max=limit)
            return (F.silu(g) * u) @ self.p(f"{p}.w2.weight").T

        out = mlp(x, f"{f}.shared_experts")
        for i in range(x.shape[0]):
            for j in range(choose.shape[1]):
                e = int(choose[i, j])
                out[i] += wts[i, j] * mlp(x[i : i + 1], f"{f}.experts.{e}")[0]
        return out

    def alias_dspark(self):
        c = self.c
        for s in range(c["num_nextn_predict_layers"]):
            for name in list(self.w):
                if name.startswith(f"mtp.{s}.") and name.split(".")[2] in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "attn_norm", "ffn_norm", "attn", "ffn"):
                    self.w[f"layers.{c['num_hidden_layers'] + s}." + name.split(".", 2)[2]] = self.w[name]

    def dspark_attention(self, x, l, main_x, pos):
        c = self.c
        a = f"layers.{l}.attn"
        heads, hd, eps, win = c["num_attention_heads"], c["head_dim"], c["rms_norm_eps"], c["sliding_window"]
        block = x.shape[0]
        inv = self.inv_main
        main_pos = torch.arange(main_x.shape[0])
        main_kv = rope(rms(main_x @ self.p(f"{a}.wkv.weight").T, self.p(f"{a}.kv_norm.weight"), eps), main_pos, inv)
        window = main_kv[max(0, pos - win + 1) : pos + 1]
        bpos = pos + 1 + torch.arange(block)
        qr = rms(x @ self.p(f"{a}.wq_a.weight").T, self.p(f"{a}.q_norm.weight"), eps)
        q = rope((qr @ self.p(f"{a}.wq_b.weight").T).view(block, heads, hd), bpos, inv)
        kv = rope(rms(x @ self.p(f"{a}.wkv.weight").T, self.p(f"{a}.kv_norm.weight"), eps), bpos, inv)
        keys = torch.cat([window, kv])
        sinks = self.p(f"{a}.attn_sink")
        out = torch.zeros(block, heads, hd)
        for i in range(block):
            s = torch.einsum("hd,kd->hk", q[i], keys) * hd ** -0.5
            s = torch.cat([s, sinks[:, None]], -1)
            p = (s - s.max(-1, keepdim=True).values).softmax(-1)[:, :-1]
            out[i] = p @ keys
        out = rope(out, bpos, inv, inverse=True)
        g = c["o_groups"]
        grouped = out.reshape(block, g, -1)
        wa = self.p(f"{a}.wo_a.weight").view(g, -1, grouped.shape[-1])
        z = torch.einsum("tgi,goi->tgo", grouped, wa).flatten(1)
        return z @ self.p(f"{a}.wo_b.weight").T

    def dspark_round(self, taps, token, pos):
        c = self.c
        n, eps = c["hc_mult"], c["rms_norm_eps"]
        block, layers = c["dspark_block_size"], c["num_nextn_predict_layers"]
        base = c["num_hidden_layers"]
        main_hidden = torch.cat([t[: pos + 1] for t in taps], -1)
        main_x = rms(main_hidden @ self.p("mtp.0.main_proj.weight").T, self.p("mtp.0.main_norm.weight"), eps)
        ids = torch.full((block,), c["dspark_noise_token_id"])
        ids[0] = token
        streams = self.p("embed.weight")[ids][:, None].repeat(1, n, 1)
        carry = torch.zeros(block, n)
        carry[:, 0] = 1
        for s in range(layers):
            l = base + s
            collapsed, post, comb, pre = self.hc(streams, l, "attn", carry)
            y = self.dspark_attention(rms(collapsed, self.p(f"layers.{l}.attn_norm.weight"), eps), l, main_x, pos)
            streams = post[:, :, None] * y[:, None] + torch.einsum("tjk,tjd->tkd", comb, streams)
            carry = pre
            collapsed, post, comb, pre = self.hc(streams, l, "ffn", carry)
            y = self.ffn(rms(collapsed, self.p(f"layers.{l}.ffn_norm.weight"), eps), l)
            streams = post[:, :, None] * y[:, None] + torch.einsum("tjk,tjd->tkd", comb, streams)
            carry = pre
        last = f"mtp.{layers - 1}"
        x = (carry[:, :, None] * streams).sum(1)
        logits = rms(x, self.p(f"{last}.norm.weight"), eps) @ self.p("head.weight").T
        out = [int(token)]
        embeds = []
        for i in range(block):
            e = self.p(f"{last}.markov_head.embed.weight")[out[-1]]
            logits[i] = logits[i] + self.p(f"{last}.markov_head.head.weight") @ e
            embeds.append(e)
            out.append(int(logits[i].argmax()))
        confidence = torch.cat([x, torch.stack(embeds)], -1) @ self.p(f"{last}.confidence_head.proj.weight").T
        return out, logits, confidence.squeeze(-1)

    def forward(self, ids, image=None, taps=None):
        c = self.c
        n, eps = c["hc_mult"], c["rms_norm_eps"]
        t = len(ids)
        pos = torch.arange(t)
        x = self.p("embed.weight")[torch.tensor(ids)]
        owned = None
        if image is not None:
            x = x.clone()
            x[image["rows"]] = image["embeds"]
            owned = ~image["mask"]
        streams = x[:, None].repeat(1, n, 1)
        carry = torch.zeros(t, n)
        carry[:, 0] = 1
        state = {"comp": {}, "ikey": {}, "idx": None, "cand": None}
        for l in range(c["num_hidden_layers"]):
            if l in c["engram_layer_ids"]:
                streams = self.engram(streams, ids, l, owned)
            if taps is not None and l in c["dspark_target_layer_ids"]:
                taps.append(streams.mean(1))
            collapsed, post, comb, pre = self.hc(streams, l, "attn", carry)
            y = self.attention(rms(collapsed, self.p(f"layers.{l}.attn_norm.weight"), eps), l, pos, state)
            streams = post[:, :, None] * y[:, None] + torch.einsum("tjk,tjd->tkd", comb, streams)
            carry = pre
            collapsed, post, comb, pre = self.hc(streams, l, "ffn", carry)
            y = self.ffn(rms(collapsed, self.p(f"layers.{l}.ffn_norm.weight"), eps), l, None if image is None else image["mask"])
            streams = post[:, :, None] * y[:, None] + torch.einsum("tjk,tjd->tkd", comb, streams)
            carry = pre
        x = (carry[:, :, None] * streams).sum(1)
        x = rms(x, self.p("norm.weight"), eps)
        return x @ self.p("head.weight").T


def tensors(c):
    g = torch.Generator().manual_seed(SEED)
    h, n = c["hidden_size"], c["hc_mult"]
    hd, ql, heads = c["head_dim"], c["q_lora_rank"], c["num_attention_heads"]
    inter, experts = c["moe_intermediate_size"], c["n_routed_experts"]
    out = {}

    def lin(name, rows, cols, gain=1.0):
        out[name] = (gain * torch.randn(rows, cols, generator=g) / cols ** 0.5).to(torch.bfloat16)

    def vec(name, size, mean=1.0, spread=0.1):
        out[name] = (mean + spread * torch.randn(size, generator=g)).to(torch.bfloat16)

    out["embed.weight"] = torch.randn(VOCAB, h, generator=g).to(torch.bfloat16)
    lin("head.weight", VOCAB, h)
    vec("norm.weight", h)
    m = (2 + n) * n
    for l in range(c["num_hidden_layers"]):
        p = f"layers.{l}"
        r = c["compress_ratios"][l]
        for site in ("attn", "ffn"):
            out[f"{p}.hc_{site}_fn"] = (0.5 * torch.randn(m, n * h, generator=g) / (n * h) ** 0.5).float()
            out[f"{p}.hc_{site}_base"] = (0.3 * torch.randn(m, generator=g)).float()
            out[f"{p}.hc_{site}_scale"] = (1.0 + 0.1 * torch.randn(3, generator=g)).float()
        vec(f"{p}.attn_norm.weight", h)
        vec(f"{p}.ffn_norm.weight", h)
        a = f"{p}.attn"
        lin(f"{a}.wq_a.weight", ql, h)
        lin(f"{a}.wkv.weight", hd, h)
        vec(f"{a}.q_norm.weight", ql)
        vec(f"{a}.kv_norm.weight", hd)
        lin(f"{a}.wq_b.weight", heads * hd, ql)
        lin(f"{a}.wo_a.weight", c["o_groups"] * c["o_lora_rank"], heads * hd // c["o_groups"])
        lin(f"{a}.wo_b.weight", h, c["o_groups"] * c["o_lora_rank"])
        out[f"{a}.attn_sink"] = (2.0 * torch.randn(heads, generator=g)).float()
        if l in c["kv_source_layer_ids"]:
            lin(f"{a}.compressor.wkv.weight", hd, h)
            if r > 1:
                lin(f"{a}.compressor.wgate.weight", hd, h, gain=3.0)
            vec(f"{a}.compressor.norm.weight", hd)
            lin(f"{a}.indexer.wk.weight", c["index_head_dim"], hd)
            vec(f"{a}.indexer.k_norm.weight", c["index_head_dim"])
        if l in c["index_source_layer_ids"]:
            lin(f"{a}.indexer.wq_b.weight", c["index_n_heads"] * c["index_head_dim"], ql, gain=2.0)
            lin(f"{a}.indexer.weights_proj.weight", c["index_n_heads"], h, gain=2.0)
        f = f"{p}.ffn"
        lin(f"{f}.gate.weight", experts, h, gain=4.0)
        out[f"{f}.gate.bias"] = (0.3 * torch.randn(experts, generator=g)).float()
        out[f"{f}.gate.bias_vl"] = (0.3 * torch.randn(experts, generator=torch.Generator().manual_seed(SEED + 100 + l))).float()
        for e in list(range(experts)) + ["shared"]:
            q = f"{f}.experts.{e}" if e != "shared" else f"{f}.shared_experts"
            lin(f"{q}.w1.weight", inter, h)
            lin(f"{q}.w3.weight", inter, h)
            lin(f"{q}.w2.weight", h, inter)
        if l in c["engram_layer_ids"]:
            slot = c["engram_layer_ids"].index(l)
            rows = int(sum(p for per in engram_layout(c)[slot] for p in per))
            width = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"] * c["engram_head_dim"]
            out[f"{p}.engram.embed.weight"] = torch.randn(rows, c["engram_head_dim"], generator=g).to(torch.bfloat16)
            lin(f"{p}.engram.wkv.weight", (n + 1) * h, width, gain=1.5)
            vec(f"{p}.engram.q_weight", n * h)
            out[f"{p}.engram.q_weight"] = out[f"{p}.engram.q_weight"].view(n, h)
            vec(f"{p}.engram.k_weight", n * h)
            out[f"{p}.engram.k_weight"] = out[f"{p}.engram.k_weight"].view(n, h)
    out.update(vision_tensors(c))
    out.update(dspark_tensors(c))
    return {k: v.contiguous() for k, v in out.items()}


def dspark_tensors(c):
    g = torch.Generator().manual_seed(SEED + 700)
    h, n = c["hidden_size"], c["hc_mult"]
    hd, ql, heads = c["head_dim"], c["q_lora_rank"], c["num_attention_heads"]
    inter, experts = c["moe_intermediate_size"], c["dspark_n_routed_experts"]
    layers = c["num_nextn_predict_layers"]
    out = {}

    def lin(name, rows, cols, gain=1.0):
        out[name] = (gain * torch.randn(rows, cols, generator=g) / cols ** 0.5).to(torch.bfloat16)

    def vec(name, size, mean=1.0, spread=0.1):
        out[name] = (mean + spread * torch.randn(size, generator=g)).to(torch.bfloat16)

    m = (2 + n) * n
    for s in range(layers):
        p = f"mtp.{s}"
        for site in ("attn", "ffn"):
            out[f"{p}.hc_{site}_fn"] = (0.5 * torch.randn(m, n * h, generator=g) / (n * h) ** 0.5).float()
            out[f"{p}.hc_{site}_base"] = (0.3 * torch.randn(m, generator=g)).float()
            out[f"{p}.hc_{site}_scale"] = (1.0 + 0.1 * torch.randn(3, generator=g)).float()
        vec(f"{p}.attn_norm.weight", h)
        vec(f"{p}.ffn_norm.weight", h)
        a = f"{p}.attn"
        lin(f"{a}.wq_a.weight", ql, h)
        lin(f"{a}.wkv.weight", hd, h)
        vec(f"{a}.q_norm.weight", ql)
        vec(f"{a}.kv_norm.weight", hd)
        lin(f"{a}.wq_b.weight", heads * hd, ql)
        lin(f"{a}.wo_a.weight", c["o_groups"] * c["o_lora_rank"], heads * hd // c["o_groups"])
        lin(f"{a}.wo_b.weight", h, c["o_groups"] * c["o_lora_rank"])
        out[f"{a}.attn_sink"] = (2.0 * torch.randn(heads, generator=g)).float()
        f = f"{p}.ffn"
        lin(f"{f}.gate.weight", experts, h, gain=4.0)
        out[f"{f}.gate.bias"] = (0.3 * torch.randn(experts, generator=g)).float()
        out[f"{f}.gate.bias_vl"] = (0.3 * torch.randn(experts, generator=g)).float()
        for e in list(range(experts)) + ["shared"]:
            q = f"{f}.experts.{e}" if e != "shared" else f"{f}.shared_experts"
            lin(f"{q}.w1.weight", inter, h)
            lin(f"{q}.w3.weight", inter, h)
            lin(f"{q}.w2.weight", h, inter)
    lin("mtp.0.main_proj.weight", h, h * len(c["dspark_target_layer_ids"]))
    vec("mtp.0.main_norm.weight", h)
    last = f"mtp.{layers - 1}"
    vec(f"{last}.norm.weight", h)
    rank = c["dspark_markov_rank"]
    out[f"{last}.markov_head.embed.weight"] = torch.randn(VOCAB, rank, generator=g).to(torch.bfloat16)
    lin(f"{last}.markov_head.head.weight", VOCAB, rank, gain=2.0)
    lin(f"{last}.confidence_head.proj.weight", 1, h + rank)
    return out


VISION = {"dim": 64, "heads": 4, "inter": 96, "layers": 2, "patch": 14, "ratio": 3, "theta": 10000.0}


def vision_tensors(c):
    g = torch.Generator().manual_seed(SEED + 500)
    v, h = VISION, c["hidden_size"]
    out = {}

    def lin(name, rows, cols, gain=1.0, bias=False):
        out[f"{name}.weight"] = (gain * torch.randn(rows, cols, generator=g) / cols ** 0.5).to(torch.bfloat16)
        if bias:
            out[f"{name}.bias"] = (0.1 * torch.randn(rows, generator=g)).to(torch.bfloat16)

    def norm(name, width):
        out[f"{name}.weight"] = (1.0 + 0.1 * torch.randn(width, generator=g)).to(torch.bfloat16)

    lin("vision.patch_embed.proj", v["dim"], 3 * v["patch"] ** 2, bias=True)
    for i in range(v["layers"]):
        b = f"vision.blocks.{i}"
        norm(f"{b}.norm1", v["dim"])
        lin(f"{b}.attn.wqkv", 3 * v["dim"], v["dim"], bias=True)
        lin(f"{b}.attn.wo", v["dim"], v["dim"], bias=True)
        norm(f"{b}.norm2", v["dim"])
        lin(f"{b}.mlp.w1", 2 * v["inter"], v["dim"])
        lin(f"{b}.mlp.w2", v["dim"], v["inter"])
    norm("vision.norm", v["dim"])
    lin("aligner.w1", h, v["dim"] * v["ratio"] ** 2, bias=True)
    lin("aligner.w2", h, h, bias=True)
    for name in ("image_start", "image_end", "image_newline"):
        out[name] = torch.randn(h, generator=g).to(torch.bfloat16)
    return out


def make():
    from safetensors.torch import load_file, save_file

    folder = FIXTURES / NAME
    tok = tokenizer()
    tmap, size = token_map(tok)
    raw = config()
    c = raw["text_config"]
    c["engram_compressed_vocab_size"] = size
    c["engram_num_embeddings"] = [int(sum(p for per in layer for p in per)) for layer in engram_layout(c)]
    path = folder / "model.safetensors"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        save_file(tensors(c), path)
        (folder / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
        tok.save(str(folder / "tokenizer.json"))
    c = json.loads((folder / "config.json").read_text())["text_config"]
    return Model(c, load_file(path), tmap), c, tmap


REAL_QUANT = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"}
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
TABLE_GROUP = 8
INT4_TABLE_GROUP = 32
INT4_FORMAT = "int4_fp16s32"
INT4 = False


def int4_groups(w, group):
    r, k = w.shape
    group = min(group, k)
    groups = w.float().reshape(r, k // group, group)
    amax = groups.abs().amax(dim=2, keepdim=True).clamp(min=1e-30)
    scale = (amax / 7.5).to(torch.float16)
    q = (groups / scale.float()).round().clamp(-8, 7).to(torch.int8)
    nib = (q + 8).to(torch.uint8).reshape(r, k)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    deq = (q.float() * scale.float()).reshape(r, k)
    return packed.contiguous(), scale.reshape(r, k // group).contiguous(), deq.to(torch.bfloat16)


def e8m0(exp):
    return (exp + 127).clamp(0, 254).to(torch.uint8)


def fp8_blocks(w):
    r, k = w.shape
    blocks = w.float().reshape(r // 32, 32, k // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax / 448.0))
    q = (blocks / torch.exp2(exp)).to(torch.float8_e4m3fn)
    deq = (q.float() * torch.exp2(exp)).reshape(r, k)
    return q.reshape(r, k), e8m0(exp.reshape(r // 32, k // 32)), deq.to(torch.bfloat16)


def fp8_groups(w, group):
    r, k = w.shape
    groups = w.float().reshape(r, k // group, group)
    amax = groups.abs().amax(dim=2, keepdim=True).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax / 448.0))
    q = (groups / torch.exp2(exp)).to(torch.float8_e4m3fn)
    deq = (q.float() * torch.exp2(exp)).reshape(r, k)
    return q.reshape(r, k), e8m0(exp.reshape(r, k // group)), deq.to(torch.bfloat16)


def mxfp4(w):
    r, k = w.shape
    groups = w.float().reshape(r, k // 32, 32)
    amax = groups.abs().amax(dim=2, keepdim=True).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax / 6.0))
    scaled = groups / torch.exp2(exp)
    a = scaled.abs()
    idx = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int() + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int()).to(torch.uint8)
    nib = idx | ((scaled < 0) & (idx != 0)).to(torch.uint8) << 3
    flat = nib.reshape(r, k)
    packed = (flat[:, 0::2] | (flat[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    sign = torch.where(nib >= 8, -1.0, 1.0)
    deq = (E2M1[(nib & 7).long()] * sign * torch.exp2(exp)).reshape(r, k)
    return packed.contiguous(), e8m0(exp.reshape(r, k // 32)), deq.to(torch.bfloat16)


def quantise_real(bf16):
    stored, dequant = {}, {}
    only = os.environ.get("V41_QUANT_ONLY", "experts,table,blocks").split(",")
    for name, w in bf16.items():
        module = name[: -len(".weight")] if name.endswith(".weight") else None
        tail = name.rsplit(".", 2)
        if module is None or w.dim() != 2:
            stored[name] = dequant[name] = w
        elif ".experts." in name and tail[-2] in ("w1", "w2", "w3") and "onlygrid" in only:
            stored[name] = dequant[name] = mxfp4(w)[2]
        elif ".experts." in name and tail[-2] in ("w1", "w2", "w3") and "requant" in only:
            stored[name] = w
            dequant[name] = mxfp4(w)[2]
        elif ".experts." in name and tail[-2] in ("w1", "w2", "w3") and "experts" in only:
            q, s, d = mxfp4(w)
            stored[name], stored[f"{module}.scale"], dequant[name] = q, s.view(torch.float8_e8m0fnu), d
        elif name.endswith("engram.embed.weight") and "table" in only:
            if INT4:
                q, s, d = int4_groups(w, INT4_TABLE_GROUP)
                stored[name], stored[f"{module}.scale"], dequant[name] = q, s, d
            else:
                q, s, d = fp8_groups(w, TABLE_GROUP)
                stored[name], stored[f"{module}.scale"], dequant[name] = q, s.view(torch.float8_e8m0fnu), d
        elif "shared_experts" in name and ("experts" in only or "requant" in only or "onlygrid" in only) and "blocks" not in only:
            stored[name] = w
            dequant[name] = mxfp4(w)[2] if "onlygrid" not in only else mxfp4(w)[2]
            if "onlygrid" in only:
                stored[name] = mxfp4(w)[2]
        elif any(f".{k}." in name for k in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shared_experts")) and "compressor" not in name and "indexer" not in name and "blocks" in only:
            q, s, d = fp8_blocks(w)
            stored[name], stored[f"{module}.scale"], dequant[name] = q, s.view(torch.float8_e8m0fnu), d
            if "shared_experts" in name and "experts" in only:
                dequant[name] = mxfp4(d)[2]
        else:
            stored[name] = dequant[name] = w
    return stored, dequant


def make_real():
    from safetensors.torch import save_file

    global NAME, INT4
    INT4 = os.environ.get("V41_ENGRAM_FORMAT") == INT4_FORMAT
    base = NAME
    tok = tokenizer()
    tmap, size = token_map(tok)
    raw = config()
    c = raw["text_config"]
    c["engram_compressed_vocab_size"] = size
    c["engram_num_embeddings"] = [int(sum(p for per in layer for p in per)) for layer in engram_layout(c)]
    raw["quantization_config"] = {k: v for k, v in REAL_QUANT.items() if k != "expert_dtype" or "experts" in os.environ.get("V41_QUANT_ONLY", "experts") or "requant" in os.environ.get("V41_QUANT_ONLY", "experts") or "onlygrid" in os.environ.get("V41_QUANT_ONLY", "experts")}
    if INT4:
        raw["quantization_config"]["engram_embed_format"] = INT4_FORMAT
    NAME = f"{base}-ue8m0" if not INT4 else f"{base}-int4s32"
    folder = FIXTURES / NAME
    stored, dequant = quantise_real(tensors(c))
    path = folder / "model.safetensors"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in stored.items()}, path)
        (folder / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
        tok.save(str(folder / "tokenizer.json"))
    return Model(c, dequant, tmap), c, tmap


def image_case(model, c, g):
    import sys as _sys
    from types import SimpleNamespace

    base = Path.home() / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots"
    _sys.path.insert(0, str(next(base.iterdir()) / "inference"))
    import vision

    v, h = VISION, c["hidden_size"]
    n_h, n_w = 6, 9
    args = SimpleNamespace(vision_dim=v["dim"], vision_n_heads=v["heads"], vision_inter_dim=v["inter"], vision_n_layers=v["layers"], vision_patch_size=v["patch"], vision_rope_theta=v["theta"], vision_downsample_ratio=v["ratio"], dim=h)
    vit, aligner = vision.ViT(args), vision.Aligner(args)
    weights = {k: t.float() for k, t in model.w.items()}
    vit.load_state_dict({k[len("vision."):]: t for k, t in weights.items() if k.startswith("vision.")})
    aligner.load_state_dict({k[len("aligner."):]: t for k, t in weights.items() if k.startswith("aligner.")})
    patches = (torch.randn(n_h * n_w, 3 * v["patch"] ** 2, generator=g)).to(torch.bfloat16).float()
    rows = vision_rows(vit, aligner, patches, n_h, n_w, weights)
    llm_h, llm_w = (n_h + v["ratio"] - 1) // v["ratio"], (n_w + v["ratio"] - 1) // v["ratio"]
    span = 2 + llm_h * (llm_w + 1)
    ids = torch.randint(3, VOCAB - 1, (24,), generator=g).tolist()
    at = 8
    ids = ids[:at] + [IMAGE_TOKEN] * span + ids[at:]
    embeds = torch.zeros(span, h)
    embeds[0] = weights["image_start"]
    k = 1
    for y in range(llm_h):
        for x in range(llm_w):
            embeds[k] = rows[y * llm_w + x]
            k += 1
        embeds[k] = weights["image_newline"]
        k += 1
    embeds[k] = weights["image_end"]
    mask = torch.zeros(len(ids), dtype=torch.bool)
    mask[at : at + span] = True
    image = {"rows": torch.arange(at, at + span), "embeds": embeds, "mask": mask}
    return ids, patches, (n_h, n_w), rows, image


def vision_rows(vit, aligner, patches, n_h, n_w, weights):
    with torch.inference_mode():
        return aligner(vit(patches, n_h, n_w), n_h, n_w)


def dspark_case(model, c, ids, seq, out):
    taps = []
    with torch.inference_mode():
        model.forward(seq[:-1], taps=taps)
        rounds = []
        for j in range(DSPARK_STEPS):
            pos = len(ids) + j - 1
            token = seq[pos + 1]
            out_ids, logits, conf = model.dspark_round(taps, token, pos)
            rounds.append({"pos": pos, "token": token, "ids": out_ids, "confidence": conf.tolist()})
            logits.float().numpy().astype(np.float32).tofile(out / f"{NAME}.dspark.{j}.logits.bin")
    torch.stack(taps).float().numpy().astype(np.float32).tofile(out / f"{NAME}.dspark.taps.bin")
    (out / f"{NAME}.dspark.json").write_text(json.dumps({"block": c["dspark_block_size"], "targets": c["dspark_target_layer_ids"], "rows": len(seq) - 1, "rounds": rounds}))
    print(NAME, "dspark rounds", [r["ids"] for r in rounds])


def main(out_dir, real=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, c, tmap = make_real() if real else make()
    g = torch.Generator().manual_seed(SEED + 3)
    ids = torch.randint(3, VOCAB, (PROMPT,), generator=g).tolist()
    with torch.inference_mode():
        logits = model.forward(ids)
        seq = list(ids)
        for _ in range(GREEDY):
            seq.append(int(model.forward(seq)[-1].argmax()))
    logits.float().numpy().astype(np.float32).tofile(out / f"{NAME}.ref.bin")
    hashes = {str(l): engram_hashes(ids, tmap, c, i).tolist() for i, l in enumerate(c["engram_layer_ids"])}
    (out / f"{NAME}.ref.json").write_text(json.dumps({"tokens": ids, "greedy": seq[PROMPT:], "vocab": VOCAB, "token_map": tmap, "hashes": hashes}))
    model.alias_dspark()
    dspark_case(model, c, ids, seq, out)
    ig = torch.Generator().manual_seed(SEED + 900)
    image_ids, patches, grid, rows, image = image_case(model, c, ig)
    with torch.inference_mode():
        image_logits = model.forward(image_ids, image)
        text_logits = model.forward(image_ids)
    image_logits.float().numpy().astype(np.float32).tofile(out / f"{NAME}.image.ref.bin")
    patches.numpy().astype(np.float32).tofile(out / f"{NAME}.image.patches.bin")
    rows.detach().float().numpy().astype(np.float32).tofile(out / f"{NAME}.image.rows.bin")
    image["embeds"].float().numpy().astype(np.float32).tofile(out / f"{NAME}.image.embeds.bin")
    shift = float((image_logits - text_logits).abs().max())
    (out / f"{NAME}.image.json").write_text(json.dumps({"tokens": image_ids, "grid": [1, grid[0], grid[1]], "image_token": IMAGE_TOKEN, "vocab": VOCAB, "image_effect": shift}))
    print(NAME, "image effect on logits", shift)
    print(NAME, "->", out)


if __name__ == "__main__":
    main(sys.argv[1], real=len(sys.argv) > 2 and sys.argv[2] == "real")
