import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent))
import tiny_deepseek_v41 as ref

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
PROMPT = "The quick brown fox jumps over the lazy dog while the sun sets behind the tall trees near the quiet river bank, and a small bird sings from the old oak tree."


class Weights:
    def __init__(self, folder):
        self.folder = Path(folder)
        index = json.loads((self.folder / "model.safetensors.index.json").read_text())["weight_map"]
        self.index = index
        self.files = {}
        self.cache = {}

    def handle(self, name):
        file = self.index[name]
        if file not in self.files:
            self.files[file] = safe_open(str(self.folder / file), "pt")
        return self.files[file]

    def raw(self, name):
        return self.handle(name).get_tensor(name)

    def has(self, name):
        return name in self.index

    def dequant(self, name):
        t = self.raw(name)
        base = name[: -len(".weight")] if name.endswith(".weight") else None
        scale_name = f"{base}.scale" if base else None
        if base is None or not self.has(scale_name):
            return t
        s = self.raw(scale_name).float()
        if t.dtype == torch.int8:
            u = t.view(torch.uint8)
            nib = torch.stack((u & 15, u >> 4), -1).flatten(1)
            sign = torch.where(nib >= 8, -1.0, 1.0)
            vals = E2M1[(nib & 7).long()] * sign
            return (vals.view(vals.shape[0], -1, 32) * s[:, :, None]).flatten(1).to(torch.bfloat16)
        w = t.float()
        r, k = w.shape
        if s.shape == (r, k // 32):
            return (w.view(r, k // 32, 32) * s[:, :, None]).flatten(1).to(torch.bfloat16)
        assert s.shape == (r // 32, k // 32), (name, w.shape, s.shape)
        return (w.view(r // 32, 32, k // 32, 32) * s[:, None, :, None]).reshape(r, k).to(torch.bfloat16)

    def table_rows(self, name, rows):
        base = name[: -len(".weight")]
        w = self.handle(name).get_slice(name)
        s = self.handle(f"{base}.scale").get_slice(f"{base}.scale")
        out = []
        for r in rows:
            q = w[r : r + 1].float()
            sc = s[r : r + 1].float()
            out.append((q.view(1, -1, 32) * sc[:, :, None]).flatten(1).to(torch.bfloat16))
        return torch.cat(out)

    def __getitem__(self, name):
        if ".experts." in name:
            return self.dequant(name)
        if name not in self.cache:
            self.cache[name] = self.dequant(name)
        return self.cache[name]


class LazyEngram(ref.Model):
    def ffn(self, x, l):
        import torch.nn.functional as F

        c = self.c
        f = f"layers.{l}.ffn"
        limit = c["swiglu_limit"]
        logits = x @ self.p(f"{f}.gate.weight").T
        scores = torch.sqrt(F.softplus(logits))
        choose = torch.topk(scores + self.p(f"{f}.gate.bias"), c["num_experts_per_tok"], -1).indices
        wts = scores.gather(1, choose)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * c["routed_scaling_factor"]

        def mlp(x, p, requant=False):
            ws = []
            for k in ("w1", "w3", "w2"):
                w = self.w.dequant(f"{p}.{k}.weight")
                ws.append(ref.mxfp4(w)[2] if requant else w)
            g = (x @ ws[0].float().T).clamp(max=limit)
            u = (x @ ws[1].float().T).clamp(min=-limit, max=limit)
            return (F.silu(g) * u) @ ws[2].float().T

        out = mlp(x, f"{f}.shared_experts", os.environ.get("V41_SHARED") == "mxfp4")
        for e in sorted(set(choose.flatten().tolist())):
            rows, slots = (choose == e).nonzero(as_tuple=True)
            y = mlp(x[rows], f"{f}.experts.{e}")
            out[rows] += wts[rows, slots][:, None] * y
        return out

    def engram(self, x, ids, l):
        import math

        c = self.c
        slot = c["engram_layer_ids"].index(l)
        hashes = ref.engram_hashes(ids, self.tmap, c, slot)
        name = f"layers.{l}.engram.embed.weight"
        flat = hashes.flatten().tolist()
        unique = sorted(set(flat))
        table = self.w.table_rows(name, unique).float()
        where = {r: i for i, r in enumerate(unique)}
        rows = table[torch.tensor([where[r] for r in flat])].view(hashes.shape[0], -1)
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
        return out

    def forward_traced(self, ids):
        c = self.c
        n, eps = c["hc_mult"], c["rms_norm_eps"]
        t = len(ids)
        pos = torch.arange(t)
        x = self.p("embed.weight")[torch.tensor(ids)]
        streams = x[:, None].repeat(1, n, 1)
        carry = torch.zeros(t, n)
        carry[:, 0] = 1
        state = {"comp": {}, "ikey": {}, "idx": None, "cand": None}
        per_layer = []
        for l in range(c["num_hidden_layers"]):
            if l in c["engram_layer_ids"]:
                streams = self.engram(streams, ids, l)
            collapsed, post, comb, pre = self.hc(streams, l, "attn", carry)
            y = self.attention(ref.rms(collapsed, self.p(f"layers.{l}.attn_norm.weight"), eps), l, pos, state)
            streams = post[:, :, None] * y[:, None] + torch.einsum("tjk,tjd->tkd", comb, streams)
            carry = pre
            collapsed, post, comb, pre = self.hc(streams, l, "ffn", carry)
            y = self.ffn(ref.rms(collapsed, self.p(f"layers.{l}.ffn_norm.weight"), eps), l)
            streams = post[:, :, None] * y[:, None] + torch.einsum("tjk,tjd->tkd", comb, streams)
            carry = pre
            per_layer.append(streams.clone())
            print("layer", l, "done", flush=True)
        xo = (carry[:, :, None] * streams).sum(1)
        xo = ref.rms(xo, self.p("norm.weight"), eps)
        return per_layer, xo @ self.p("head.weight").T


def main(folder, out_dir):
    from tokenizers import Tokenizer

    folder = Path(folder)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = json.loads((folder / "config.json").read_text())["text_config"]
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tmap, size = ref.token_map(tok)
    assert size == c["engram_compressed_vocab_size"], (size, c["engram_compressed_vocab_size"])
    layout = ref.engram_layout(c)
    rows = [int(sum(p for per in layer for p in per)) for layer in layout]
    assert rows[0] == c["engram_num_embeddings"][0], (rows, c["engram_num_embeddings"])
    ids = tok.encode(PROMPT).ids[:40]
    torch.set_num_threads(24)
    w = Weights(folder)
    model = LazyEngram(c, w, tmap)
    with torch.inference_mode():
        layers, logits = model.forward_traced(ids)
    stack = torch.stack(layers).float().numpy().astype(np.float32)
    stack.tofile(out / "real.layers.bin")
    logits.float().numpy().astype(np.float32).tofile(out / "real.logits.bin")
    (out / "real.json").write_text(json.dumps({"tokens": ids, "vocab": c["vocab_size"], "layers": len(layers), "hashes": ref.engram_hashes(ids, tmap, c, 0).tolist()}))
    print("ref ->", out, "tokens", len(ids))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
