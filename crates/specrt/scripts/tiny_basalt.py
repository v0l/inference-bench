import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASALT = Path(os.environ.get("BASALT_REPO", Path.home() / "git/basalt"))
OUT = HERE.parent / "tests/fixtures/basalt"
for p in (HERE, BASALT / "tools", BASALT / "tools/convert"):
    sys.path.insert(0, str(p))

import checkpoint_experts as experts_codec  # noqa: E402
import ggufq  # noqa: E402
import tiny_deepseek_v41 as tiny  # noqa: E402
import deepseek41_release as release  # noqa: E402
import stq as codec  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_stq_pack import write_safetensors  # noqa: E402

HIDDEN = INTER = 128
EXPERTS = 4
LAYERS = 2
NAME = "tiny-deepseek-v41"
STQ_NAME = "tiny-deepseek-v41-stq"
GROUPS = [[(2, 48, 50), (2, 24, 24)], [(1, 64, 26), (3, 32, 32)]]
PERMS = [[2, 0, 3, 1], [3, 2, 1, 0]]
IMAGE = "<｜deepseek_image｜>"
ADDED = ["<s>", "</s>", "<pad>", "<noise>", IMAGE]
MERGES = [("t", "h"), ("th", "e"), ("Ġ", "the"), ("Ġ", "a")]
CHAT = "{% for m in messages %}<s>{{ m.content }}</s>{% endfor %}"
PART_GB = 0.008
PAIR1_EXPERTS = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 3)]
PAIR1_STRIDE = 7
SIZED = "v41-stq-sizes.json.gz"
PROMPT = 40
GREEDY = 32


def vocabulary():
    chars = [c for _, c in sorted(release._bytes_to_unicode().items())]
    merged = [a + b for a, b in MERGES]
    return chars + merged


def tokenizer_files(folder):
    words = vocabulary()
    tokens = words + ADDED
    tj = {
        "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(words)}, "merges": [f"{a} {b}" for a, b in MERGES]},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": len(words) + i, "content": c, "special": i < 3} for i, c in enumerate(ADDED)],
    }
    (folder / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "add_bos_token": False}))
    (folder / "chat_template.jinja").write_text(CHAT)
    return tokens, set(range(len(words), len(tokens)))


def config(tokens, added):
    tiny.VOCAB = len(tokens)
    tiny.DSPARK_LAYERS = 1
    tiny.DSPARK_TARGETS = [0, 1]
    tiny.TABLE_GROUP = 32
    tiny.VISION = dict(tiny.VISION, layers=1)
    raw = tiny.config()
    raw["image_token_id"] = tokens.index(IMAGE)
    raw["pad_token_id"] = tokens.index("<pad>")
    c = raw["text_config"]
    c.update(
        vocab_size=len(tokens), hidden_size=HIDDEN, moe_intermediate_size=INTER, num_hidden_layers=LAYERS,
        q_lora_rank=128, o_lora_rank=64, compress_ratios=[0, 2, 0], kv_source_layer_ids=[1], index_source_layer_ids=[1],
        candidate_source_layer_id=1, engram_layer_ids=[1], engram_vocab_size=17, engram_max_ngram_size=4,
        engram_n_heads=2, engram_head_dim=256, engram_pad_token_id=tokens.index("<pad>"),
        dspark_noise_token_id=tokens.index("<noise>"),
    )
    _, c["engram_compressed_vocab_size"] = release.engram_token_map(tokens, added)
    c["engram_num_embeddings"] = [int(sum(p for per in layer for p in per)) for layer in tiny.engram_layout(c)]
    raw["quantization_config"] = tiny.REAL_QUANT
    raw["vision_config"].update(num_hidden_layers=1, max_image_tokens=1024, min_pixels=1024)
    return raw


def checkpoint(folder):
    from safetensors.torch import save_file

    folder.mkdir()
    tokens, added = tokenizer_files(folder)
    raw = config(tokens, added)
    stored, _ = tiny.quantise_real(tiny.tensors(raw["text_config"]))
    (folder / "config.json").write_text(json.dumps(raw, indent=2))

    def shard(name):
        if name.startswith("layers.") and ".engram." not in name:
            return 1 + int(name.split(".")[1])
        if ".engram." in name:
            return 1 + LAYERS
        return 0

    weights = {}
    for i in range(LAYERS + 2):
        part = {k: v.contiguous() for k, v in stored.items() if shard(k) == i}
        f = f"model-{i + 1:05d}-of-{LAYERS + 2:05d}.safetensors"
        save_file(part, folder / f)
        weights.update({k: f for k in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
    return stored


def raw_bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stq_inputs(folder, stored):
    folder.mkdir()
    rng = np.random.default_rng(3)
    meta = {"format": "stq", "codebook": "pair1", "window": "16", "tile_order": "pair_major"}
    blobs = {}
    for l in range(LAYERS):
        router = stored[f"layers.{l}.ffn.gate.weight"].float().numpy().astype("<f4")
        bias = stored[f"layers.{l}.ffn.gate.bias"].numpy().astype("<f4")
        vl = stored[f"layers.{l}.ffn.gate.bias_vl"].numpy().astype("<f4")
        inverse = np.argsort(PERMS[l])
        write_safetensors(folder / f"model-trunk-{l:02d}.safetensors", {
            f"layers.{l}.ffn.gate.weight": router[inverse],
            f"layers.{l}.ffn.gate.bias": bias[inverse],
            f"layers.{l}.ffn.gate.bias_vl": vl[inverse],
        })
        tensors, at = {}, 0
        for g, (count, ng, nd) in enumerate(GROUPS[l]):
            tiles = {
                "gate": rng.integers(0, 65536, (count, INTER // 32, HIDDEN // 16, 2, ng), dtype="<u2"),
                "up": rng.integers(0, 65536, (count, INTER // 32, HIDDEN // 16, 2, ng), dtype="<u2"),
                "down": rng.integers(0, 65536, (count, HIDDEN // 32, INTER // 16, 2, nd), dtype="<u2"),
            }
            vectors = {}
            for role, (i, o) in (("gate", (HIDDEN, INTER)), ("up", (HIDDEN, INTER)), ("down", (INTER, HIDDEN))):
                p = f"model.layers.{l}.mlp.switch_mlp.{role}_proj.g{g}"
                suh = rng.normal(0, 1, (count, i)).astype("<f2")
                svh = rng.normal(0, 1, (count, o)).astype("<f2")
                tensors.update({f"{p}.trellis_pm": tiles[role], f"{p}.suh": suh, f"{p}.svh": svh})
                vectors[role] = (suh, svh)
            for local in range(count):
                expert = PERMS[l].index(at + local)
                blobs[(l, expert)] = (
                    192 + (ng - 24) // 2,
                    192 + (nd - 24) // 2,
                    b"".join(tiles[r][local].tobytes() for r in ("gate", "up", "down"))
                    + b"".join(v[local].tobytes() for r in ("gate", "up", "down") for v in vectors[r]),
                )
            at += count
        write_safetensors(folder / f"model-layer-{l:02d}.safetensors", tensors, meta)
    return blobs


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, *map(str, args)], check=True, env=env)


def source_digests(stored):
    named = {
        "token_embd.weight": "embed.weight",
        "output.weight": "head.weight",
        "blk.1.indexer.proj.weight": "layers.1.attn.indexer.weights_proj.weight",
    }
    out = {name: digest(raw_bytes(stored[src])) for name, src in named.items()}
    codes = stored["layers.1.engram.embed.weight"].contiguous().view(torch.uint8).numpy().reshape(-1, 8, 32)
    scales = stored["layers.1.engram.embed.scale"].contiguous().view(torch.uint8).numpy().reshape(-1, 8, 1)
    out["per_layer_token_embd.weight"] = digest(np.concatenate([scales, codes], axis=2).tobytes())
    return out


def describe(first, tokens):
    pack = ModelFile(str(first))
    meta = json.loads(pack.read("meta"))
    sections = {n: {"bytes": pack.section(n)[1], "sha256": digest(pack.read(n))} for n in pack.names()}
    tensors = {}
    for name, t in meta["tensors"].items():
        data = pack.read(t.get("section", "gguf"))[t["offset"]:t["offset"] + t["bytes"]]
        tensors[name] = {"type_id": t["type_id"], "shape": list(reversed(t["shape"])), "bytes": t["bytes"], "sha256": digest(data)}
    return {"sections": sections, "tensors": tensors, "vocab": len(tokens), "chat_template": CHAT, "name": meta["name"]}


def store(path):
    with open(OUT / f"{path.name}.gz", "wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
            z.write(path.read_bytes())


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        if old.name != SIZED:
            old.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        stored = checkpoint(t / "ck")
        tokens = vocabulary() + ADDED
        base = t / f"{NAME}.basalt"
        run(BASALT / "tools/convert/convert.py", "--checkpoint", t / "ck", "--out", base, "--name", NAME, "--workers", "2")
        blobs = stq_inputs(t / "stq", stored)
        stq = t / f"{STQ_NAME}.basalt"
        run(BASALT / "tools/convert/stq_pack.py", "--base", base, "--stq", t / "stq", "--out", stq, "--name", STQ_NAME, "--verify")
        (t / "parts").mkdir()
        run(BASALT / "tools/resplit.py", stq, "--out", t / "parts", "--max-part-gb", str(PART_GB))
        parts = sorted((t / "parts").glob("*.basalt"))
        assert len(parts) > 1, parts

        manifest = {"source": source_digests(stored), NAME: describe(base, tokens), STQ_NAME: describe(parts[0], tokens)}
        manifest[NAME]["files"] = [base.name]
        manifest[STQ_NAME]["files"] = [p.name for p in parts]
        experts = []
        for l in range(LAYERS):
            for e in range(EXPERTS):
                gu, d, blob = blobs[(l, e)]
                experts.append({"layer": l, "expert": e, "gu": gu, "d": d, "bytes": len(blob), "sha256": digest(blob)})
        manifest[STQ_NAME]["experts"] = experts
        manifest[NAME]["experts"] = mxfp4_experts(base)
        values = dequantised(t / "ck")
        manifest[NAME]["values"] = tensor_values(base, values)
        manifest[NAME]["expert_values"] = expert_values(values)
        manifest["engram"] = engram_variants(values)
        for p in [base, *parts]:
            store(p)
        (OUT / "checkpoint-config.json").write_bytes((t / "ck" / "config.json").read_bytes())
        pair1_reference(blobs)
        greedy_reference(t / "ck", blobs)
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def dequantised(folder):
    raw = json.loads((folder / "config.json").read_text())
    bf16 = tiny.tensors(raw["text_config"])
    values = tiny.quantise_real(bf16)[1]
    values.update({n: tiny.fp8_blocks(w)[2] for n, w in bf16.items() if "shared_experts" in n and w.dim() == 2})
    return values


def pair1_experts(blobs):
    out = {}
    linears = (("w1", HIDDEN, INTER), ("w3", HIDDEN, INTER), ("w2", INTER, HIDDEN))
    for (l, e), (gu, d, blob) in blobs.items():
        ns = [24 + 2 * (t - 192) for t in (gu, gu, d)]
        at, tiles = 0, []
        for (_, k, m), n in zip(linears, ns):
            words = k * m // 256 * n
            tiles.append(np.frombuffer(blob, "<u2", words, at))
            at += 2 * words
        for (role, k, m), n, stored in zip(linears, ns, tiles):
            suh = np.frombuffer(blob, "<f2", k, at)
            svh = np.frombuffer(blob, "<f2", m, at + 2 * k)
            at += 2 * (k + m)
            dense = codec.weight(codec.pair_major_to_pack(stored, k // 16, m // 16, n), suh, svh, n)
            out[f"layers.{l}.ffn.experts.{e}.{role}.weight"] = torch.from_numpy(dense.T.astype("<f4"))
    return out


def greedy_reference(folder, blobs):
    c = json.loads((folder / "config.json").read_text())["text_config"]
    tokens = vocabulary() + ADDED
    tmap, _ = release.engram_token_map(tokens, set(range(len(vocabulary()), len(tokens))))
    fp4 = tiny.quantise_real(tiny.tensors(c))[1]
    stq = dict(dequantised(folder), **pair1_experts(blobs))
    ids = torch.randint(0, len(vocabulary()), (PROMPT,), generator=torch.Generator().manual_seed(tiny.SEED + 7)).tolist()
    out = {"tokens": ids, "vocab": len(tokens)}
    table = "layers.1.engram.embed.weight"
    q6k = dict(stq, **{table: q6k_table(stq[table].shape[0])[1]})
    for name, weights in ((NAME, fp4), (STQ_NAME, stq), (f"{STQ_NAME}-q6k", q6k)):
        model = tiny.Model(c, weights, tmap)
        with torch.inference_mode():
            logits = model.forward(ids)
            seq, margin = list(ids), float("inf")
            for _ in range(GREEDY):
                top = model.forward(seq)[-1].topk(2)
                margin = min(margin, float(top.values[0] - top.values[1]))
                seq.append(int(top.indices[0]))
        path = OUT / f"{name}.logits.bin"
        path.write_bytes(logits.float().numpy().astype("<f4").tobytes())
        store(path)
        path.unlink()
        out[name] = {"greedy": seq[PROMPT:], "margin": margin, "scale": float(logits.abs().max())}
        print(name, "greedy", seq[PROMPT:], "smallest margin", margin, "logit scale", out[name]["scale"])
    (OUT / "greedy.json").write_text(json.dumps(out, sort_keys=True) + "\n")


def values_digest(tensors):
    return digest(b"".join(np.ascontiguousarray(t.float().numpy(), "<f4").tobytes() for t in tensors))


def tensor_values(base, values):
    meta = json.loads(ModelFile(str(base)).read("meta"))
    out = {}
    for row in meta["conversions"]["tensors"]:
        name, sources = row["name"], row["from"]
        if name.endswith("_exps.weight"):
            continue
        if row["method"] == "gate_product":
            q, k = sorted(sources, key=lambda n: n.endswith("k_weight"))
            out[name] = values_digest([values[q].float() * values[k].float()])
        elif name.startswith("vision/") and name.endswith(("ffn_gate.weight", "ffn_up.weight")):
            out[name] = values_digest([values[sources[0]].chunk(2, 0)[int(name.endswith("ffn_up.weight"))]])
        else:
            out[name] = values_digest([values[s] for s in sources])
    out["per_layer_token_embd.weight"] = values_digest(engram_tables(values))
    return out


def engram_tables(values):
    return [values[f"layers.{l}.engram.embed.weight"] for l in range(LAYERS) if f"layers.{l}.engram.embed.weight" in values]


def expert_values(values):
    roles = ("w1", "w3", "w2")
    return [values_digest([values[f"layers.{l}.ffn.experts.{e}.{w}.weight"] for e in range(EXPERTS)]) for l in range(LAYERS) for w in roles]


def q6k_table(rows):
    q6k = np.random.default_rng(14).integers(0, 256, (rows, 210), np.uint8)
    q6k[:, 208:] = np.frombuffer(np.full(rows, 1 / 4096, "<f2").tobytes(), np.uint8).reshape(-1, 2)
    return q6k, torch.from_numpy(np.ascontiguousarray(ggufq.dequantize(q6k, ggufq.GGMLQuantizationType.Q6_K)))


def engram_variants(values):
    table = torch.cat([t.float() for t in engram_tables(values)])
    q6k, q6k_values = q6k_table(table.shape[0])
    codes, scales, mx = tiny.mxfp4(table)
    rows = {
        "q6k": (14, q6k.tobytes(), q6k_values),
        "mxfp4": (39, experts_codec.mxfp4_rows(codes.view(torch.uint8).numpy(), scales.numpy()).tobytes(), mx),
    }
    out = {}
    for name, (type_id, data, deq) in rows.items():
        path = OUT / f"engram-{name}.bin"
        path.write_bytes(data)
        store(path)
        path.unlink()
        out[name] = {"type_id": type_id, "bytes": len(data), "values": values_digest([deq])}
    return out


def pair1_reference(blobs):
    rates, entries, samples = set(), [], []
    linears = (("gate", HIDDEN, INTER), ("up", HIDDEN, INTER), ("down", INTER, HIDDEN))
    for l, e in PAIR1_EXPERTS:
        gu, d, blob = blobs[(l, e)]
        ns = [24 + 2 * (t - 192) for t in (gu, gu, d)]
        rates.update(ns)
        at, tiles = 0, []
        for (_, k, m), n in zip(linears, ns):
            words = k * m // 256 * n
            tiles.append(np.frombuffer(blob, "<u2", words, at))
            at += 2 * words
        for (role, k, m), n, stored in zip(linears, ns, tiles):
            suh = np.frombuffer(blob, "<f2", k, at)
            svh = np.frombuffer(blob, "<f2", m, at + 2 * k)
            at += 2 * (k + m)
            pack = codec.pair_major_to_pack(stored, k // 16, m // 16, n)
            inner = codec.tile_weights(pack.reshape(-1, n), n).reshape(k // 16, m // 16, 16, 16).transpose(0, 2, 1, 3)
            dense = codec.weight(pack, suh, svh, n).astype("<f4").reshape(-1)
            samples.append(dense[::PAIR1_STRIDE])
            entries.append({"layer": l, "expert": e, "role": role, "n": n, "inner_sha256": digest(np.ascontiguousarray(inner, "<u2").tobytes()), "absmax": float(np.abs(dense).max())})
        assert at == len(blob), (l, e, at, len(blob))
    assert rates == {24, 26, 32, 48, 50, 64}, rates
    dense = OUT / "pair1-dense.bin"
    dense.write_bytes(np.concatenate(samples).tobytes())
    store(dense)
    dense.unlink()
    (OUT / "pair1.json").write_text(json.dumps({"table": codec.table("pair1-w16-v1")[4], "stride": PAIR1_STRIDE, "matrices": entries}, indent=1, sort_keys=True) + "\n")


def mxfp4_experts(base):
    data = ModelFile(str(base)).read("experts")
    blob = len(data) // (LAYERS * EXPERTS)
    return [{"layer": l, "expert": e, "gu": 39, "d": 39, "bytes": blob,
             "sha256": digest(data[(l * EXPERTS + e) * blob:(l * EXPERTS + e + 1) * blob])}
            for l in range(LAYERS) for e in range(EXPERTS)]


if __name__ == "__main__":
    main()
