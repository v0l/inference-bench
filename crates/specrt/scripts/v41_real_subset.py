import json
import os
import re
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

REPO = os.environ.get("V41_REPO", "deepseek-ai/DeepSeek-V4.1-Flash")
SOURCE_LAYER = 20
AS_LAYER = 3
SMALL_SHARDS = {2: None, 43: None, 3: None, 4: None, 5: None, 23: (SOURCE_LAYER, AS_LAYER)}
ENGRAM_SHARD = 47
GATE = ("ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl")
EXPERT = re.compile(r"layers\.\d+\.ffn\.experts\.(\d+)\.")


def snapshot():
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + REPO.replace("/", "--")) / "snapshots"
    return next(base.iterdir())


def shard(snap, n):
    return snap / f"model-{n:05d}-of-00048.safetensors"


def engram_source(snap):
    own = shard(snap, ENGRAM_SHARD)
    if own.exists():
        return own
    other = Path.home() / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots"
    return shard(next(other.iterdir()), ENGRAM_SHARD)


def slim(src, dst, experts, move):
    tensors = {}
    with safe_open(str(src), "pt") as f:
        for name in f.keys():
            if re.match(r"vision|aligner|mtp", name):
                continue
            m = EXPERT.match(name)
            if m and int(m.group(1)) >= experts:
                continue
            t = f.get_tensor(name)
            if name.endswith(GATE):
                t = t[:experts].contiguous()
            if move:
                name = name.replace(f"layers.{move[0]}.", f"layers.{move[1]}.")
            tensors[name] = t
    save_file(tensors, str(dst))
    return list(tensors)


def build(out, experts):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    snap = snapshot()
    raw = json.loads((snap / "config.json").read_text())
    c = raw["text_config"]
    c["num_hidden_layers"] = 4
    c["compress_ratios"] = [0, 0, 2, 1]
    c["kv_source_layer_ids"] = [2, 3]
    c["index_source_layer_ids"] = [2, 3]
    c["candidate_source_layer_id"] = 3
    c["engram_layer_ids"] = [1]
    c["engram_num_embeddings"] = [c["engram_num_embeddings"][0]]
    c["num_nextn_predict_layers"] = 0
    c["n_routed_experts"] = experts
    (out / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
    (out / "tokenizer.json").write_bytes((snap / "tokenizer.json").read_bytes())
    weight_map = {}
    for n, move in SMALL_SHARDS.items():
        file = f"slim-{n:05d}.safetensors"
        for name in slim(shard(snap, n), out / file, experts, move):
            weight_map[name] = file
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    link = out / shard(snap, ENGRAM_SHARD).name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.realpath(engram_source(snap)))
    for name, file in index.items():
        if file == link.name:
            weight_map[name] = file
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    print(out, len(weight_map), "tensors,", experts, "experts per layer")


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64)
