import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
SOURCE_LAYER = 20
AS_LAYER = 3
KEEP = {2: "embed", 43: "head", 3: "layers 0", 4: "layers 1", 5: "layers 2", 47: "engram of layer 1", 23: "layers 20"}


def snapshot():
    base = Path.home() / ".cache/huggingface/hub" / ("models--" + REPO.replace("/", "--")) / "snapshots"
    return next(base.iterdir())


def shard(snap, n):
    return snap / f"model-{n:05d}-of-00048.safetensors"


def rename_shard(src, dst, old, new):
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        meta = header.pop("__metadata__", None)
        renamed = {k.replace(f"layers.{old}.", f"layers.{new}."): v for k, v in header.items()}
        if meta is not None:
            renamed["__metadata__"] = meta
        raw = json.dumps(renamed, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with open(dst, "wb") as out:
            out.write(struct.pack("<Q", len(raw)))
            out.write(raw)
            shutil.copyfileobj(f, out, 1 << 24)


def build(out):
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
    (out / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
    shutil.copy(snap / "tokenizer.json", out / "tokenizer.json")
    names = {}
    for n in (2, 43, 3, 4, 5, 47):
        link = out / shard(snap, n).name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(os.path.realpath(shard(snap, n)))
        names[link.name] = link
    moved = out / "model-layer3.safetensors"
    rename_shard(shard(snap, 23), moved, SOURCE_LAYER, AS_LAYER)
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    weight_map = {}
    keep = set(names) | {moved.name}
    for name, file in index.items():
        if file in names and not re.match(r"vision|aligner|mtp", name):
            weight_map[name] = file
    for name, file in index.items():
        if file == shard(snap, 23).name and name.startswith(f"layers.{SOURCE_LAYER}."):
            weight_map[name.replace(f"layers.{SOURCE_LAYER}.", f"layers.{AS_LAYER}.")] = moved.name
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    print(out, len(weight_map), "tensors in", len(keep), "shards")


if __name__ == "__main__":
    build(sys.argv[1])
