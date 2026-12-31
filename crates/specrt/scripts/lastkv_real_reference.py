import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import tiny_lastkv as shared

REPO = "ZefanCai/LastKV-Qwen4-Preview"
PREFIX = "model.language_model."
TABLE = ".ple_embedding.ngram_embedding.shard_"
PROMPT = 6000
NEEDLE = 1500
GREEDY = 48


def prompt_ids(tok):
    filler = tok("The harbour was quiet that morning and the boats had not yet left for the day. ", add_special_tokens=False)["input_ids"]
    fact = tok(" Note for later: the secret colour of the lighthouse door is turquoise. ", add_special_tokens=False)["input_ids"]
    ask = tok("\n\nQuestion: what is the secret colour of the lighthouse door?\nAnswer: The secret colour of the lighthouse door is", add_special_tokens=False)["input_ids"]
    head = (filler * (NEEDLE // len(filler) + 1))[:NEEDLE]
    rest = PROMPT - NEEDLE - len(fact) - len(ask)
    return head + fact + (filler * (rest // len(filler) + 1))[:rest] + ask


class TableRows(torch.nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.parts = parts
        self.weight = torch.nn.Parameter(torch.empty(0, device="cuda"), requires_grad=False)
        self.starts = np.cumsum([0] + [p.get_shape()[0] for p in parts])

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        where = np.searchsorted(self.starts, flat, side="right") - 1
        rows = [self.parts[p][int(i - self.starts[p]) : int(i - self.starts[p]) + 1] for i, p in zip(flat, where)]
        return torch.cat(rows).view(*ids.shape, -1).to("cuda")


def load(root):
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel

    cfg = AutoConfig.from_pretrained(root).text_config
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4ExpTextModel(cfg).eval()
        head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    model.rotary_emb = type(model.rotary_emb)(cfg)
    where = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    tables = {}
    for file in sorted(set(where.values())):
        shard = safe_open(root / file, "pt", device="cpu")
        for name in shard.keys():
            if TABLE in name:
                layer, part = name.split(TABLE)
                tables.setdefault(layer.removeprefix(PREFIX), {})[int(part.split(".")[0])] = shard.get_slice(name)
                continue
            if name == "lm_head.weight":
                head.weight = torch.nn.Parameter(shard.get_tensor(name).to("cuda"), requires_grad=False)
                continue
            if not name.startswith(PREFIX):
                continue
            path, leaf = name.removeprefix(PREFIX).rsplit(".", 1)
            owner = model.get_submodule(path)
            value = shard.get_tensor(name).to("cuda")
            if leaf in owner._buffers:
                owner._buffers[leaf] = value
            else:
                setattr(owner, leaf, torch.nn.Parameter(value, requires_grad=False))
        print("loaded", file, round(torch.cuda.memory_allocated() / 1e9, 1), "GB", flush=True)
    for path, parts in tables.items():
        model.get_submodule(path + ".ple_embedding").ngram_embedding = TableRows([parts[i] for i in range(len(parts))])
    missing = [n for n, p in model.named_parameters() if p.is_meta]
    assert not missing, missing[:5]
    for path, owner in model.named_modules():
        for name, value in owner._buffers.items():
            if value is not None and value.is_meta:
                raise SystemExit(f"{path}.{name} is not in the checkpoint")
            if value is not None:
                owner._buffers[name] = value.to("cuda")
    return cfg, model, head


def main(out):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(snapshot_download(REPO, local_files_only=True))
    ids = prompt_ids(AutoTokenizer.from_pretrained(root))
    cfg, model, head = load(root)
    settings = json.loads((root / "config.json").read_text())["text_config"]
    exact = shared.attend
    shared.attend = lambda *a: exact(*[x.float() if torch.is_tensor(x) and x.is_floating_point() else {k: v.float() for k, v in x.items()} if isinstance(x, dict) else x for x in a])
    shared.share_kv(model, shared.load_adapters(root / settings["lastkv_alphas_path"], "cuda"), settings)
    stock_out = torch.nn.Linear.forward
    torch.nn.Linear.forward = lambda self, x: F.linear(x.to(self.weight.dtype), self.weight, self.bias)
    rows, greedy, cache = [], [], None
    with torch.inference_mode():
        for start in range(0, len(ids), settings["lastkv_chunk_size"]):
            chunk = torch.tensor([ids[start : start + settings["lastkv_chunk_size"]]], device="cuda")
            state = model(input_ids=chunk, past_key_values=cache, use_cache=True)
            cache = state.past_key_values
            print("prefilled", start + chunk.shape[1], flush=True)
        while True:
            row = head(state.last_hidden_state[0, -1]).float()
            assert torch.isfinite(row).all()
            rows.append(row.cpu())
            greedy.append(int(row.argmax()))
            if len(greedy) == GREEDY:
                break
            state = model(input_ids=torch.tensor([[greedy[-1]]], device="cuda"), past_key_values=cache, use_cache=True)
    torch.nn.Linear.forward = stock_out
    torch.stack(rows).numpy().astype(np.float32).tofile(out / "lastkv.logits.bin")
    (out / "lastkv.json").write_text(json.dumps({"tokens": ids, "greedy": greedy, "vocab": cfg.vocab_size, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}) + "\n")
    print("greedy", greedy, repr(AutoTokenizer.from_pretrained(root).decode(greedy)))


if __name__ == "__main__":
    main(sys.argv[1])
