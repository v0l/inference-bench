import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = "/core/Backup/models/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
PROMPT = "The capital of France is"
GREEDY = 64


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(HUB, trust_remote_code=True)
    ids = tok(PROMPT, add_special_tokens=False)["input_ids"]
    model = AutoModelForCausalLM.from_pretrained(
        HUB,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "88GiB", "cpu": "3GiB"},
        offload_folder="/mnt/data/supw/offload",
        trust_remote_code=True,
    ).eval()
    layers = [(n, m) for n, m in model.named_modules() if n.split(".")[-2:-1] == ["layers"] and n.split(".")[-1].isdigit() and "visual" not in n]
    last_name, last = layers[-1]
    final = {}
    handle = last.register_forward_hook(lambda _m, _a, o: final.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach().float().cpu()))
    rows = []
    with torch.inference_mode():
        o = model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=True)
        handle.remove()
        past = o.past_key_values
        rows.append(o.logits[0, -1].float().cpu())
        stream = final["x"][0, -1].numpy()
        greedy = [int(rows[-1].argmax())]
        for step in range(GREEDY - 1):
            o = model(input_ids=torch.tensor([[greedy[-1]]], device="cuda:0"), past_key_values=past, use_cache=True)
            past = o.past_key_values
            rows.append(o.logits[0, -1].float().cpu())
            greedy.append(int(rows[-1].argmax()))
            print("step", step, flush=True)
    logits = torch.stack(rows)
    assert torch.isfinite(logits).all()
    logits.numpy().astype(np.float32).tofile(out / "real.logits.bin")
    stream.astype(np.float32).tofile(out / "real.final.bin")
    import transformers

    meta = {"tokens": ids, "greedy": greedy, "prompt": PROMPT, "vocab": int(logits.shape[1]), "last_layer": last_name, "torch": torch.__version__, "transformers": transformers.__version__, "checkpoint": "Qwen/Qwen4-35B-A3B bf16"}
    (out / "real.ref.json").write_text(json.dumps(meta) + "\n")
    print("tokens", ids, "greedy", greedy, tok.decode(greedy))


if __name__ == "__main__":
    main(sys.argv[1])
