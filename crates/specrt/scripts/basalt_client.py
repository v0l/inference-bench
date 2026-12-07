import argparse
import json
import statistics
import time
import urllib.request

FIXTURES = {
    "conv": ("Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.", 1200),
    "struct": (
        'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), '
        '"category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). '
        "Start with [ end with ].",
        2048,
    ),
    "prose": ("Write an essay on the Odyssey.", 1200),
}
WORDS = ["the", "quick", "brown", "fox", "jumps", "over", "a", "lazy", "dog", "while", "rain", "falls", "on", "quiet", "stone", "streets"]


def filler(words, nonce):
    return " ".join(WORDS[(i * 7 + i // 16 + nonce) % len(WORDS)] for i in range(words))


def chat(base, model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    t0 = time.perf_counter()
    first = None
    text = []
    usage = {}
    with urllib.request.urlopen(req, timeout=1200) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta", {})
                piece = delta.get("content") or ""
                if piece or delta.get("reasoning") or delta.get("reasoning_content"):
                    if first is None:
                        first = time.perf_counter()
                    text.append(piece)
    end = time.perf_counter()
    first = first or end
    pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": first - t0,
        "decode_s": end - first,
        "decode_tok_s": (ct - 1) / (end - first) if ct > 1 and end > first else None,
        "prefill_tok_s": pt / (first - t0) if first > t0 else None,
        "text": "".join(text),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depths", default="512,4096,32768")
    ap.add_argument("--fixtures", default="conv,struct,prose")
    a = ap.parse_args()
    nonce = int(time.time()) % 100000
    chat(a.base, a.model, "Say hello.", 16)
    result = {"label": a.label, "decode": {}, "prefill": {}}
    for name in a.fixtures.split(","):
        prompt, cap = FIXTURES[name]
        r = chat(a.base, a.model, prompt, cap)
        result["decode"][name] = r
        print(a.label, name, r["completion_tokens"], r["decode_tok_s"], flush=True)
    for depth in [int(x) for x in a.depths.split(",")]:
        nonce += 1
        words = max(1, int((depth - 40) / 1.0))
        prompt = f"[{nonce}] Summarise the following text in one sentence.\n\n{filler(words, nonce % 5)}"
        r = chat(a.base, a.model, prompt, 1)
        warm = chat(a.base, a.model, prompt, 1)
        r.pop("text")
        r["warm_ttft_s"] = warm["ttft_s"]
        r["warm_prompt_tokens"] = warm["prompt_tokens"]
        result["prefill"][str(depth)] = r
        print(a.label, "prefill", depth, r["prompt_tokens"], r["ttft_s"], r["prefill_tok_s"], "warm", r["warm_ttft_s"], flush=True)
    json.dump(result, open(a.out, "w"), indent=1)


main()
