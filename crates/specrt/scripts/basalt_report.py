import glob
import json
import os
import statistics
import sys

TOKENIZER = os.environ.get(
    "TOKENIZER_JSON",
    "/core/Backup/models/huggingface/hub/models--QUASAR-QAT--Qwen3.8-27B-QUASAR-NVFP4/snapshots/4a22293aa6d1026844bc93a8727f1837e48acd89/tokenizer.json",
)


def load(out):
    runs = {}
    for path in sorted(glob.glob(os.path.join(out, "*.r[0-9]*.json"))):
        if path.endswith(".meta.json"):
            continue
        tag = os.path.basename(path)[: -len(".json")]
        config, _, rnd = tag.rpartition(".r")
        meta_path = os.path.join(out, tag + ".meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        runs.setdefault(config, []).append({"round": int(rnd), "data": json.load(open(path)), "meta": meta})
    return runs


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"mean": statistics.mean(values), "min": min(values), "max": max(values), "range_pct": (max(values) - min(values)) / statistics.mean(values) * 100 if len(values) > 1 else 0.0, "n": len(values)}


def fmt(s):
    if s is None:
        return "n/a"
    return f"{s['mean']:.1f} ({s['min']:.1f} to {s['max']:.1f}, n={s['n']})"


def common_prefix_tokens(a, b):
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(TOKENIZER)
        ia, ib = tok.encode(a, add_special_tokens=False).ids, tok.encode(b, add_special_tokens=False).ids
    except Exception:
        ia, ib = list(a), list(b)
    n = 0
    for x, y in zip(ia, ib):
        if x != y:
            break
        n += 1
    return n


def main(out):
    runs = load(out)
    configs = sorted(runs)
    lines = ["| config | " + " | ".join(["conv decode", "struct decode", "prose decode"]) + " |", "|---|---|---|---|"]
    for c in configs:
        cells = [fmt(spread([r["data"]["decode"][f]["decode_tok_s"] for r in runs[c]])) for f in ("conv", "struct", "prose")]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    depths = sorted({int(d) for c in configs for r in runs[c] for d in r["data"]["prefill"]})
    lines += ["", "| config | " + " | ".join(f"prefill {d} tok/s" for d in depths) + " | " + " | ".join(f"warm ttft {d} s" for d in depths) + " |", "|---" * (1 + 2 * len(depths)) + "|"]
    for c in configs:
        cold = [fmt(spread([r["data"]["prefill"].get(str(d), {}).get("prefill_tok_s") for r in runs[c]])) for d in depths]
        warm = [fmt(spread([r["data"]["prefill"].get(str(d), {}).get("warm_ttft_s") for r in runs[c]])) for d in depths]
        lines.append(f"| {c} | " + " | ".join(cold + warm) + " |")
    lines += ["", "| config | load s | peak process VRAM MiB | prompt tokens at 512, 4096 |", "|---|---|---|---|"]
    for c in configs:
        load_s = spread([r["meta"].get("load_s") for r in runs[c]])
        peak = spread([r["meta"].get("peak_process_vram_mib") for r in runs[c]])
        tokens = ", ".join(str(runs[c][0]["data"]["prefill"][str(d)]["prompt_tokens"]) for d in depths if str(d) in runs[c][0]["data"]["prefill"])
        lines.append(f"| {c} | {fmt(load_s)} | {fmt(peak)} | {tokens} |")
    lines += ["", "| pair | fixture | first diverging token (common prefix tokens of the greedy reply), per round |", "|---|---|---|"]
    pairs = [("basalt-spec", "ours-mtp"), ("basalt-plain", "ours-plain"), ("basalt-spec", "basalt-plain"), ("ours-mtp", "ours-plain")]
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        for f in ("conv", "struct", "prose"):
            ns = []
            for ra in runs[a]:
                for rb in runs[b]:
                    if ra["round"] == rb["round"]:
                        ns.append(common_prefix_tokens(ra["data"]["decode"][f]["text"], rb["data"]["decode"][f]["text"]))
            lines.append(f"| {a} vs {b} | {f} | {ns} |")
    lines += ["", "| config | fixture | completion tokens per round |", "|---|---|---|"]
    for c in configs:
        for f in ("conv", "struct", "prose"):
            lines.append(f"| {c} | {f} | {[r['data']['decode'][f]['completion_tokens'] for r in runs[c]]} |")
    text = "\n".join(lines) + "\n"
    open(os.path.join(out, "report.md"), "w").write(text)
    print(text)


main(sys.argv[1])
