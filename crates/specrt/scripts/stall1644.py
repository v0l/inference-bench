import json
import sys


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, round(p * (len(v) - 1)))] if v else float("nan")


r = json.load(open(sys.argv[1]))
rows = r["per_request"]
ttft = [x["ttft_secs"] for x in rows]
tok = [x["decode_tok_s"] for x in rows if x["completion_tokens"] > 8]
rate = r.get("tokens_per_sec", [])
busy = rate[10:-10] if len(rate) > 30 else rate
out = {
    "arm": sys.argv[2],
    "ok": len(rows),
    "failed": r["failed"],
    "prompt_p50": pct([x["prompt_tokens"] for x in rows], 0.5),
    "itl_p50": r["itl_p50"],
    "itl_p95": r["itl_p95"],
    "itl_p99": r["itl_p99"],
    "itl_max": r["itl_max"],
    "itl_time_p50": r.get("itl_time_p50"),
    "itl_time_p95": r.get("itl_time_p95"),
    "itl_time_p99": r.get("itl_time_p99"),
    "step_gap_p50": r.get("step_gap_p50"),
    "step_gap_p95": r.get("step_gap_p95"),
    "step_gap_p99": r.get("step_gap_p99"),
    "stall_max": r.get("stalled_secs"),
    "ttft_p50": r["ttft_p50"],
    "ttft_p95": r["ttft_p95"],
    "ttft_fresh_p50": pct([x["ttft_secs"] for x in rows if x.get("fresh")], 0.5),
    "ttft_fresh_p95": pct([x["ttft_secs"] for x in rows if x.get("fresh")], 0.95),
    "decode_tok_s_p50": pct(tok, 0.5),
    "gen_tok_s_mean": sum(busy) / len(busy) if busy else 0,
    "gen_tok_s_p5": pct(busy, 0.05),
    "zero_secs": sum(1 for x in busy if x == 0),
    "wall": r["wall_secs"],
}
if len(sys.argv) > 3:
    steps = []
    for line in open(sys.argv[3]):
        try:
            f = json.loads(line).get("fields", {})
        except ValueError:
            continue
        if f.get("message") == "step":
            steps.append(f)
    if steps:
        pre = [s for s in steps if s.get("prefill_tokens", 0) > 0]
        out["steps"] = len(steps)
        out["prefill_steps"] = len(pre)
        out["prefill_chunk_p50"] = pct([s["prefill_tokens"] for s in pre], 0.5)
        out["prefill_chunk_max"] = max((s["prefill_tokens"] for s in pre), default=0)
        out["prefill_step_ms_p50"] = pct([s["step_ms"] for s in pre], 0.5)
        out["prefill_step_ms_max"] = max((s["step_ms"] for s in pre), default=0)
        out["prefill_steps_without_decode"] = sum(1 for s in pre if s.get("rows", 0) == 0)
        mixed = [s for s in steps if s.get("prefill_tokens", 0) > 0 and s.get("rows", 0) > 1]
        out["mixed_steps"] = len(mixed)
        out["mixed_step_ms_p50"] = pct([s["step_ms"] for s in mixed], 0.5)
        out["mixed_step_ms_max"] = max((s["step_ms"] for s in mixed), default=0)
        out["fused_steps"] = sum(1 for s in steps if s.get("fused"))
        dec = [s["step_ms"] for s in steps if s.get("prefill_tokens", 0) == 0 and s.get("rows", 0) > 1]
        out["mixed_over_plain"] = (out["mixed_step_ms_p50"] - pct(dec, 0.5)) if mixed and dec else None
        out["decode_step_ms_p50"] = pct([s["step_ms"] for s in steps if s.get("prefill_tokens", 0) == 0 and s.get("rows", 0) > 0], 0.5)
print(json.dumps(out))
