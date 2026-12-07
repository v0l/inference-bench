import json
import statistics
import sys

ref = json.load(open(sys.argv[1]))["records"]
engines = {name: json.load(open(path))["rows"] for name, path in (a.split("=") for a in sys.argv[2:])}


def norm(lp):
    return -lp if lp > 0 else lp


print("Against the recorded vLLM run (a different checkpoint):")
print()
print("| engine | positions | top-1 equals the forced token | mean target logprob minus vLLM | mean absolute difference |")
print("|---|---|---|---|---|")
for name, rows in engines.items():
    n = top1 = 0
    diffs = []
    for rec, row in zip(ref, rows):
        for step, (lp_ref, s) in enumerate(zip(rec["logprobs"], row["steps"])):
            target = rec["greedy"][step]
            n += 1
            top1 += s["argmax"] == target
            ref_lp = lp_ref.get(str(target))
            if ref_lp is not None:
                diffs.append(norm(s["target_lp"]) - ref_lp)
    print(f"| {name} | {n} | {top1} ({top1 / n * 100:.1f} percent) | {statistics.mean(diffs):+.4f} | {statistics.mean(abs(d) for d in diffs):.4f} |")

names = list(engines)
if len(names) == 2:
    a, b = names
    n = same = 0
    diffs = []
    for ra, rb in zip(engines[a], engines[b]):
        for sa, sb in zip(ra["steps"], rb["steps"]):
            n += 1
            same += sa["argmax"] == sb["argmax"]
            diffs.append(norm(sa["target_lp"]) - norm(sb["target_lp"]))
    print()
    print("The two engines against each other (the same QUASAR weights, the same forced tokens):")
    print()
    print("| pair | positions | same top-1 | mean target logprob difference | mean absolute difference |")
    print("|---|---|---|---|---|")
    print(f"| {a} minus {b} | {n} | {same} ({same / n * 100:.1f} percent) | {statistics.mean(diffs):+.4f} | {statistics.mean(abs(d) for d in diffs):.4f} |")
