import glob
import os
import re
import statistics
import sys

out = sys.argv[1]
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 6.5


def quiet(path):
    m = re.search(r"load averages: ([\d.]+) ([\d.]+)", open(path).read())
    return m is not None and float(m[1]) <= limit and float(m[2]) <= limit


gated = os.path.exists(out + "/gated")
valid = {}
for f in glob.glob(out + "/*.load.txt"):
    phase, rnd, _ = os.path.basename(f).split(".", 2)
    valid[(phase, rnd)] = gated or quiet(f)

cells = {}
for f in glob.glob(out + "/*.txt"):
    base = os.path.basename(f)
    if ".load." in base:
        continue
    phase, rnd, rest = base.split(".", 2)
    model, side, _ = rest.rsplit(".", 2)
    for m in re.finditer(r"prompt=(\d+) prefill=([\d.]+) tok/s decode=([\d.]+) tok/s .*encode=(\d+) us", open(f).read()):
        cells.setdefault((phase, model, int(m[1])), {}).setdefault(rnd, {})[side] = (float(m[3]), float(m[4]))

print("round load (1 min, 5 min at round start), valid when both are at most", limit)
for (phase, rnd), ok in sorted(valid.items()):
    print(f"  {phase}.{rnd}: {'valid' if ok else 'VOID'}")
print(f"{'phase':8} {'model':34} {'ctx':>5} {'A tok/s':>8} {'B tok/s':>8} {'B/A':>6} {'spread':>7} {'rounds':>6} {'A enc us':>9} {'B enc us':>9}")
for (phase, model, p), rounds in sorted(cells.items()):
    use = [d for r, d in rounds.items() if valid.get((phase, r)) and "A" in d and "B" in d]
    if not use:
        continue
    ratios = [d["B"][0] / d["A"][0] for d in use]
    print(
        f"{phase:8} {model:34} {p:5d} {statistics.median(d['A'][0] for d in use):8.1f} {statistics.median(d['B'][0] for d in use):8.1f} "
        f"{statistics.median(ratios):6.3f} {max(ratios) - min(ratios):7.3f} {len(use):6d} {statistics.median(d['A'][1] for d in use):9.0f} {statistics.median(d['B'][1] for d in use):9.0f}"
    )
