import sys
from collections import Counter, defaultdict

EXPERTS = 384


def load(path):
    per_layer = defaultdict(Counter)
    steps = defaultdict(int)
    for line in open(path):
        parts = line.split()
        if len(parts) < 2:
            continue
        layer = int(parts[0])
        experts = [int(x) for x in parts[1:]]
        per_layer[layer].update(experts)
        steps[layer] += 1
    return per_layer, steps


def report(per_layer, steps):
    print("layer steps picks distinct top16_share top64_share gini")
    shares16, shares64 = [], []
    for layer in sorted(per_layer):
        c = per_layer[layer]
        total = sum(c.values())
        counts = sorted((c.get(e, 0) for e in range(EXPERTS)), reverse=True)
        s16 = sum(counts[:16]) / total
        s64 = sum(counts[:64]) / total
        asc = counts[::-1]
        cum = 0
        for i, v in enumerate(asc, 1):
            cum += i * v
        gini = (2 * cum) / (EXPERTS * total) - (EXPERTS + 1) / EXPERTS
        shares16.append(s16)
        shares64.append(s64)
        print(f"{layer} {steps[layer]} {total} {len(c)} {s16:.3f} {s64:.3f} {gini:.3f}")
    n = len(shares16)
    print(f"mean top16_share {sum(shares16) / n:.3f} top64_share {sum(shares64) / n:.3f} uniform top16 {16 / EXPERTS:.3f} top64 {64 / EXPERTS:.3f}")


def hit_ratio_at(per_layer, k):
    hit = tot = 0
    for c in per_layer.values():
        hot = {e for e, _ in c.most_common(k)}
        total = sum(c.values())
        tot += total
        hit += sum(v for e, v in c.items() if e in hot)
    return hit / tot


if __name__ == "__main__":
    per_layer, steps = load(sys.argv[1])
    report(per_layer, steps)
    for k in (16, 32, 64, 96, 128, 192):
        print(f"in sample hit ratio with the top {k} experts per layer pinned: {hit_ratio_at(per_layer, k):.3f}")
