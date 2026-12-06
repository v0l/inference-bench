import sys
from collections import OrderedDict, defaultdict


def decode_steps(path, top_k):
    per_layer = defaultdict(list)
    for line in open(path):
        p = line.split()
        if len(p) < 2:
            continue
        ids = [int(x) for x in p[1:]]
        if len(ids) <= top_k:
            per_layer[int(p[0])].append(ids)
    return per_layer


def simulate(per_layer, slots, block, warm):
    layers = sorted(per_layer)
    steps = min(len(per_layer[l]) for l in layers)
    lru = OrderedDict()
    miss = needed = 0
    for start in range(0, steps - block + 1, block):
        for l in layers:
            union = set()
            for s in range(start, start + block):
                union.update(per_layer[l][s])
            for e in sorted(union):
                key = (l, e)
                if key in lru:
                    lru.move_to_end(key)
                else:
                    lru[key] = True
                    if len(lru) > slots:
                        lru.popitem(last=False)
                    if start >= warm:
                        miss += 1
                if start >= warm:
                    needed += 1
    rounds = (steps - warm) // block
    return miss, needed, rounds


if __name__ == "__main__":
    path, slots, top_k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    per_layer = decode_steps(path, top_k)
    nl = len(per_layer)
    print(f"{nl} layers, {min(len(v) for v in per_layer.values())} decode steps per layer")
    for block in (1, 2, 3, 4, 5):
        miss, needed, rounds = simulate(per_layer, slots, block, 5)
        per_round = miss / rounds
        print(f"round of {block}: experts needed per layer per round {needed / rounds / nl:.1f}, misses per round {per_round:.0f}, misses per token at 100 percent acceptance {per_round / block:.0f}")
