import sys
from collections import defaultdict


def main(path, skip):
    last = {}
    covered = needed = 0
    new_vs_resident = 0
    per_layer = defaultdict(lambda: [0, 0])
    step = defaultdict(int)
    for line in open(path):
        p = line.split()
        if len(p) < 2:
            continue
        layer = int(p[0])
        picks = set(int(x) for x in p[1:])
        step[layer] += 1
        if step[layer] > skip and layer in last:
            hit = len(picks & last[layer])
            covered += hit
            needed += len(picks)
            per_layer[layer][0] += hit
            per_layer[layer][1] += len(picks)
        last[layer] = picks
    print(f"previous token picks cover {covered / needed:.3f} of the experts a layer needs ({covered} of {needed})")
    for l in sorted(per_layer):
        h, n = per_layer[l]
        print(f"layer {l}: {h / n:.2f}", end="  ")
    print()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
