import json
import sys
from collections import defaultdict


def main(trace, out, layers, experts):
    counts = defaultdict(lambda: [0] * experts)
    for line in open(trace):
        p = line.split()
        if len(p) < 2:
            continue
        for e in p[1:]:
            counts[int(p[0])][int(e)] += 1
    rows = [counts[l] if l in counts else [0] * experts for l in range(layers)]
    json.dump({"counts": rows}, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
