import json
import sys


def main(out, layers, experts, traces):
    counts = [[0] * (experts * len(traces)) for _ in range(layers)]
    for rank, trace in enumerate(traces):
        for line in open(trace):
            p = line.split()
            if len(p) < 2:
                continue
            row = counts[int(p[0])]
            for e in p[1:]:
                row[rank * experts + int(e)] += 1
    json.dump({"counts": counts}, open(out, "w"), separators=(",", ":"))


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit("trace_to_hotlist.py <out> <layers> <experts per rank> <trace of rank 0> [<trace of rank 1> ...]")
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
