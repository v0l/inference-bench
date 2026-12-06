import sys
from collections import Counter, OrderedDict


def load(path):
    out = []
    for line in open(path):
        p = line.split()
        if len(p) >= 2:
            out.append((int(p[0]), [int(x) for x in p[1:]]))
    return out


def hot_set(trace, n):
    c = Counter()
    for layer, ids in trace:
        for e in ids:
            c[(layer, e)] += 1
    return {k for k, _ in c.most_common(n)}


def simulate(train, test, slots, reserved):
    hot = hot_set(train, reserved)
    lru = OrderedDict()
    cap = slots - len(hot)
    hits = total = 0
    for layer, ids in test:
        for e in ids:
            total += 1
            key = (layer, e)
            if key in hot:
                hits += 1
                continue
            if key in lru:
                lru.move_to_end(key)
                hits += 1
                continue
            lru[key] = True
            if len(lru) > cap:
                lru.popitem(last=False)
    return hits / total


if __name__ == "__main__":
    trace = load(sys.argv[1])
    slots = int(sys.argv[2])
    half = len(trace) // 2
    train, test = trace[:half], trace[half:]
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        r = int(slots * frac)
        print(f"reserved {frac:.2f} ({r} of {slots} slots): held out hit ratio {simulate(train, test, slots, r):.3f}")
