import sys
from collections import OrderedDict


def main(path, slots, warm):
    lru = OrderedDict()
    last = {}
    steps = {}
    miss = guessed = hits = total = 0
    for line in open(path):
        p = line.split()
        if len(p) < 2:
            continue
        layer = int(p[0])
        picks = [int(x) for x in p[1:]]
        steps[layer] = steps.get(layer, 0) + 1
        for e in picks:
            key = (layer, e)
            counted = steps[layer] > warm
            if key in lru:
                lru.move_to_end(key)
                if counted:
                    hits += 1
                    total += 1
            else:
                lru[key] = True
                if len(lru) > slots:
                    lru.popitem(last=False)
                if counted:
                    total += 1
                    miss += 1
                    if e in last.get(layer, set()):
                        guessed += 1
        last[layer] = set(picks)
    print(f"slots {slots}: hit ratio {hits / total:.3f}, misses {miss}, misses that were in the previous token's picks {guessed}")


if __name__ == "__main__":
    for s in sys.argv[3:]:
        main(sys.argv[1], int(s), int(sys.argv[2]))
