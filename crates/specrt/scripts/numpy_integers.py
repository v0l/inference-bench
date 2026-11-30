import json
import sys

import numpy as np

cases = []
for seed, vocab, count in ((20014, 299, 3), (40028, 300, 3), (10007 * 2, 92620, 3), (10007 * 32, 92620, 3), (0, 7, 3), (123456789012345, 1, 5), (2**40 + 17, 120818, 4)):
    half = max(1, np.iinfo(np.int64).max // vocab // 2)
    draws = np.random.default_rng(seed).integers(0, half, size=count, dtype=np.int64).tolist()
    cases.append({"seed": seed, "high": half, "draws": draws, "numpy": np.__version__})
json.dump(cases, open(sys.argv[1], "w"), indent=1)
