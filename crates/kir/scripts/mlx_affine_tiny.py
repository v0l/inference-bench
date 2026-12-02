import json
import os
import sys

import mlx.core as mx
import numpy as np

N = 24
K = 128
CASES = [(3, 32), (3, 64), (4, 32), (4, 64), (6, 32), (6, 64)]


def unpack(words, bits, k):
    raw = np.frombuffer(words.tobytes(), dtype=np.uint8).reshape(words.shape[0], -1)
    stream = np.unpackbits(raw, axis=1, bitorder="little")[:, : k * bits].reshape(words.shape[0], k, bits)
    return (stream * (1 << np.arange(bits))).sum(axis=2).astype(np.float32)


def main(out):
    rng = np.random.default_rng(1377)
    x = rng.uniform(-2, 2, size=K).astype(np.float32)
    open(f"{out}/x.f32", "wb").write(x.tobytes())
    meta = []
    for bits, group in CASES:
        w = mx.array(rng.normal(size=(N, K)).astype(np.float32)).astype(mx.float16)
        wq, scales, biases = mx.quantize(w, group_size=group, bits=bits)
        words = np.array(wq)
        s = np.array(scales)
        b = np.array(biases)
        q = unpack(words, bits, K)
        dq = s.astype(np.float32).repeat(group, axis=1) * q + b.astype(np.float32).repeat(group, axis=1)
        mlx_dq = np.array(mx.dequantize(wq, scales, biases, group_size=group, bits=bits)).astype(np.float32)
        assert np.allclose(dq, mlx_dq, atol=2e-2), (bits, group, np.abs(dq - mlx_dq).max())
        y = (dq.astype(np.float64) @ x.astype(np.float64)).astype("<f4")
        tag = f"b{bits}_g{group}"
        os.makedirs(f"{out}/{tag}", exist_ok=True)
        open(f"{out}/{tag}/weight.bin", "wb").write(words.tobytes())
        open(f"{out}/{tag}/scales.bin", "wb").write(s.astype("<f2").tobytes())
        open(f"{out}/{tag}/biases.bin", "wb").write(b.astype("<f2").tobytes())
        open(f"{out}/{tag}/dequant.f32", "wb").write(dq.astype("<f4").tobytes())
        open(f"{out}/{tag}/y.f32", "wb").write(y.tobytes())
        meta.append({"bits": bits, "group": group, "tag": tag})
    json.dump({"n": N, "k": K, "scale": "f16", "cases": meta}, open(f"{out}/meta.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1])
