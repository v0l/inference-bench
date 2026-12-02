# M1 Pro: MSL GEMV for ggml and bf16 weights

Measured with the Mac harness `crates/kir/tests/mac/gemv_exact.swift <kernel dir> <fixture dir> bench` on the M1 Pro (16 GB, `ssh mac`), 100 dispatches in one command buffer, GPU time from the command buffer. The Mac was not quiet (load average 14 to 19 from other jobs), so read the columns as relative. The numerics gate is unchanged: every linear, norm then gemv and norm gemv swiglu check for bf16, Q8_0, Q4_K and Q6_K stays within 5e-6 relative of the f64 CPU product.

Bandwidth ceiling: the largest bf16 case (18944 x 3584, 136 MB of weights) reads 167 to 172 GB/s of weights in this harness, so that is the practical ceiling here (the chip's nominal figure is 200 GB/s).

## Before and after, GB/s of weights, 7B shapes

Shapes are 4608x3584, 18944x3584, 3584x18944. The WGSL column is the `linear_sg` packed word kernel from #1375.

| Format | Before (per element decode) | After (packed words) | WGSL `linear_sg` |
|---|---|---|---|
| bf16 | 121 / 167 / 150 | unchanged | 122 / 178 / 172 |
| Q8_0 | 141 / 142 / 117 | unchanged | none |
| Q4_K | 20 / 21 / 21 | 60 / 58 / 55 | 95 / 80 / 82 |
| Q6_K | 83 / 84 / 85 | 93 / 88 / 88 | 125 / 116 / 121 |

What changed: `dot8_q4_k` and `dot8_q6_k` in `ggml::msl_decoder` read a lane's 8 elements as one `uint2` of packed bytes, apply the sub-block scale and min once per lane (Q4_K: `d * sc * sum(q x) - dmin * m * sum(x)`), and read the Q4_K scale bytes as three `uint` words. Q5_K and Q8_0 keep the element decoders.

## Rows per simdgroup

Same kernels with `ROWS` set to 1, 2 and 4 (GB/s on the three shapes, packed decoders):

| Format | 1 row | 2 rows (default) | 4 rows |
|---|---|---|---|
| bf16 | 149 / 169 / 164 | 136 / 172 / 159 | 117 / 159 / 142 |
| Q4_K | 55 / 56 / 54 | 55 / 53 / 50 | 45 / 46 / 43 |
| Q6_K | 101 / 96 / 97 | 93 / 93 / 89 | 71 / 81 / 75 |
| Q8_0 | 139 / 136 / 134 | 148 / 143 / 130 | 111 / 118 / 107 |

4 rows is worse everywhere. 1 row beats 2 for Q4_K (about 3%) and Q6_K (about 8%) but loses on Q8_0 on the small shape; it is not changed here because the table sets the row count per weight format, not per quant, and Q4_K is under the 5 percent bar.

## Left

Q4_K is at 55 to 60 GB/s against WGSL 80 to 95 and Q6_K at 88 to 93 against 116 to 125. A lane still issues one 8 byte quant load per 8 elements plus the scale words per block; a lane reading 16 contiguous quant bytes (`uint4`) is the next thing to try.
