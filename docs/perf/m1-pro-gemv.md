# M1 Pro: MSL GEMV for ggml and bf16 weights

Measured with the Mac harness `crates/kir/tests/mac/gemv_exact.swift <kernel dir> <fixture dir> bench` on the M1 Pro (16 GB, `ssh mac`), 100 dispatches in one command buffer, GPU time from the command buffer. Every row below is an alternating paired run (original kernel, new kernel, original, new, ...), three rounds, the number shown is the median of the three. Mac load average (1 minute, `uptime`) is recorded per table. The numerics gate is unchanged and green: every linear, norm then gemv and norm gemv swiglu check for bf16, Q8_0, Q4_K and Q6_K stays within 5e-6 relative of the f64 CPU product, with and without the `FORMAT` constant.

Bandwidth ceiling: the largest bf16 case (18944 x 3584, 136 MB of weights) reads 167 to 173 GB/s of weights in this harness, so that is the practical ceiling here (the chip's nominal figure is 200 GB/s). It is measured by running the bf16 kernel 100 times back to back over that 136 MB matrix and dividing bytes by GPU time.

## Before and after, GB/s of weights, 7B shapes

Shapes are 4608x3584, 18944x3584, 3584x18944. Before is the per element decode of #1375 (commit de06e0dc). After is the head of #1809. The WGSL column is the `linear_sg` packed word kernel from #1375.

Final paired run, Mac load average 3.6 (final rounds at 3.4 to 3.7):

| Format | Before | After | WGSL `linear_sg` |
|---|---|---|---|
| bf16 | 138 / 168 / 153 | 148 / 168 / 163 (unchanged kernel, run noise) | 122 / 178 / 172 |
| Q8_0 | 141 / 142 / 121 | 138 / 136 / 132 (unchanged kernel, run noise) | none |
| Q4_K | 20 / 21 / 21 | 114 / 117 / 99 | 95 / 80 / 82 |
| Q6_K | 83 / 86 / 83 | 124 / 124 / 108 | 125 / 116 / 121 |

Q4_K is now above the WGSL packed kernel on all three shapes, and Q6_K is at it on two and 10 percent under on 3584x18944.

## What each step did

Each step was kept only at 5 percent or better in the paired run, with the numerics gate green. GB/s on the three shapes, alternating, load 3 to 5 for the later steps and 14 to 29 for the first two (the Mac was busy then):

| Step | Q4_K | Q6_K | Kept |
|---|---|---|---|
| per element decode (before) | 20 / 21 / 21 | 83 / 86 / 83 | |
| one packed `uint2` per lane, scale and min once per lane, scale bytes as `uint` words | 60 / 58 / 55 | 93 / 88 / 88 | yes (load 14 to 19) |
| nibbles through `uchar4` masks and `dot` | 64 / 64 / 62 | 106 / 104 / 101 | yes, +8 to +16 percent |
| 16 byte `uint4` quant load per lane, 4 lanes per 64 elements, 4 super blocks in flight per simdgroup | 114 / 117 / 99 | | yes, +60 to +80 percent |
| same for Q6_K: `ql` low and high halves and `qh` as three `uint4` loads, 8 super blocks in flight | | 124 / 124 / 108 | yes, +7 to +25 percent |
| 8 byte load variant of the wide Q4_K (two `uint2` per lane) | 75 / 74 / 66 | | no, kept the `uint4` form |
| Q4_K with the scale and quant reads hoisted into helpers | 82 / 68 / 56 | | no, worse and uneven |
| `noinline` helper for the wide Q4_K | 29 / 28 / 27 | | no |
| Q6_K quant words loaded for both rows ahead of the x gather | | 84 / 75 / 63 | no |

## Format constant

The wide paths cost the Q8_0 and bf16 kernels when they live in the same function (Q8_0 fell to 70 to 90 GB/s from register pressure), so the emitted kernel reads a `FORMAT` function constant (index 3, optional). A pipeline that sets it to 0 (Q4_K) or 2 (Q6_K) compiles only the wide path for that format; one that leaves it undefined compiles the generic loop and stays correct for every code in the row table. Q5_K, Q8_0, f16 and mixed row tables use the generic loop. The kernel source does not depend on the shape, as before.

## Rows per simdgroup

Packed decoders before the wide step, `ROWS` set to 1, 2 and 4 (GB/s on the three shapes):

| Format | 1 row | 2 rows (default) | 4 rows |
|---|---|---|---|
| bf16 | 149 / 169 / 164 | 136 / 172 / 159 | 117 / 159 / 142 |
| Q4_K | 55 / 56 / 54 | 55 / 53 / 50 | 45 / 46 / 43 |
| Q6_K | 101 / 96 / 97 | 93 / 93 / 89 | 71 / 81 / 75 |
| Q8_0 | 139 / 136 / 134 | 148 / 143 / 130 | 111 / 118 / 107 |

With the vector dot decoders, 1 row against 2 (Q4_K 61 / 60 / 59 against 64 / 64 / 62, Q6_K 114 / 109 / 102 against 106 / 104 / 101, Q8_0 within 1 percent): the largest difference is Q6_K at 5 to 8 percent and Q4_K is slower, so the row count stays 2. 4 rows is worse everywhere.

## Left

Q6_K on 3584x18944 is 108 GB/s against WGSL 121. The wide Q6_K path holds 64 gathered x values per lane; fewer in flight, or a layout where a lane owns a full 32 element column of one segment, is the next thing to try.

## Engine: FORMAT constant set by the Metal backend

`wgsl::packed_gemv_format` reads the row table and returns the Q4_K (0) or Q6_K (2) code when every row has it; any other or mixed table leaves `FORMAT` unset. `dense.rs` passes it in `GemvKey::format` and `msl_gemv` sets function constant 3. The pipeline name carries the format, so generic and wide pipelines do not collide.

Correctness (Mac, `cargo test --release --features metal --test suite metal_gemm:: metal_runtime::`): `packed_gemv_with_the_format_constant_matches_the_cpu_reference` is within 1.5e-7 relative of the f64 CPU product for Q4_K and Q6_K; the greedy text and logits tests stay green.

Qwen2.5-7B-Instruct Q4_K_M decode on Metal, prompt 128, `crates/specrt/scripts/mac_format_ab.sh`: 3 alternating rounds, each cell gated on the 1 minute load being under the 15 minute average at start and end. The Mac was shared with an iOS simulator and another A/B, so absolute tok/s is far below the quiet 15 tok/s of #1823; only the paired ratio is usable.

| Round | Order | Before tok/s | After tok/s | Load 1m/15m start, end (before) | (after) | After / before |
|---|---|---|---|---|---|---|
| 1 | before, after | 5.9 | 8.5 | 41/47, 37/45 | 37/45, 31/42 | 1.44 |
| 2 | after, before | 6.5 | 9.3 | 42/67, 60/69 | 64/71, 42/67 | 1.43 |
| 3 | before, after | 9.1 | 12.0 | 60/69, 16/62 | 16/62, 23/59 | 1.32 |

The wide path beats the generic loop by 32 to 44 percent, over the 5 percent bar, so `FORMAT` is set by default. The kernel micro test (`packed_gemv_gb_per_second_on_the_7b_shapes`, ignored) only ran at load 30 to 70 and read 22 to 70 GB/s wide against 5 to 30 generic; the 100 GB/s Q4_K and 110 GB/s Q6_K bench figures are unmeasured through the backend because the Mac never went quiet. Re-run both on a quiet Mac.
