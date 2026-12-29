# Weight GEMMs and GEMVs

Every linear runs through one of the kir GEMM families (`crates/kir/src/gemm.rs`, device code in `crates/kir/src/cuda/gemm/`). `specrt::gemm` (`crates/specrt/src/gemm.rs`) maps the spec to a `kir::gemm::Policy` (`linear_shape`, `policy`, `tuning` from `[runtime]`) and `kir::gemm::select` returns a `Choice`: the path, the kernel, the quantiser to launch first and the reduce to launch after. `gemm_kernels(spec, target)` builds every instance a module needs, so the module list, shared memory table and dispatch come from one place. Weight formats are in [quantisation.md](quantisation.md).

## Families

| Kind (`Kind::block`) | Kernels | Used for | Needs |
|---|---|---|---|
| `Tile` (`TileMma`) | `gemm_tc` with a weight decoder (`DecBf16`, `DecQ8`, `DecFp8`, `DecMxfp8` as `mx8w`, `DecGgml`, `DecFp4` as `f4w`), bf16 `mma.m16n8k16` on hi/lo activation planes | prefill and wide batches, weight only | `Mma16816`, `CpAsync` |
| `Tile` (`DequantF16`) | 16x16 workgroup tile, weights dequantised to f16 | wgpu | `ShaderF16` |
| `Fp8Act` | e4m3 x e4m3 `mma.m16n8k32`, per token scale applied once in the epilogue; `_huge` 128x128 tile above 256 rows | `act_quant = "fp8"` | `Fp8Mma` (sm_89 and up) |
| `Fp4Act` | `mma ... kind::mxf4nvf4.block_scale`, ldmatrix from XOR swizzled 72 byte rows, scales beside their row | `[mlp] act_quant = "fp4"` | `BlockScaledFp4` (sm_12x, compiled as `compute_120a`) |
| `Fp4Act` TMA (`_f4a_tma` 256x128, `_f4a_tma_mid` 128x128) | the same mma and fragments; one producer warpgroup (one elected thread) loads each k tile with two `cp.async.bulk.tensor` boxes (packed A and W with the 64 byte swizzle that equals the cp.async XOR swizzle) into a full and empty mbarrier ring, and the A and W scales as 32 byte boxes covering four k tiles into a second ring of their own (`f4a_tma_scale_slots`, 2 slots for 3 to 5 stages; the `pass::stage` and `pass::pipeline` scale ring); `setmaxnreg` 40 on the producer and 232 on the two mma warpgroups; persistent grid of at most one block per SM over the tiles in raster groups, with a last wave that is at most half full split into half height items; stages from the shared memory budget (`f4a_tma_stages`: 3 for 256x128, 5 for 128x128 in 99 KB); the epilogue transposes each lane quad with three shuffles so every lane writes 16 byte runs (`f4a_runs`: act planes, residual and store), and SiLU divides by a Newton refined reciprocal that is bit identical to `g / (1 + exp(-g))` for every float (`silu_of` in the prelude) | NVFP4 prefill above the tuned buckets (97 rows and up) with `[runtime] fp4_tma` (default on); `_tma` once the 256 row tile fills 80 percent of the SMs, `_tma_mid` below | `BlockScaledFp4`, `Tma`, k a multiple of 256; tensor maps are encoded per launch (`specrt::tma`) |
| `Batch`, `BatchReduce` | `gemv_f4b`, `gemv_f8b` (per 32 E8M0 scales as `mx8b`): weight rows on the M side of the bf16 mma, tokens on N, every weight byte read once, split K over `blockIdx.y` and a reduce that applies the epilogue; variants 8, 16, 32, 64 rows; fp4 and e4m3 decoded with `fma.rn.bf16x2` on the bit patterns (`prim::bf16x2_decode`) | decode and verify of 2 to 64 rows on weight only specs | `Mma16816`, `CpAsync` |
| `Swap` (`f4s`, `f8s`) | weights as the A operand of the native `mxf4nvf4.block_scale` m16n8k64 or e4m3 m16n8k32 mma, loaded straight to registers with `ld.global.nc.L1::no_allocate.L2::128B` (scales `.L2::256B`), 32 weight rows per warp, quantised activations as B, no shared memory and so the default shared memory carveout (`jit::set_smem` sets the 100 percent carveout only on kernels with dynamic shared memory; on a `Swap` kernel it costs 10 to 25 percent), split K to fill the SMs and the `f4b`/`f8b` reduce; buckets 8, 16, 24, 32 rows (`SWAP_VARIANTS`) | 2 to 32 rows on act quant specs, with `swap_rows` | as `Fp4Act` or `Fp8Act` |
| `GgmlBatch`, `GgmlGemv` | the ggml block decoders | GGUF, see [gguf.md](gguf.md) | |
| `QuantFp8`, `QuantFp4` | `quant_rows_fp8_token`, `quant_rows_fp4` (vLLM `scaled_fp4_quant` rounding) | before the act quant GEMMs | as the GEMM |
| `Gemv`, `HeadNormFp4` | `gate_up_act_f4`, `lm_head_norm_f4`: one warp per row pair, 16 column groups per lane, 512 threads (`FP4_GEMV_THREADS`). `down_proj_f4` (`fp4_down`, geometry `Fp4Down`): one block team per row, each thread holds 32 columns (one 16 byte weight load, two scales, x in registers for the whole kernel), teams of up to 576 threads, two blocks per SM, the next row's loads issued before this row's math, row sums through shared memory | single row NVFP4 decode | `WarpShuffle`, `CpAsync` |

The single row bf16, FP8 and Q8 GEMVs are `kir::gemv` (`linear_w`), with the norm prologue and act epilogue from the fusion passes ([kir-compiler.md](kir-compiler.md)). Without `BlockScaledFp4` (sm_80, sm_89) an NVFP4 MLP falls back to `f4w`; without `Fp8Mma` FP8 weights use `DecFp8` through the tile GEMM.

Tiles and splits are formulas over the target (`BatchShape::for_tokens`, `BatchShape::splits(target, n, k)`, the fewest splits that fill one wave), and the mainloop geometry comes from `kir::ir` ([kir-ir.md](kir-ir.md)): every builder (`KernelInstance::gemm`, `fp8_act`, `fp4_act`, `fp4_act_tma`, `batch_shaped`, `ggml_batch`, `swap`, `batch_reduce`) lowers its family by the gemm rule (`ir::gemm`) and runs the `stage`, `pipeline`, `fragment` and `reduce` passes, and reads threads, shared memory, the k tile and the stage count from the result. `MmaShape::new`, `MmaShape::smem_bytes`, `BatchShape::smem`, `Tuning::f4a_stages`, `f4a_tma_stages` and `f4a_tma_smem` read the same passes. `Tuning` carries the `[runtime]` overrides:

| Option | Default | Effect |
|---|---|---|
| `tile` | `auto` | `small`, `big`, `narrow` force one tile GEMM shape |
| `big_tile` | none | `[bm, bn, wm, wn]` for the bf16 and FP8 `_big` tile |
| `fp4_tile` | `[128, 256, 4, 4]` (`Tile::FP4_BIG`) | the `Fp4Act` `_big` tile; bn must be a multiple of 16 x wn |
| `fp8_tile` | none | the FP8 act tile |
| `fp4_stages` | 4 (3 on skinny tiles), clamped to what fits | cp.async depth of `Fp4Act`; the 128x256 tile fits 3 in 99 KB. Also caps the TMA ring |
| `fp4_tma` | true | the TMA warp specialized `Fp4Act` kernels on targets with `Feature::Tma`; false keeps the cp.async tiles at every row count |
| `gemm_fp32` | false | the fp32 tile GEMM and scalar attention (also on pre Ampere) |
| `gemm_select` | `measured` | see below |
| `swap_rows` | unset: true without an `[mtp]` layer, false with one | on specs that quantise activations, add the `Swap` kernels as candidates and quantise activations from 2 rows instead of 9; false keeps the previous candidates and the 9 row threshold. Unset, it resolves per spec in `Spec::swap_rows()`: on when the spec has no `[mtp]` layer, off when it has one, so the verify window, batched decode and single row use the same numerics. Set true with speculation on and the runtime logs one warning at load that greedy output then depends on drafting |
| `wide_heads` | true | the vocabulary wide bf16 tile below (`Tuning::wide_heads`); false keeps the 64 x 32 tile, same bits |

## Choosing a family per row count

`[runtime] gemm_select`:

- `measured` (default): at load, for every tunable linear (`qkv`, `o`, `gate_up`, `down`, `lin_in`, `lin_out` with FP8 or NVFP4 weights) and every bucket of `TUNE_BUCKETS` (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96) that fits the prefill chunk, the runtime times every eligible candidate on the loaded weights, rotating over the layers, and keeps the fastest, or the formula's pick when it is within 3 percent. Picks go to `gemm-select.tsv` beside the JIT cache (`crates/specrt/src/runtime/tune.rs`), keyed by target, policy, shape, bucket, candidate set and `TUNE_KEY_VERSION`, so a cached load does no timing. A row count between buckets takes the bucket above. Tensor parallel ranks, pipeline stages and offloaded loads use the formula.
- `formula`: the cold default. Per candidate, `bytes * work / (fill * tail) + launches * fusion::Costs::launch_bytes`.
- `fixed`: the old row thresholds.

Act quant candidates are eligible only when the spec sets `act_quant` or `[mlp] act_quant`, and only above 1 row with `swap_rows` (above 8 rows without it, `kir::gemm::act_rows`), so single sequence decode keeps weight only numerics; MTP verify of one sequence and batches of 2 to 8 quantise activations. The swapped kernels compute the same products as the `f4a`/`f8a` tiles on the same quantised rows in another summation order. Candidates are timed after three warm chains as the median of seven, so a burst at full clock does not decide a pick.

Verify windows and single rows (#2082): with `swap_rows` on, a speculative verify window of 2 or more rows quantises activations and runs the swapped kernels (`gate_up_f4s8`, `down_f4s8`), while a single row decode keeps weight only numerics, so row 0 of a window differs from the same position decoded alone. On the QUASAR 27B NVFP4 checkpoint (Basalt struct prompt, k = 2 and 3) layer 0 `input norm` of a window and of a single row are bit equal, the first op that differs is `gate_up` of layer 0 (act planes 4.7e-3 against a peak of 0.28), the residual after layer 0 differs by 2.1e-2 (peak 16.7), the gap grows to 15.9 (peak 275) after layer 63 and the row 0 logits differ by 1.24 (peak 22.2), which flips the top 2 pair at 0.0157 nats. The other ops in the window (qkv, o, lin_in, lin_out, lin_ba, the delta rule, decode attention, the norms) are bit equal to the single row at the same inputs. With `swap_rows = false` all 64 layer residuals and the logits of every window row are bit equal to the single row decode (k = 2 and 3). Cost of `swap_rows = false` on this checkpoint, A/A control first, 5 rounds, 2 passes, k = 2: batch 1 decode ratio 0.9971 and 0.9974 (A/A 1.0005 and 1.0001, IQR 0.0005), 95.1 against 94.9 tok/s, prefill 0.979; batch 4 (3 rounds) 0.9585 in pass 2 (A/A 1.0049, IQR 0.0028), 330.9 against 315.9 tok/s, verdict B slower. The fix is the default rule, not a fixture: `Spec::swap_rows()` resolves an unset `runtime.swap_rows` to false for every spec with an `[mtp]` layer, whether speculation is on or off (so switching drafting on or off never changes the numerics, which is what makes greedy output independent of it), and to true for specs without one, where no verify window exists and nothing differs, so the swapped kernels stay the default and cost nothing there. The price with speculation on is the measured 0 percent at batch 1 and about 4 percent at batch 4. A runtime table or spec that forces `swap_rows = true` with speculation and act quant keeps it and logs one warning at load. Tests: `tests/cpu/gemm_select.rs` `quasar_verify_windows_pick_the_single_row_numerics_at_every_window_width` and the GPU `tests/verify_window.rs` (window rows against single row decodes, bit equal).

The rule is measured because no formula fits the sweep within 5 percent (the hand formula misses 43 of 448 cells, worst 1.65x) while per bucket measurement is within 2.3 percent of the fastest eligible kernel in every cell, and run to run the fastest kernel changes in 5 of 32 cells by up to 1.12x (#1516). The raw sweep is [../generated/perf/gemm-select-sweep-sm120.tsv](../generated/perf/gemm-select-sweep-sm120.tsv), written by `crates/specrt/tests/gemm_select_speed.rs` (`SPECRT_SWEEP_OUT`); `crates/specrt/tests/cpu/gemm_select.rs` checks both claims against it and pins the sm_120 picks in `golden/gemm-select-sm120.txt` (`GOLDEN_UPDATE=1`).

## Measured state

`bench --ab --rounds 6 --a-set runtime.gemm_select=fixed <spec> <batch> 128`, desktop GPU1, MTP k = 2, 28 Nov 2026, base 4b34a462 (#1516):

| Model | Batch | fixed tok/s | measured tok/s | B/A |
|---|---|---|---|---|
| 27B NVFP4 | 1 | 100.8 | 100.1 | 0.99, inside the A/A band |
| 27B NVFP4 | 4 | 297.7 | 354.0 | 1.18 |
| 27B NVFP4 | 8 | 532.4 | 558.2 | 1.05 |
| 27B NVFP4 | 16 | 763.2 | 790.8 | 1.04 |
| 4B NVFP4 | 4 | 1059.7 | 1234.7 | 1.17 |

`swap_rows`, same harness, `--a-set runtime.swap_rows=false`, 27B NVFP4, 28 Nov 2026 (#1560): batch 1 1.152 (98.0 to 112.9 tok/s), batch 4 1.117 (331.2 to 369.7), batch 8 1.051 to 1.058 (540.5 to 571.0); prefill 1.087 at every batch. Before #1560 the runtime gave the `Swap` kernels the 100 percent shared memory carveout of the tiled kernels, which left the register streamed weight loads no L1 and made them 15 to 40 percent slower in a round than in the sweep (`down_f4s8` 56 against 44 us, `gate_up_f4s8` 109 against 78), so batch 4 and 8 gained nothing. A speculative round on GPU1 runs at 1,700 to 2,000 MHz under the 300 W cap and the swapped kernels issue on 4 to 6 percent of cycles at 60 to 84 percent of DRAM bandwidth, so they are bandwidth bound at that clock; `crates/specrt/scripts/capped_clock.sh` (`MHZ=1750`) locks GPU1's SM clock around a sweep to reproduce it. Profile a round with `crates/specrt/scripts/nsys1514.sh`.

Kernel level on the 27B NVFP4, quiet GPU1, 1 Dec 2026, commit 26fad12f (#1594 merged with master), cold L2, `KERNEL_VS_JOBS=1 KERNEL_VS_ONLY=f4a crates/specrt/scripts/kernel_vs.sh` against FlashInfer `mm_fp4` (CUTLASS autotuned) on the same data:

| Kernel | m | ours us | TFLOP/s | CUTLASS us | ours / CUTLASS | before #1594 |
|---|---|---|---|---|---|---|
| `gate_up_f4a_tma` | 512 | 166.9 | 1,094 | 167.0 | 1.00 | 0.69 |
| `gate_up_f4a_tma` | 2,048 | 672.4 | 1,086 | 663.0 | 0.99 | 0.72 |
| `gate_up_f4a_tma` | 4,096 | 1,354.1 | 1,078 | 1,350.9 | 1.00 | 0.75 |
| `down_f4a_tma_mid` | 512 | 102.8 | 888 | 97.9 | 0.95 | 0.71 |
| `down_f4a_tma` | 2,048 | 362.0 | 1,009 | 342.9 | 0.95 | 0.77 |
| `down_f4a_tma` | 4,096 | 680.8 | 1,073 | 637.9 | 0.94 | 0.69 |

The TMA kernels match `_f4a_big` bit for bit (`crates/specrt/tests/fp4_tma.rs`, the 4,096 row case eight times). What closed the gap: the 16 byte scale boxes were half of all L2 requests (85 percent of the L2 tag rate); 32 byte boxes in their own ring cut the scale loads to one per four k tiles. The per element epilogue stores became 16 byte runs, and the IEEE SiLU divide (a slow path call per element) became a refined reciprocal. When the tiles leave a last wave at most half full (down at 4,096 rows: 640 tiles on 188 SMs), each tail tile runs as two half height items on two blocks, with half height A maps (`xqh_map`, `xsh_map`), so the last wave finishes in half the time. The residual epilogue reads `out` with plain loads: with `ld.global.cs` (`__ldcs`) about one run in three returned stale rows. Shared memory scale bank conflicts (about 20 percent of wavefronts, removable with a 32 byte TMA swizzle), a hardware `cvt.rn.bf16x2` split, a residual prefetch by the producer and a 192 row tile were each measured and gave nothing.

## Vocabulary heads

The bf16 `lm_head` and the NVFP4 draft head (`mtp_head`) are the widest matrices (248,320 x 5,120 on the 27B) and run on the same families as the layers. Above 16 rows the bf16 head takes `_narrow`. When n is at least `NARROW_WIDE_MIN_N` (65,536), the bf16 `_narrow` tile is `Tile::NARROW_WIDE` (64 x 128, 8 warps). `MmaShape::new` gives a tile that is wider than it is tall a 64 column k step and as many stages as fit (3 in 99 KB), so each block has 48 KB of weights in flight instead of 8 KB. The hi and lo partial sums still fold into the accumulator every 32 columns (`gemm_tc`'s `GK`, `MmaShape::fold_k`), so the output is bit identical to the 64 x 32 tile. A 64 x 32 tile at bk 32 keeps only 32 KB of loads in flight per SM, which is why it ran at 0.9 TB/s at any row count. The wide tile covers 64 rows, so the head takes it up to 128 rows.

The draft head keeps the `f4b` row shapes of the layers. A deeper row block for it (8 warps of 4 row tiles, one block per SM, `.L2::128B` loads) ran 0.47 against 0.68 ms in isolation, but in a batch 1 round it made the layer kernels that follow it slower (`gate_up_f4b8` and `down_f4b8` 0.35 ms each per 64 rounds), so `bench --ab` read 0.976 at batch 1 in both arm orders. It was dropped. Instead (#1585):

- `gemv_f4b` and `gemv_f8b` take the activation planes as a template flag (`Kind::Batch { split }`, from `split_activations` and `[runtime] unsplit` like the tile GEMMs). With one plane they stage only the hi plane and issue one bf16 mma per weight fragment per 8 tokens instead of two. Single plane output equals the two plane kernel fed a zero lo plane bit for bit (`single_plane_fp4_batch_rows_skip_the_lo_plane_bit_for_bit`, `single_plane_fp8_batch_rows_skip_the_lo_plane_bit_for_bit`). It cuts `mtp_head_f4b32` in a 20 sequence round from 1.25 to 0.89 ms per call, and the layer `f4b`/`f8b` kernels gain 10 to 35 percent from 16 rows up.
- A vocabulary wide fp4 head (n at least `NARROW_WIDE_MIN_N`) at up to 16 tokens issues `prefetch.global.L2` for the weight chunk two ahead of the register load (`Tuning::batch_ahead`, `BATCH_HEAD_AHEAD`; off with `wide_heads = false`). `mtp_head_f4b8` goes from 719 us per call in a round to between 590 and 660. At 32 tokens it was 3 percent slower, so it stops at 16. The `.L2::128B` load hint and deeper prefetch (4, 8 chunks) were slower in the round.
- `gemm_tc` skips the mma of a warp whose rows all lie past the live tokens, so the 64 row wide `lm_head` tile at 24 rows does no work for rows 32 to 63 (1.84 to 1.79 ms in a round, bit identical).

Isolated timings at full clock with a warm L2 do not predict the round: the round runs at 1,700 to 2,000 MHz under the 300 W cap and each head starts with L2 full of dirty lines from the layers. `head_gemm_speed` reproduces both: run it under `crates/specrt/scripts/capped_clock.sh` (`MHZ=1900`), with `SPECRT_HEAD_DIRTY_MB=128` (writes 128 MB before every timed launch and times launches one at a time) and `SPECRT_HEAD_WARM_MS` (default 400, run the kernel that long before timing so the card is at its cap). `SPECRT_HEAD_SPLIT=0` or `1` sets `split_activations`. With all three it gives `lm_head_mma_narrow` 1.84 ms at 24 rows against 1.79 in the round and `mtp_head_f4b8` 0.67 against 0.63, and it ranks the `.L2::128B` hint and the prefetch the way the round does, which the warm probe at full clock did not.

`crates/specrt/tests/gemm_speed.rs` `head_gemm_speed` times every head kernel the module builds plus probe shapes (`SPECRT_HEAD_TILES=bm x bn x wm x wn x bk x stages x split`, `SPECRT_HEAD_BATCH=tokens x warps x stages x mj x blocks_per_sm x splits x planes x ahead`), and `head_kernels_match_the_previous_tile_and_row_shapes_bit_for_bit` holds the bit identity. Desktop GPU1, 28 Nov 2026, random weights, no rotation (the head is larger than L2), floor 1.42 ms for bf16 at 1,792 GB/s:

| Rows | `lm_head_mma_narrow` before | after | after, of floor |
|---|---|---|---|
| 3 | 2.77 ms (`_tiny` 1.58 picked) | 1.67 | `_tiny` 1.11x |
| 24 | 2.84 | 1.71 | 1.20x |
| 48 | 2.90 | 1.77 | 1.25x |
| 60 | 2.95 | 1.81 | 1.27x |
| 96 | 6.05 (`_big` 5.17 picked) | 3.49 | 2.46x |

In a serving round (`bench --speculative ... 1024 64 <seqs>`, nsys per round cut at `spec_accept`, master with the #1560 carveout fix, 28 Nov 2026, GPU1 at its 300 W cap), `runtime.wide_heads = false` against true:

| Sequences | `lm_head_mma_narrow` | draft heads, 2 calls | three heads | round |
|---|---|---|---|---|
| 8 (24 rows) | 2.98 -> 2.20 ms | `f4b8` 1.54 ms | 4.53 -> 3.75 ms | 29.54 -> 28.89 ms |
| 20 (60 rows) | 3.98 -> 2.63 ms | `f4b32` 2.63 -> 2.65 ms | 6.61 -> 5.28 ms | 41.42 -> 40.25 ms |

`bench --ab --rounds 6 --a-set runtime.wide_heads=false qwen3.8-27b-nvfp4.toml <batch> 128`: batch 1 112.1 to 112.2 tok/s, batch 8 570.7 to 582.3 (1.020), batch 16 854.7 to 869.2 (1.017). All three verdicts are inside the A/A band. `bench --logits` with the same switch is bit identical over 264 positions.

Three heads per round after #1585, same harness, 29 Nov 2026, commit of the row skip, the 27B NVFP4 spec with `split_activations = false` (how the HF derived serving spec runs), median of four runs (range in brackets) against two runs of the base:

| Sequences | `lm_head_mma_narrow` | draft heads, 2 calls | three heads | round |
|---|---|---|---|---|
| 8 (24 rows) | 1.90 -> 1.80 ms | `f4b8` 1.59 -> 1.26 ms | 3.50 -> 3.06 ms (2.94 to 3.15) | 28.9 -> 28.1 ms |
| 20 (60 rows) | 1.98 -> 1.98 ms | `f4b32` 2.67 -> 1.90 ms | 4.65 -> 3.88 ms (3.80 to 3.93) | 39.0 -> 38.1 ms |

With the fixture as committed (two planes) the 8 sequence heads are 1.97 + 1.50 ms. The draft head at 8 tokens reads 1.1 TB/s at the capped clock with a dirty L2, where the bf16 head tile reaches 1.5 TB/s; every row shape and prefetch depth probed lands within 2 percent of the chosen one.

## Tests

`crates/specrt/tests/fp4_batch.rs`, `fp8_batch.rs`, `fp4_tma.rs` (the TMA kernels against `_f4a_big` bit for bit at 97 to 4,096 rows on gate_up and down, including the half tile tail, nothing written past the live rows; the prelude `silu_of` against the IEEE divide for every float32; registration and selection on CPU), `swap_rows.rs` (every swapped variant against the `_narrow` act tile at 2 to 24 rows within 1e-4 of the output scale, nothing written past the live rows, and no full shared memory carveout when loaded like the runtime), `fp8_gemm.rs`, `fp4_gemv.rs` (random 27B shaped matrices against an f64 product, within 1e-4 of the largest output), `gemm_speed.rs` and `gemm_select_speed.rs` (timing, GPU), `gemm_select.rs` (CPU), `crates/kir/tests/gemm.rs` and the goldens in `crates/kir/tests/golden/gemm/`.
