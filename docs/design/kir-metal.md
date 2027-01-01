# A Metal target for kir

Plan for #1371 to #1381. Slice M0 is built: `Language::Msl`, `Dialect::Msl` (the `metal::` column of `expr.rs`'s function table), `Feature::SimdgroupMatrix` and `Feature::NeuralAccel`, `Target::apple` with `Target::named("apple7")` and `"apple10"`, `BlockSum::Subgroup` on Msl, every emitter refusing Msl by name, and the `validate` refusals below (`Target::validate`, `Target::check_msl`, tested in `crates/kir/tests/msl.rs`). The rest is not built, so the backend file and test names below are planned names. It was read from the tree, from the Mac speed work in [wgpu.md](wgpu.md), and from TensorFold (github.com/ashhart/TensorFold, Apache-2.0) and MLX (github.com/ml-explore/mlx, MIT) read on the web. No code from either project is copied into this repo; what is taken is ideas, re-derived below as kir descriptions.

Today the Mac runs kir's WGSL emitter, wgpu 30 and naga 30, which translates the WGSL to MSL inside the driver call. The plan here adds `Language::Msl`: kir writes MSL itself and a small Metal backend runs it.

## 0. TensorFold, read for this

TensorFold is a Zig server for Apple Silicon and NVIDIA. It has its own checkpoint reader, tokenizer and HTTP server, and hand written kernels. It is not a compiler: `zig/kernels/metal/` holds `.metal` files per model family (`nemotron_*`, `glm_*`, `kimi/`, `flashnext/`, `qwen3_5/`) beside shared `core/`, `decode/`, `prefill/` and `ops/`, and `sources.zig` embeds them. That is the shape #1136 removed from this repo, so none of it is a model for kir's structure.

What is worth taking:

| Piece | Where | What it does | Taken as |
|---|---|---|---|
| Indirect command buffers | `zig/src/metal/icb.zig` | dispatches encoded once on the host (`concurrentDispatchThreadgroups`, `setBarrier` per dependent dispatch), replayed by the GPU; re-encoding one command changes only its next replay | runtime piece R2 |
| Residency sets | `zig/src/metal/residency.zig` | `MTLResidencySet` (macOS 15+) holds weights and KV pages wired for a queue; refuses past 70% of RAM minus a margin | runtime piece R3, and the memory admission gate |
| Keep warm | `zig/src/metal/keepalive.zig` | while idle, a tick commits a tiny blit that touches every residency set so the GPU and the sets stay hot (default 900 s) | runtime piece R4, measured before it is kept |
| M5 tensor ops | `zig/kernels/metal/nax.h` | 16x32x16 `matmul2d` from `MetalPerformancePrimitives` on M5; the same fragment API over 8x8 `simdgroup_matrix` before M5 (`TF_SIMD_FRAGS`) | `Feature::NeuralAccel`, a later slice |
| MLX affine weights | TensorFold's `quantization.md` | 2, 3, 4, 5, 6, 8 bit, groups of 32, 64, 128, scales and biases in bf16, f16 or f32, per module overrides, read as stored | section 3 |
| Qualification gates | TensorFold's `quantization.md`, `CONTRIBUTING.md` | packed value checks, one row against batched, drafted against serial, prefix resume, concurrent streams, memory admission, all before a speed claim | section 5 |

## 1. What lowers to WGSL today, and what naga does to it

The Mac path (`crates/specrt/src/wgsl.rs::generate`, run by `backends/dense.rs` on `backends/wgpu.rs`) ships these kir kernels. Everything else is refused by `wgsl::unsupported` or by `kir::wgsl::emit_kernel` (`RmsNormSegment`, `AddRmsNorm`, `NormAdd`, `Pointwise`, `Add`, `Scan`, `Rows`, `Recurrence`, `Seq`, every GEMV and attention family, MoE): no delta-net, MoE, sliding window, MTP, FP8 or NVFP4 on the Mac.

Translation measured on Linux with naga 30.0.2's MSL backend (the version wgpu-hal 30.0.2 links), Qwen3-0.6B shapes (head_dim 128, hidden 1024). "Engine options" is what `backends/wgpu.rs` asks for since #825 and #827: unchecked bounds, no workgroup zero fill, no loop bounding, no integer division checks. The WGSL for `linear_coop` comes from `KIR_DUMP_COOP=f.wgsl KIR_DUMP_VARIANT=q4k cargo test -p inference-bench-kir --test suite prims::dump_linear_coop -- --ignored`, the rest from the same `kir::wgsl::emit_*` calls `generate` makes.

| kir piece (WGSL kernel) | WGSL lines | naga MSL lines, wgpu defaults | engine options | `naga_div`/`naga_mod` on defaults | `loop_bound` on defaults | simdgroup ops |
|---|---|---|---|---|---|---|
| `Body::RmsNorm` (`rmsnorm`, subgroup sum) | 34 | 145 | 119 | 0 | 12 | 1 |
| `Body::GatedActivation` (`swiglu`) | 19 | 58 | 40 | 4 | 0 | 0 |
| `rope` (rope, qk norm, KV write) | 112 | 326 | 284 | 0 | 16 | 0 |
| `embed` (ggml rows) | 140 | 259 | 236 | 17 | 4 | 0 |
| `argmax` (greedy and gumbel) | 75 | 214 | 184 | 0 | 8 | 0 |
| `flash` (prefill, scalar) | 98 | 337 | 273 | 7 | 28 | 0 |
| `flash_decode` | 115 | 413 | 339 | 7 | 32 | 0 |
| `flash_coop` (prefill, 8x8 matrices) | 380 | 1072 | 865 | 9 | 48 | 272 |
| `linear_sg_bf16` (GEMV) | 189 | 371 | 333 | 18 | 4 | 1 |
| `linear_sg_q4k` | 222 | 422 | 372 | 23 | 4 | 1 |
| `linear_sg_q6k` | 205 | 420 | 374 | 24 | 8 | 1 |
| `linear_coop_bf16` (GEMM, 8x8 matrices) | 361 | 790 | 661 | 67 | 16 | 201 |
| `linear_coop_q4k` | 382 | 821 | 690 | 72 | 16 | 201 |
| `linear_coop_q6k` | 369 | 802 | 673 | 74 | 16 | 201 |

With the engine options the guards are gone (0 `naga_div`, 0 `loop_bound`, no clamps), which is the #825 result: bounds checks off 1.89 to 2.17 TFLOP/s on `linear_coop`. What is left in the engine MSL is structural. Every helper takes the storage arrays and a `constant _mslBufferSizes&` as extra arguments (31 to 34 mentions in each linear kernel), every `coopLoad` becomes a call to a `NagaCooperativeLoad` wrapper (98 per `linear_coop`, 167 in `flash_coop`), and every byte or half read is a `u32` load plus shift and mask, because WGSL storage arrays are `u32` only (`wbyte`, `whalf`, `wf16` in `kir/src/ggml.rs`).

Kernel time, from the Mac docs (M1 Pro, quiet machine, paired runs):

| Kernel | Ours today | Reference | Source |
|---|---|---|---|
| `linear_coop`, m=4096 n=512 k=14336 | bf16 2.81, Q4_K 2.74, Q6_K 2.63 TFLOP/s | `test-backend-ops perf -o MUL_MAT -b MTL0` (llama.cpp 61f182f, backend MTL0, #1834, load 4.7): f16 1.67, bf16 1.05, q4_K 2.36, q6_K 2.20 TFLOP/s; hand MSL, same tiles, no dequant: f32 64x32 3.25, half 64x32 3.56, half 64x64 3.77 (#829) | #829 and #1834 |
| `linear_coop` ceilings | no dequant 3.17, no dequant and no x load 3.70 | | #829, table 2 |
| `linear_sg` GEMV, 7B shapes | bf16 177, Q4_K 77 to 82, Q6_K 96 GB/s of weights | about 200 GB/s DRAM | #823 |
| `flash_coop` | 39% of prefill at 1,024 and 79% at 4,096 on Qwen3-0.6B before #835, then 20 to 40% faster at 4,096 | | #829 and #835 |
| `rmsnorm`, `rope`, `swiglu` decode glue | skipping all three: 116.8 to 140.3 tok/s (before #828) | | #827 |
| whole model, `mac_vs_llama.sh` (specrt side is the wgpu path; llama.cpp commit 61f182f, Metal backend MTL0 with `-ngl 99`, M1 Pro; load 3.6 to 5, no gcad job, #1834) | Qwen3-0.6B bf16 prefill 0.60, 0.52, 0.36 at 128, 1,024, 4,096, decode 0.74; Q4_K_M 0.64, 0.52, 0.35, decode 0.61; Qwen2.5-7B Q4_K_M 0.89, 0.64, 0.56, decode 0.91 of llama.cpp | | #1834 |

What a direct emitter changes, piece by piece:

| Lever | Through WGSL and naga | Direct MSL |
|---|---|---|
| `Language::Msl` | none: the Target says `Wgsl` and the device is found at run time | kir knows it is emitting for an Apple GPU and can refuse, size and specialise for it |
| `simdgroup_matrix` (`Feature::SimdgroupMatrix`) | `coop_mat8x8<f32>` through `wgpu_cooperative_matrix`, an experimental wgpu feature (`EXPERIMENTAL_COOPERATIVE_MATRIX`), only 8x8 f32 detected (`backends/wgpu.rs`) | `simdgroup_float8x8` and `simdgroup_half8x8` directly, with `simdgroup_load` from device or threadgroup memory at constant offsets, and half A and B with a float accumulator |
| Threadgroup memory, 32 KB | `max_compute_workgroup_storage_size` from wgpu; `var<workgroup>` arrays of one type each | read from `maxThreadgroupMemoryLength`; one raw block reused as half tiles, float partials and staging (`flash_coop` already reuses `opart` by hand) |
| SIMD width 32 | `subgroup_min_size` reports 4 to 64 on Metal, so `backends/wgpu.rs` guesses 32 on Apple | 32 on every Apple GPU, checked per pipeline with `threadExecutionWidth` |
| No runtime checks | off by an option on each pipeline; `zero_initialize_workgroup_memory` off by another | nothing to switch off |
| `half` tiles | `array<f16>` needs `enable f16`; #829 measured parity with f32 tiles (2.74 and 2.74) | the same, so not a lever on its own; it is one when it lets a 64x64 tile fit, as in the 3.77 hand kernel |
| Byte and half loads | `u32` arrays only: `wbyte` is a load, shift and mask; Q4_K read its 4 header words 5 times until #829 | `device const uchar*`, `ushort`, `half4`, and block structs; a Q4_K block is read the way it is stored |
| Function constants | WGSL `override` exists but wgpu bakes it per pipeline; we pass shapes as uniforms (`p.a.x`, `p.a.y`) and loop on them | `[[function_constant(i)]]` per weight shape and alignment (MLX does this with `align_M`, `align_N`, `align_K`), so one library serves every shape and the guards fold away when the shape is aligned |
| Argument buffers | not reachable | available; needed only past 31 buffer arguments or for ICB, see section 4 |
| Grid size | 65,535 workgroups per dimension, hence `gid.x + gid.y * 8388608u` in `swiglu` | `uint3` grid up to 2^32 - 1 per dimension |
| Runtime | wgpu encoder, bind groups, validation, `mapped_at_creation` copies | ICB, residency sets, `newBufferWithBytesNoCopy` over the mmap, concurrent dispatch (section 4) |

What a direct emitter does not change. The #825 and #829 work found nothing wrong in naga's lowering: the matrix phase is one to one (8 loads and 16 multiply adds per k step), and the loss to the hand kernel is the tile load phase (3.17 without the dequant, 2.74 with it) and the tile shape. The direct emitter attacks the load phase with typed loads and a `kernel_mul_mm` style 16 weight dequant per thread into half tiles, which WGSL cannot write cheaply. Whether that clears 5% is measured in slice M5, and if it does not, prefill keeps the WGSL GEMM.

## 2. The emitter plan

Same shape as [kir-compiler.md](kir-compiler.md): typed pieces, each lowering refused with a reason when it cannot be emitted, each landed with goldens, nothing named after an architecture.

### Target

`Target` gains no field; the existing ones describe an Apple GPU:

```
Target::apple(family, cores, smem, features)
  language            Msl
  compute_capability  (family, 0)    7 = M1, 8 = M2, 9 = M3 and M4, 10 = M5 (MTLGPUFamilyApple<N>)
  sm_count            GPU cores (16 on the M1 Pro)
  warp_size           32
  max_threads         1024 (a pipeline can allow fewer: checked at compile, see validate)
  smem_limit          maxThreadgroupMemoryLength (32768 on Apple7 to Apple9)
  features            Subgroups | ShaderF16 | SimdgroupMatrix, plus NeuralAccel on M5
  graphs, pdl         false (ICB is a runtime choice, not a codegen one)
  max_regs            u32::MAX (Metal reports spills per pipeline, not a limit kir can use)
```

`Feature` gets `SimdgroupMatrix` and `NeuralAccel`, appended after `CoopMatrix` so every existing bit position and every `describe()` string stays the same. That keeps every CUDA and WGSL golden and `kir_hash` byte identical. `Target::named` gets `apple7` (M1 class, the Mac we have) and `apple10` for goldens. The live Target is built from the device (`supportsFamily`, `maxThreadgroupMemoryLength`, core count from IORegistry or the config), never from a model name. `layout::Dialect` gets `Msl`; `expr.rs`'s function table gets a third column (`rsqrt` is `metal::rsqrt`, `exp` is `metal::exp`, and so on). `BlockSum::Subgroup` lowers to `simd_sum` on MSL, and `BlockSum::fits(Language)` accepts Msl for `Subgroup` and `SharedTree`.

### What lowers first

In order, each a slice in section 6:

| Slice | Pieces | Why this order |
|---|---|---|
| M1 | `Body::RmsNorm`, `GatedActivation`, `Compose` (every `kernels/compose_*.toml`), `Pointwise`, `Add`, `NormAdd`, `AddRmsNorm`, `RmsNormSegment` | the description bodies; already lowered for two dialects, so MSL is a third column, and they give the backend something to run |
| M2 | prims: `embed`, `rope` (through `rope::inv_freq_fn`), `argmax` and gumbel sampling (`prims.rs`), `bias`, ggml row decoders as typed byte loads (`ggml.rs`) | everything a dense decode step needs besides the GEMV and attention |
| M3 | GEMV: `heavy::Family::Gemv { wf }` and `GgmlGemv` for bf16, Q4_K, Q6_K, Q8_0, through `Heavy` with the norm prologue and the act epilogue | 63 of the 177 decode dispatches per token, and most of the weight bytes; the slot model gives the Mac the decode fusions from the same IR, judged by the existing wgpu cost constants |
| M4 | decode attention (`attention::Family::SplitDecode` lowering: simdgroups split the keys, partials merged in threadgroup memory, as `flash_decode` does) and the rope plus KV write (`Family::RopeKv`) | completes decode; the first end to end run on the Metal backend |
| M5 | prefill: `gemm::Mainloop::Simdgroup { tile, half }` for `Kind::Tile` (replaces `linear_coop`), then `attention::Family::FlashSimdgroup` (replaces `flash_coop`) | the TFLOP/s claim; needs M3's decoders for the tile load |
| later | `Scan`, `Rows`, `Recurrence` bodies (attention nodes, delta-net, Mamba), MoE, FP8 and NVFP4 decode in registers | what `wgsl::unsupported` refuses today; each its own issue when a Mac model needs it |
| later | `Feature::NeuralAccel`: the `Simdgroup` mainloop's multiply as `matmul2d` 16x32x16 on M5 | emitter built (`msl_gemm.rs`, goldens `neural_*.metal`, compiles with `metal -std=metal4.0`); numerics and the 5 percent A/B still need an M5 |

The tile, splits and rows per block come from formulas over the Target (smem, warp size, cores) like the CUDA ones (`gemm::Tile`, `gemv::gemv_geometry`), never from per model tuning. The CUDA text prims (`__shfl_xor_sync`, `cp.async`, `mma.sync`) are not translated: each family gets an MSL prim library of the same thin kind (`simd_sum`, `simd_shuffle_xor`, `threadgroup_barrier`, `simdgroup_load`), and `Kind::languages()` and `attention::Family::needs()` list which families have one.

### What `validate` must refuse

Each with the kernel and the number in the message, as the CUDA side does. M0 checks the threadgroup memory, thread count, CUDA only feature and `NeuralAccel` rules; the tile, buffer count and atomic rules land with the first emitter that can break them:

- threadgroup memory over `smem_limit` (the existing check), counted over every `threadgroup` array the emitter declares;
- threads over 1024, or not a multiple of 32 in a kernel that uses simdgroup functions;
- a simdgroup matrix tile that is not a multiple of 8 on both sides, or `SimdgroupMatrix` missing;
- more than 31 buffer arguments (Metal's argument table), until a family needs argument buffers;
- any family whose `languages()` or `needs()` lacks Msl: `Mma16816`, `CpAsync`, `Tma`, `Fp8Mma`, `BlockScaledFp4` are CUDA features and stay refused by name;
- `NeuralAccel` on anything below the M5 family;
- 64 bit atomics (the allreduce and some MoE counters) on Apple7 and Apple8.

One check is not static: Metal may lower `maxTotalThreadsPerThreadgroup` below the requested threads when a kernel uses many registers. The backend reads it after `newComputePipelineStateWithFunction` and fails naming the kernel, the threads asked and the threads allowed, the same way the CUDA path reports an occupancy failure.

### M5 simdgroup GEMM, measured

NeuralAccel mainloop. On a family 10 target the same `Simdgroup` tile is multiplied by one `matmul2d` over the whole 64x64 tile (K step 32, half inputs, float destination, `execution_simdgroups<4>`, row major tiles in threadgroup memory, no 8x8 block layout), then `ct.store` to the threadgroup scratch the epilogue already reads. The MPP descriptor fixes the operation (tile m, n, k, transposes, accumulate mode) and the implementation picks the hardware fragment (16x32x16 on M5) and its lane layout, so splitting the tile into 16x32x16 pieces by hand adds nothing the compiler does not do, and the source does not hard code a layout that may differ between OS releases. The backend compiles any kernel containing MetalPerformancePrimitives with `MTLLanguageVersion4_0` and every other kernel with the default. The A/B on an M5 compares this kernel against the 8x8 simdgroup kernel (an apple9 target built on the same machine) for bf16 and Q4_K at m=4096 n=512 k=14336 with `simdgroup_gemm_time_per_dispatch`, same alternating rounds, plus the numerics test with the apple10 target; the pass bar is the 5 percent of the issue. If the whole tile call loses by more than that, try 32x32 tiles per simdgroup (`execution_simdgroup`) before concluding the neural path is slower.

`gemm::Mainloop::Simdgroup { tile, half }` (`kir/src/msl_gemm.rs`) is built for bf16 and Q4_K/Q6_K: 64x64 half tiles from `gemm::simdgroup_tile` (smem formula, 64x32 when 64x64 does not fit), 8x8 block tile layout, 16 weight packed dequant per thread, `simdgroup_store` for full tiles. Quiet-ish M1 Pro (load average 50 to 95 from other jobs, so read as a lower bound), m=4096 n=512 k=14336, three alternating rounds, wgpu control first:

| Format | WGSL `linear_coop` TFLOP/s | MSL simdgroup TFLOP/s | Change |
|---|---|---|---|
| bf16 | 1.93 to 1.96 | 2.51 to 2.53 | +29% |
| Q4_K | 2.29 to 2.31 | 2.75 | +19% |
| Q6_K | 2.13 to 2.18 | 2.77 | +28% |

All three clear the 5% bar. Half tiles give about 2e-4 relative error against an f64 matmul and under 5e-6 against a reference that rounds A and B to half the same way (`specrt/tests/metal_gemm.rs` asserts both). A rerun at load 25 to 40 gave 2.23 to 2.33 TFLOP/s for the MSL kernel against 1.33 to 1.83 for the wgpu control, same ordering.

`Dense` on the Metal backend now prefills in chunks of 512 through `specrt::wgsl::msl_gemm` and `flash_prefill` (`kir/src/msl_flash.rs`, `attention::Family::FlashSimdgroup`, 32 queries per threadgroup, causal over several query blocks and partial key tiles, tested against a CPU softmax); one row steps still use the GEMV and `flash_decode`. Correctness on the Mac with the new path: Qwen3-0.6B bf16 mean KL 7.0e-7 against CUDA with 64 of 64 greedy tokens equal, Q4_K_M mean KL 7.9e-5 with 32 of 32 equal, park and resume bit identical, greedy text equal to `llama-completion --temp 0` on Qwen3-0.6B bf16, Qwen3-0.6B Q4_K_M and Qwen2.5-7B Q4_K_M.

Model level prefill tok/s, `bench --wgpu` against `bench --metal`, 3 runs per cell, 16 new tokens, alternating order, one Mac, load average (1 minute) at the start of each cell. Another session ran its own `bench --metal` on the Mac during part of this, so every row is noisy and the wgpu against wgpu control spread was wide (BF16 control, same binary on both sides: 854 against 1442 at 128, 561 against 1018 at 1,024, 401 against 576 at 4,096):

| Model | Prompt | wgpu (rounds 1 to 3) | metal (rounds 1 to 3) | Load |
|---|---|---|---|---|
| Qwen3-0.6B BF16 | 128 | 1351, 842, 1391 | 1428, 1465, 1896 | 47, 8, 5 (wgpu); 29, 15, 6 (metal) |
| Qwen3-0.6B BF16 | 1,024 | 1520, 977, 1296 | 887, 889, 921 | same |
| Qwen3-0.6B BF16 | 4,096 | 642, 461, 654 | 322, 324, 336 | same |
| Qwen3-0.6B Q4_K_M | 128 | 1451, 889, 1455 | 915, 1379, 884 | 6, 4, 5 (wgpu); 5, 6, 4 (metal) |
| Qwen3-0.6B Q4_K_M | 1,024 | 1314, 876, 1299 | 739, 824, 525 | same |
| Qwen3-0.6B Q4_K_M | 4,096 | 656, 420, 646 | 240, 332, 179 | same |

The kernel win does not carry to the model. At 1,024 and 4,096 the Metal path is 30 to 70% slower than wgpu, and at 128 it is within the noise. The cause is attention. Paired kernel timing of `flash_prefill` on Metal against `flash_coop` on wgpu, 512 query rows, 3 runs at load 7 to 180 (so wide): at pos0 0 the ratio coop/metal was 1.39, 0.62, 1.05 (no 5% win), at pos0 3,584 it was 0.72, 0.89, 0.69 (Metal 11 to 31% slower). Metal prefill with `flash_prefill` removed (rows through `flash_decode`) is far worse, 150 tok/s at 4,096 against 322, so `flash_prefill` stays as the Metal prefill attention, but it does not clear the 5% bar against `flash_coop` and is not a speed claim. Decision: `[runtime] backend` stays `wgpu`; the simdgroup GEMM stays in kir (it clears 5% as a kernel); next work is the long context key loop in `msl_flash.rs`, which stages K and V one 32 key tile at a time with two barriers per tile. 

#1834 profile (Qwen3-0.6B bf16, 1,024 tokens, one wait per dispatch, `bench --metal --profile`, GPU time per prefill 1,023 ms): `flash_prefill` 67.0% (12.2 ms per dispatch, 56 dispatches), the four GEMMs 31% together (0.8 to 2.2 ms each), rope 0.9%, swiglu 0.4%, rmsnorm 0.4%, head GEMV 0.2%, argmax 0.007%. Host encode is 90 us per token at decode and the encode of a whole prefill chunk is small next to the GPU time, so chunk size, command buffers and barriers are not the cause: the cause is the flash kernel. Paired kernel A/B, 512 rows, 3 runs, load 17 to 37 at the start so wide: before, `flash_coop` over `flash_prefill` was 2.2 to 2.5x faster at every position; vectorised staging then direct device loads for K and V (no K and V staging, two fewer barriers per tile) and `fast::exp` moved `flash_prefill` from 4.6, 21.8, 66.0 ms to 3.7, 17.6, 53.8 ms at positions 0, 1,024 and 3,584 (+19 to +23%), against `flash_coop` at 1.9, 8.3, 28.2 ms. Still 0.47 to 0.53 of `flash_coop`, so Metal does not beat wgpu. Correctness after the change: the CPU softmax tests pass, bf16 mean KL against CUDA 6.96e-7 (7.0e-7 before), 64 of 64 greedy tokens equal, Q4_K_M mean KL 7.87e-5 with 32 of 32 equal. Model level (quiet, load 4 to 15): Metal 1,024 and 4,096 prefill 1,007 and 335 tok/s against wgpu 1,548 and 721, still 35 to 53% slower. wgpu control against wgpu at load 4 to 6: 128 within 2 to 24%, 1,024 within 3 to 40%, 4,096 within 1 to 11%, so the control spread is wide and Metal is outside it at 1,024 and 4,096. The 64 key tile with one barrier was not tried: the wgpu kernel keeps its K tile in `opart` and still wins by 2x on the same 32 key tile, so the loss is the MMA phase (one simdgroup per 8 query rows reloads every K and V fragment from memory), not the barrier count. Decision: `[runtime] backend` stays `wgpu`.

#1834 gated kernel A/B, `flash_prefill` (Metal, this tree) over `flash_coop` (wgpu), 512 rows, 3 runs per cell, the Mac at 1 minute load 16 to 27 against a 15 minute average of 7 to 17 at both ends of every cell, so every cell is unmeasured by the quiet rule (1 minute load below the 15 minute average) after 3 retries, and an idle iOS simulator runtime (860 to 890 `simruntime` processes) was resident throughout, so `pgrep` was never empty. Ratios coop over metal were 0.52 to 0.53 at position 0 and 3,584 and 0.47 to 0.49 at 1,024, stable to 0.02 across 9 runs of the commit before this issue's last edit and 4 runs of the tree with it. The 19 to 23% gain over the #1379 kernel is therefore unvalidated by the quiet rule; it is consistent across every run and the ratio is far from the 5% bar either way. A final run on the committed head (3 rounds, 3 tries each) found no quiet window either: 1 minute load 19 to 27 against a 15 minute average of 16 to 17 at both ends of every cell, 896 `simruntime` processes; ratios 0.52 to 0.58, 0.47 to 0.49 and 0.53 to 0.54 at positions 0, 1,024 and 3,584, so the numbers are unvalidated. The shader profile diff against `flash_coop` is #1843. Lever search: the kernel uses 20 KB of threadgroup memory (tile 32 by 128 floats plus 4 KB of probabilities), not 36 KB, so one threadgroup of 4 simdgroups fits several per core. Shrinking it to 5 KB by storing each output tile through a per simdgroup 8 by 8 scratch moved the ratio from 0.52 to 0.51 to 0.54, inside the noise, so occupancy through threadgroup memory is not the lever and the change was reverted. Not measured: registers per thread and the instruction mix of the naga `flash_coop` MSL against this kernel, which needs a Metal frame capture shader profile on a quiet Mac; that is the next step, filed as #1843.

### Where the MSL runs

Built (#1373): `backends/metal.rs` (`Metal`, feature `metal`, macOS) implements `Backend` on objc2-metal 0.3. `compile` builds a library per kernel, reads `maxTotalThreadsPerThreadgroup` and `staticThreadgroupMemoryLength` and fails naming the kernel when they are below what kir asked; sources and an `MTLBinaryArchive` are cached under `[runtime] cache_dir`. `Backend::target` gives the live `Target::apple` (family from `supportsFamily`, threadgroup memory from the device, cores from IORegistry). `[runtime] backend = "metal"` selects it; `wgpu` stays the default. `wgsl::generate` on an MSL target emits only `wgsl::MSL_LANDED` kernels and refuses the `MSL_PENDING` ones by name, so `Dense` loads nothing on Metal until M2 to M4 land. Tests: `crates/specrt/tests/msl.rs` on the Mac with `--features metal` (and `metal,wgpu` for the wgpu cross check).

Two ways to get MSL onto the GPU were read:

- wgpu passthrough (`Features::PASSTHROUGH_SHADERS`, `Device::create_shader_module_passthrough` with `msl` source, wgpu-hal 30 compiles it with `newLibraryWithSource`). wgpu-types documents it as "you shouldn't expect this to work with bindings except on SPIR-V": the buffer indices wgpu assigns are not ours to choose. It also leaves ICB, residency sets and NoCopy buffers out of reach.
- A Metal backend, a new `backends/metal.rs` in specrt, behind the existing `Backend` trait (`alloc`, `upload`, `alloc_filled`, `download`, `compile`, `dispatch`, `submit`), on `objc2-metal` 0.3 (already in `Cargo.lock` through wgpu-hal), macOS only, selected by `[runtime] backend = "metal"` in the spec or server config with `wgpu` the default until the A/B says otherwise.

Decision: the Metal backend. It is about 400 lines against `backends/wgpu.rs`'s 415, it reuses `dense.rs` unchanged, and every runtime piece in section 4 needs it. Compiled libraries are cached under `[runtime] cache_dir` with `MTLBinaryArchive`, keyed by the source hash as the CUDA JIT cache is.

## 3. MLX affine groups as kir data

MLX stores a quantised linear as three tensors (`mlx/backend/metal/kernels/quantized.h`, read on GitHub):

- `weight`: `u32 [n, k * bits / 32]`. Each row is a little endian bitstream: value i of the row sits at bits `[i * bits, i * bits + bits)`. For 2, 4 and 8 bits that is `32 / bits` values per word; for 3 and 5 bits it is 8 values in 3 or 5 bytes, for 6 bits 4 values in 3 bytes (MLX's `get_pack_factor` and `get_bytes_per_pack` say the same thing in pieces).
- `scales`, `biases`: `[n, k / group]` in bf16, f16 or f32, the same dtype for both.
- the value is `w = scale * q + bias`, q unsigned.

`config.json` carries `quantization: { group_size, bits, mode }` (read before the older `quantization_config`), plus per module entries: a mapping uses its own defaults (`{"bits": 8}` means group 64 even when the global group is 128), `true` inherits the global settings and `false` leaves that module unquantised.

As kir data, next to `dequant::BlockDequant`:

```
pub struct Affine {
    pub bits: u8,           2, 3, 4, 5, 6, 8
    pub group: u16,         32, 64, 128
    pub scale: Scalar,      Bf16 | F16 | F32
    pub bias: Option<Scalar>,  Some for MLX; None for scale only formats
    pub order: Pack,        LsbStream (MLX, GPTQ) | Awq (nibbles 0 2 4 6 1 3 5 7 in a word)
}
```

`validate` refuses bits outside the list, a group that is not 32, 64 or 128, a `k` that is not a multiple of the group or of 32, and a scale dtype different from the bias dtype. `Affine::row_bytes(k)`, `group_bytes` and `value(row, i)` (CPU reference, bit exact) are the data every emitter reads.

How it composes:

- `dequant::BlockDequant` today is `elem` (E2m1, E4m3) times `scale` (E8m0, E4m3), a scale only group. `Affine` with `bias: None` and an integer element covers Q4_0 and Q8_0 style groups; with `bias: Some` it covers MLX, and GPTQ and AWQ, whose `scale * (q - zero)` is `scale * q + (-scale * zero)`. That is #1200's int4 description: one data type, three checkpoint spellings.
- The ggml K quants (`ggml.rs`) are two level: a super block of 256 with an f16 `d` and `dmin` over 8 groups of 6 bit scales and mins. They stay as they are; a later change can express them as `Affine` with a quantised scale, but nothing needs it now.
- The GEMV and tile loaders read the description, not a format name. For the GEMV the emitter factors the bias out of the dot, `scale * sum(q * x) + bias * sum(x)` per group, the trick MLX's `qdot` and our `linear_sg_q4k` (`sy`) both use; this changes float rounding against dequantise then dot, so the gate is bit exact dequant plus a tolerance on the dot.
- The loader maps it through the family TOML `[quantization]` rules (config first), per module, on both CUDA and Metal; fused stacks (qkv, gate_up) only when bits, group, width and dtypes agree, otherwise the projections load and run separately.

## 4. Runtime pieces

Counts for Qwen3-0.6B Q4_K_M decode, one token, from the #828 trace: 57 `rmsnorm`, 28 `rope`, 28 `flash_decode`, 63 `linear_sg*` (gate_up carries the SwiGLU), 1 `argmax`: about 177 dispatches. llama.cpp launches about 525 nodes for the same token at 8.7 ms, so the count alone is not the gap; host encode cost and idle bubbles are.

| # | Piece | What it removes | Needs | Expected size |
|---|---|---|---|---|
| R1 | One command buffer per step, committed without waiting; the next step is encoded while this one runs, reading the token id from the device `tokens` buffer that `argmax` writes | the host wait per token before the next encode | Metal backend | the host encode time per token (177 dispatches); #828's bind group cache alone was worth 24%, about 8 us per dispatch |
| R2 | Indirect command buffer for the decode step: the 177 dispatches encoded once per batch shape and slot set, replayed with `executeCommandsInBuffer`; per step only the params buffer (position, lengths) is written | 177 x (pipeline, 4 to 6 buffers, dispatch) encoder calls, about 1,200, become 1 | pipelines made with `supportIndirectCommandBuffers` | host cost only; GPU dispatches stay 177 |
| R2b | Concurrent dispatch with barriers placed from the typed op signatures (`signature.rs` reads and writes), as TensorFold's `setBarrier` and llama.cpp's `(concurrent)` marks | serial waits between independent dispatches | R2 or a concurrent encoder | small at batch 1 on a dense decoder (almost every op reads the previous one); larger with `lin_in` and `lin_ba` style siblings |
| R3 | Weights as `newBufferWithBytesNoCopy` over the page aligned GGUF or safetensors mmap, held in an `MTLResidencySet` | the 5.4 s first touch copy measured in #823 (2.5 s with `madvise`) | macOS 15+ (the Mac is on 26) | load time; 0 dispatches |
| R4 | Keep warm: an idle tick that commits a tiny blit touching the residency sets, as `keepalive.zig` does | the clock ramp and residency loss on the first request after idle | R3 | time to first token after idle; 0 dispatches. `[runtime] keep_warm_s`, default 0 until measured |

Landed state of R3 and R4 (`crates/specrt/src/backends/metal.rs`, `crates/specrt/src/backends/admission.rs`): a single GGML part that is still a borrowed slice of the mmap becomes a `newBufferWithBytesNoCopy` buffer over its pages (the buffer binds at the in page offset, which must be 16 byte aligned, otherwise the tensor is copied). Every weight, KV and scratch buffer is added to one `MTLResidencySet` attached to the queue and committed before the next submit. `[runtime] nocopy_weights` (default on) turns the mapping off. Admission counts the bytes each buffer holds (whole pages for a mapped one) and refuses an allocation that would pass `recommendedMaxWorkingSetSize` minus 5% with `WorkingSetExceeded`; `metal::working_set_budget()` is the same figure for the planner and the app. `[runtime] keep_warm_s` (spec and server config, default 60) starts a thread that, after that many idle seconds, re-commits the set and submits a 16 byte blit. The measurements are in the issue.

Greedy text: `greedy_text_is_identical_with_and_without_nocopy_weights` (`metal_runtime.rs`, `Engine::generate`, three prompts, 24 tokens, Qwen3-0.6B Q4_K_M and Qwen2.5-7B Q4_K_M) passes on the Mac: NoCopy and copied weights give the same text. `test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out; finished in 53.64s`.

Idle TTFT (`time_to_first_token_after_idle`, `scripts/mac-idle-ttft.sh`, Qwen2.5-7B Q4_K_M, M1 Pro). Each run is a fresh process after `sudo purge`, waits for the 1 minute load to drop under its 15 minute figure, then times the first token (`Engine::generate`, 1 token) after the idle. Order alternates per round, so load hits both settings alike. The `inference-bench host` process stayed under 1% CPU. Load is the 1, 5 and 15 minute average at the start of the run. Figures are relative to this Mac, not absolute.

| round | idle | keep_warm_s | load at start | first token ms | change |
|---|---|---|---|---|---|
| 1 | 5 min | 0 | 19.5 24.1 20.5 | 11780 | |
| 1 | 5 min | 60 | 6.3 11.6 15.6 | 694 | -94% |
| 1 | 15 min | 0 | 5.5 7.7 12.5 | 20374 | |
| 1 | 15 min | 60 | 7.1 19.9 31.8 | 3588 | -82% |
| 2 | 5 min | 60 | 5.3 13.1 19.2 | 716 | |
| 2 | 5 min | 0 | 4.9 7.9 14.8 | 11110 | -94% |
| 2 | 15 min | 60 | 3.2 5.3 11.4 | 2622 | |
| 2 | 15 min | 0 | 4.8 5.0 7.4 | 8677 | -70% |
| 3 | 5 min | 0 | 2.6 3.0 4.4 | 8147 | |
| 3 | 5 min | 60 | 3.6 3.5 4.2 | 725 | -91% |
| 3 | 15 min | 0 | 4.1 4.4 4.4 | 10064 | |
| 3 | 15 min | 60 | 2.9 3.2 3.6 | 1587 | -84% |

Keep warm off, 5 min idle: 8.1 to 11.8 s. Keep warm 60, 5 min idle: 0.69 to 0.72 s. Off, 15 min: 8.7 to 20.4 s. On, 15 min: 1.6 to 3.6 s. Every paired run improved by far more than 5 percent (70 to 94%), and the ranges do not overlap, so `keep_warm_s` now defaults to 60. Set 0 to turn it off. One outlier: the first run with keep warm 60 at 15 min in round 1 had hot_ms 45670 (a load spike at 31.8 on the 15 minute average) yet the first token still came in at 3588 ms.

Cost while busy: the tick thread in `keep_warm` (`metal.rs`) fires only when `now - last_submit_ms >= keep_warm_s`, and every `submit` stores `last_submit_ms`, so a running request never sees a tick. Cost while idle: a 16 byte blit and a residency commit once per period, so the GPU wakes and a laptop on battery draws a little more power; set `keep_warm_s = 0` there. Decode check, `bench --metal --runs 5 --set runtime.keep_warm_s=N <gguf> 128 128` (`scripts/mac-keepwarm-decode.sh`, waits for 1 minute load under 12 and under its 15 minute figure, order alternated), decode tok/s, median of 5:

| round | model | keep_warm_s 0 | keep_warm_s 60 |
|---|---|---|---|
| 1 | Qwen3-0.6B bf16 | 116.7 | 116.7 |
| 2 | Qwen3-0.6B bf16 | 116.9 | 116.8 |
| 3 | Qwen3-0.6B bf16 | 116.7 | 116.5 |
| 1 | Qwen2.5-7B Q4_K_M | 15.4 | 15.4 |
| 2 | Qwen2.5-7B Q4_K_M | 15.4 | 15.4 |
| 3 | Qwen2.5-7B Q4_K_M | 9.4 | 8.2 |
| rerun 1 | Qwen2.5-7B Q4_K_M | 8.9 | 9.1 |
| rerun 2 | Qwen2.5-7B Q4_K_M | 9.0 | 9.1 |
| rerun 3 | Qwen2.5-7B Q4_K_M | 8.0 | 9.1 |

The 7B fell from 15.4 to about 9 tok/s from round 3 on for both settings (the Mac slowed down, not the option), and one 7B run each way is noisy at that level (8.0 to 9.4 with keep warm 0). The 0.6B differs by at most 0.3% and the clean 7B rounds are identical, so keep warm costs no decode speed.

Fewer GPU dispatches come from the compiler, not the runtime: the M3 slots give `Gemv::Norm` and the act epilogue to the Mac when the cost model accepts them (it rejected the norm fold for wgpu, 8.4 MB of rereads against a 1 MB saving), and `store_epilogue` removes `clear_branch` where a spec has branches.

## Landed state of R1 and R2 (#1380)

`[runtime] pipeline_depth` (R1, default 0) commits that many decode steps ahead of the one the host waits for; each step reads the token the previous `argmax` wrote on the device. `[runtime] metal_icb` (R2, default off) on Metal records the decode step once (kernel names, grids, buffers) and replays it from an indirect command buffer with `executeCommandsInBuffer`; per step only a 256 byte slot per dispatch in a params buffer changes, and four rings let steps overlap. Barriers: a dispatch gets `setBarrier` when it reads a buffer an earlier dispatch since the last barrier wrote, or writes one it read; the rest run concurrently. `crates/specrt/tests/metal_runtime.rs::icb_replay_and_pipelined_steps_give_the_same_logits_and_tokens_as_the_plain_path` holds logits and greedy tokens bit identical across the four graphs and depth combinations. The Mac does not decode batches yet, so the mixed length batch gate has nothing to run against.

Measured with `crates/specrt/scripts/mac_pipeline_ab.sh` (3 alternating rounds, control first, `pipeline_ab_table.py` voids any round whose recorded load average is above 6.5) on the M1 Pro. A round is void when its load line was above the 2 to 4 quiet range; an iOS simulator booting on the Mac pushed the load to over 100 and voided later rounds.

| phase | model | ctx | A tok/s | B tok/s | B/A | spread | valid rounds | A enc us | B enc us |
|---|---|---|---|---|---|---|---|---|---|
| control (base vs base) | Llama-3.2-1B Q4_K_M | 128 | 80.9 | 80.7 | 0.998 | n/a | 1 | 54 | 52 |
| control | Llama-3.2-1B Q4_K_M | 1024 | 77.7 | 77.5 | 0.997 | n/a | 1 | 53 | 53 |
| control | Qwen2.5-7B Q4_K_M | 128 | 15.1 | 15.1 | 1.000 | n/a | 1 | 97 | 106 |
| control | Qwen2.5-7B Q4_K_M | 1024 | 14.7 | 14.6 | 0.993 | n/a | 1 | 98 | 102 |
| control | Qwen3-0.6B bf16 | 128 | 115.7 | 115.9 | 1.002 | n/a | 1 | 82 | 110 |
| control | Qwen3-0.6B bf16 | 1024 | 99.7 | 99.8 | 1.001 | n/a | 1 | 81 | 100 |
| control | Qwen3-0.6B Q4_K_M | 128 | 126.3 | 126.8 | 1.004 | n/a | 1 | 80 | 82 |
| control | Qwen3-0.6B Q4_K_M | 1024 | 107.9 | 108.8 | 1.008 | n/a | 1 | 83 | 84 |

R1 (depth 2 against depth 0), valid rounds r1.round1 (load 6.08 4.17) and r1.round2 (3.75 4.15), control spread from control.round3 (load 5.65 5.47, ratios 0.993 to 1.008, so about 1 percent):

| model | ctx | depth 0 tok/s | depth 2 tok/s | B/A | spread | rounds | enc us A | enc us B |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 128 | 66.5 | 70.2 | 1.069 | 0.124 | 2 | 53 | 86 |
| Llama-3.2-1B Q4_K_M | 1024 | 66.3 | 67.4 | 1.019 | 0.032 | 2 | 52 | 84 |
| Qwen2.5-7B Q4_K_M | 128 | 9.2 | 11.8 | 1.844 | 1.687 | 2 | 1296 | 151 |
| Qwen2.5-7B Q4_K_M | 1024 | 14.5 | 7.9 | 0.545 | n/a | 1 | 91 | 175 |
| Qwen3-0.6B bf16 | 128 | 104.8 | 98.6 | 0.933 | 0.142 | 2 | 244 | 200 |
| Qwen3-0.6B bf16 | 1024 | 83.0 | 77.3 | 0.912 | 0.195 | 2 | 187 | 194 |
| Qwen3-0.6B Q4_K_M | 128 | 114.0 | 120.4 | 1.063 | 0.110 | 2 | 82 | 128 |
| Qwen3-0.6B Q4_K_M | 1024 | 98.2 | 96.7 | 0.982 | 0.055 | 2 | 82 | 124 |

Verdict R1: no. The round to round spread (0.03 to 1.7) is far above the 1 percent control spread, the bf16 cells lose 7 to 9 percent, the 7B cells swing by a factor of two, and the host encode time per token rises from about 80 us to 125 us. It never wins by 5 percent in both contexts of any model, so `pipeline_depth` stays 0.

Verdict R2: unmeasured. No quiet window was available after R1 (an iOS simulator on the Mac held the load above 40 for hours), so `metal_icb` stays off (`graphs` keeps its CUDA meaning and defaults on, so ICB replay has its own key). `mac_pipeline_ab.sh` now records a cell only when the 1 minute load is below the 15 minute average and under 6.5 with no simulator running, at the start and the end of the cell, and retries a cell up to 3 times. Run `PHASES=r2 crates/specrt/scripts/mac_pipeline_ab.sh` from the repo root when the Mac is quiet; the numerics gate for R2 already passes.

## 5. Test plan

On Linux, no Mac:

1. MSL goldens: `crates/kir/tests/golden/msl/*.metal`, one per family and per weight format, written with the existing `golden()` helper and `KIR_BLESS=1`. Every existing CUDA and WGSL golden stays byte identical (`emit`, `gemm`, `prims`, `linear`, `attention`) and so do the specrt `golden`, `source_dump` and `linear_unchanged` suites.
2. Static checks on the emitted text: one `kernel void <name>(` per kernel, buffer indices 0 to n contiguous and under 31, threadgroup bytes summed from the declarations equal to `smem_bytes` and under `smem_limit`.
3. Refusals: a test per `validate` rule above, with the message checked.
4. Guards: `no_arch_names`, `codegen` (`every_kernel_comes_from_kir`: no `.metal` file under `crates/`, no MSL text outside `kir/src/msl`), `spec`.

On the Mac (`ssh mac`, M1 Pro):

5. Compile check: a new specrt test `msl.rs` (macOS, `metal` feature) builds every kernel of every fixture spec the Mac supports with `newLibraryWithSource` and `newComputePipelineStateWithFunction`, and checks `maxTotalThreadsPerThreadgroup` and `staticThreadgroupMemoryLength` against the kernel. That needs only the Metal framework. Until that test lands, `crates/kir/tests/mac/compile_msl.swift` compiles every file under `crates/kir/tests/golden/msl` with `makeLibrary(source:)` and builds a pipeline state for each function (`swiftc compile_msl.swift`, then `./compile_msl <dir>` on the Mac). `xcrun metal -Werror` as a lint is optional: on 25 Nov the Mac answered `cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain`.
6. Numerics, the `tests/wgsl.rs` set run on the Metal backend: dequant bit exact against the CPU for Q4_K, Q5_K, Q6_K, Q8_0, bf16 and every MLX affine bits and group; rmsnorm, swiglu, rope with qk norm and KV write, causal attention over several query blocks, linear against a CPU matmul at 1 and many tokens, argmax and seeded gumbel; then the same kernel on the Metal and wgpu backends on one Mac, identical for elementwise ops and within the reduction tolerance otherwise.
M3 status: `kir/src/msl_gemv.rs` lowers `Gemv::Linear`, `Norm` and `GateUpAct` for bf16 and the ggml row table (Q4_K, Q5_K, Q6_K, Q8_0) on Msl, reached by `Heavy::lower_gemv` and `GemvKernel::emit`; `Kind::GgmlGemv` lists Msl. One simdgroup owns `rows` rows (1 for bf16, 2 for ggml and the gate/up pair), 4 simdgroups per threadgroup (`msl_gemv::simdgroups`), and `N`, `K`, `EPS` are `[[function_constant]]` so one library serves every layer. The norm prologue is `heavy::norm_prologue()` read back as expressions, the act epilogue is the `gated` expression. `fusion::Costs::for_target` has its own Msl arm (same constants as wgpu until measured). Goldens in `tests/golden/msl_gemv/`. Mac numerics (M1 Pro, `tests/mac/gemv_exact.swift`): linear, norm then gemv and norm gemv swiglu for bf16, Q8_0, Q4_K, Q6_K within 5e-6 relative of the f64 CPU product, bf16 bias and residual at k 1024, 1032, 3584. Timing on the 7B shapes (GB/s of weights, MSL then WGSL `linear_sg`): bf16 158/166/145 against 122/178/172, Q4_K 20/21/21 against 95/80/82, Q6_K 83/86/85 against 125/116/121, Q8_0 141/140/122 (no WGSL twin). The MSL Q4_K and Q6_K bodies decode per element through `dequant_at` style functions and are slower than the WGSL packed word versions; #1809 added packed and 16 byte wide decoders for Q4_K and Q6_K (`dot8_q4_k`, `dot16_q4_k`, `dot16_q6_k`, chosen by the optional `FORMAT` function constant), measured in [perf/m1-pro-gemv.md](../perf/m1-pro-gemv.md).

M2 status: `kir/src/msl_ops.rs` lowers embed (bf16 and ggml rows), rope with qk norm and KV write, argmax with seeded gumbel, bias and dequant rows; `ggml::msl_decoder` reads `device const uchar*` and `half` directly. Run on the M1 Pro with `tests/mac/compile_msl.swift`, `dequant_exact.swift` (fixtures from `specrt/tests/mac_fixtures.rs`, `MAC_FIXTURE_DIR`) and `prims_exact.swift`: dequant bit exact for Q4_K, Q5_K, Q6_K, Q8_0 and bf16, argmax and gumbel equal to the CPU, rope within 6e-7.

M4 status: `kir/src/msl_ops.rs` lowers `MslOp::FlashDecode` (8 simdgroups split the keys, partials merged in threadgroup memory, f32 `float4` caches) beside embed, rope with qk norm and KV write, and argmax; `wgsl::generate` on an MSL target now emits those plus the description kernels, and `Dense` builds one `msl_gemv` kernel per matrix shape (function constants) and runs decode and prefill one token at a time on `[runtime] backend = "metal"`. Mac (M1 Pro, `tests/msl.rs`): Qwen3-0.6B bf16 mean KL 1.1e-10 against the CUDA reference with 64 of 64 greedy tokens equal, Q4_K_M mean KL 7.3e-5 max 2.4e-4 with 32 of 32 equal. Also on the Mac: decode attention against the CPU softmax at positions 0 to 299, `park`/`resume` of the f32 caches bit identical after 0, 3 and 7 decode steps, and greedy text (48 tokens) equal to `llama-completion --temp 0` on Qwen3-0.6B Q4_K_M, Qwen3-0.6B bf16 and Qwen2.5-7B Q4_K_M. Qwen2.5-7B Q4_K_M against llama.cpp logits (`crates/specrt/scripts/gguf_reference.sh`, llama.cpp 61f182fc with its Metal backend, same 18 token prompt, `tests/msl.rs` `qwen2_5_7b_q4_k_m_on_metal_is_no_worse_than_wgpu_against_llama_cpp`): Metal mean KL 5.779e-3, max 2.107e-2, top1 16/18; the wgpu backend on the same GGUF scores mean 5.796e-3, max 2.102e-2, top1 16/18, and Metal against wgpu is mean 1.4e-6, max 4.1e-6, top1 18/18. So the 5.8e-3 is the engine's Q4_K_M distance from llama.cpp (rows 6 and 11 flip top1 on gaps of 0.17 and 0.09 logits in llama.cpp), not a Metal error; the test bound is the wgpu figure plus the Metal to wgpu distance. The raw greedy text diverges from llama.cpp at token 13 for both Metal and wgpu: with the same 12 tokens of context llama.cpp has 16876 at 18.94 over 17951 at 18.47 (gap 0.47), Metal has 17951 at 18.59 over 16876 at 18.49 (gap 0.11), so llama.cpp's margin is small and Metal's logits sit 0.35 away on the top token, the same as wgpu. Not done: the same 7B against CUDA (no CUDA reference; the 7B needs a GPU1 window, writer is `write_the_qwen2_5_7b_q4_k_m_cuda_reference` in `tests/wgsl.rs`) and the speed A/B is in the table below, so the `[runtime] backend` default stays `wgpu`.

Backend A/B, decode tok/s, `crates/specrt/scripts/mac_backend_ab.sh` (`bench --wgpu` and `bench --metal` in one binary, 5 runs per cell, 128 new tokens, 3 alternating rounds, medians). M1 Pro. The control runs wgpu against wgpu first, then wgpu (A) against metal (B). The gcad-sim-worker daemon was up with no job child in every round.

| model | prompt | control B/A | control spread | wgpu | metal | metal / wgpu | metal ratio per round |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B BF16 | 128 | 1.000 | 0.002 | 100.2 | 116.9 | 1.167 | 1.167 1.157 1.167 |
| Qwen3-0.6B BF16 | 1024 | 0.999 | 0.007 | 84.4 | 100.1 | 1.186 | 1.188 1.184 1.186 |
| Qwen3-0.6B Q4_K_M | 128 | 0.996 | 0.005 | 141.5 | 127.0 | 0.898 | 0.892 0.903 0.899 |
| Qwen3-0.6B Q4_K_M | 1024 | 0.999 | 0.003 | 111.9 | 108.3 | 0.968 | 0.969 0.966 0.971 |
| Llama-3.2-1B Q4_K_M | 128 | 1.000 | 0.010 | 111.4 | 80.8 | 0.725 | 0.726 0.726 0.725 |
| Llama-3.2-1B Q4_K_M | 1024 | 1.003 | 0.009 | 100.2 | 77.6 | 0.774 | 0.773 0.777 0.771 |
| Qwen2.5-7B Q4_K_M | 128 | 1.000 | 0.000 | 20.8 | 15.1 | 0.726 | 0.729 0.726 0.726 |
| Qwen2.5-7B Q4_K_M | 1024 | 1.000 | 0.005 | 19.4 | 14.6 | 0.753 | 0.753 0.751 0.753 |

Load average (1, 5, 15 min) at the start of each round: control 22.49 13.57 10.52 (23:03, the first minutes were busy, the rest of the round ran after it fell), 2.27 6.28 7.99, 2.94 4.28 6.48; metal 2.96 3.62 5.46, 1.64 2.52 3.61, 5.21 3.57 3.25. Decision: Metal is 5% or better only on Qwen3-0.6B BF16 (+17 to +19%) and is 3% to 27% slower on every Q4_K_M model, well outside the control spread (at most 0.010). The default stays `wgpu`; `backend = "metal"` stays opt in. The Q4_K_M `msl_gemv` is the kernel to fix before asking again.
MLX affine status (#1377): `kir::dequant::Affine` (bits 2 to 8, group 32/64/128, f16, bf16 or f32 scale and bias, `Pack::Lsb` or `Pack::Awq`) with `validate`, `row_bytes` and the CPU `value`; `WeightFormat::Affine` carries it, and its decoder name (`DecAffine_b4_g64_f16_bias_lsb`) round trips through `Gemv` ops. CUDA: `cuda/affine.rs` emits the `DecAffine_*` struct with `emit_gemvs`, used by `linear_w`. MSL: `msl_gemv::Weights::Affine`, one lane per 32 value chunk, `scale * sum(q * x) + bias * sum(x)` per group. The scale buffer is per row `[scales | biases]`, the weight buffer the MLX `u32` rows as stored. Loader: `specrt::affine_quant::AffinePlan` reads `quantization` before `quantization_config` with per module overrides through the family `[quantization] affine_*` keys, and `can_fuse` gates qkv and gate_up stacks. Tests: `kir/tests/affine.rs` (bit exact against a numpy unpack of `mlx-community/Qwen2.5-0.5B-Instruct-4bit` layer 0 `k_proj`, `scripts/mlx_affine_fixture.py`), `specrt/tests/affine_gemv.rs` on GPU1 (3, 4, 6 bits, groups 32 and 64, fixture from `scripts/mlx_affine_tiny.py` with real `mx.quantize`, worst relative error 2.6e-7), and on the M1 Pro `tests/mac/affine_exact.swift` (worst 5.2e-7, column probes exact).

7. Model: greedy text equal to CUDA and to llama.cpp on Qwen3-0.6B bf16, Qwen3-0.6B Q4_K_M and Qwen2.5-7B Q4_K_M (the gate #818 to 8 used), and KL inside the existing `compare_with_cuda` bounds.

TensorFold's gates, mapped to tests that exist (CUDA) and run on the Metal backend once it serves them:

| Gate | Our test | On the Mac |
|---|---|---|
| packed value checks | item 6, plus `Affine::value` against a numpy unpack of a real MLX tensor | from M2 and the affine slice |
| one row against batched | `serving.rs` `tiny_mixed_length_step_decode_matches_single_sequence_greedy`, `stepped_spec_matches_single` | when `dense.rs` decodes more than one row per step |
| drafted against serial | `mtp.rs` `scheduled_speculation_matches_single_sequence_greedy_and_counts_drafts`, `eager_speculation_matches_plain_greedy_alone_and_in_a_batch` | when speculation runs on the Mac |
| prefix resume | `prefix.rs` `prefill_a_then_b_equals_prefill_a_snapshot_then_b_from_the_snapshot`, `serving.rs` `park_resume_is_bit_identical` | M4 (snapshot of the f32 caches) |
| concurrent streams | `serving.rs` `the_serving_core_streams_concurrent_jobs_and_cancels_within_a_step`, `four_requests_share_a_pool_of_one_and_a_half_max_model_lens_and_match_single_sequence` | with the scheduler on the Mac |
| memory admission | `serving.rs` `auto_sized_pool_admits_and_decodes_more_slots_than_the_old_resident_cap` | admission against `recommendedMaxWorkingSetSize`, refused before allocation, tested with a lowered limit |

Speed, the method of [wgpu.md](wgpu.md): `mac_vs_llama.sh`, 3 alternating rounds, medians, quiet Mac (load average and gcad job recorded). First a control, wgpu against wgpu, then Metal against wgpu in the same binary (`[runtime] backend`), and the per kernel timers (`linear_coop_time_per_dispatch`, `linear_sg_time_per_dispatch`) for the MSL kernels. A change is kept at 5% or better on its target and no worse than the control's spread elsewhere; llama.cpp Metal stays the reference column.

## 6. Follow-up slices

Filed as issues (goal g4, high model), chained by `depends_on`. No per architecture Rust in any of them; `no_arch_names`, `codegen`, `golden`, `spec` and `linear_unchanged` stay green in each.

| Slice | Issue | Depends on |
|---|---|---|
| M0 Target, `Language::Msl`, `Dialect::Msl`, features, `validate` refusals | #1371 | |
| M1 MSL emitter for the description bodies, goldens | #1372 | #1371 |
| Metal backend behind `Backend`, compile and numerics tests on the Mac | #1373 | #1372 |
| M2 prims and ggml row decoders | #1374 | #1372 |
| M3 GEMV family through `Heavy`, function constants for shapes | #1375 | #1374, #1373 |
| M4 decode attention and rope KV write, first end to end decode, A/B | #1376 | #1375 |
| M5 simdgroup GEMM and flash prefill, the TFLOP/s A/B | #1379 | #1376 |
| MLX affine description, loader, CUDA and MSL GEMV decode | #1377 | #1375 |
| R1 and R2: pipelined step and indirect command buffer | #1380 | #1376 |
| R3 and R4: NoCopy weights, residency sets, keep warm | #1378 | #1373 |
| `NeuralAccel` on M5 (needs an M5 Mac) | #1381 | #1379 |

#869 (find why emitted WGSL `linear_coop` loses to hand MSL) is answered by section 1 and replaced by M5 (#1379).
