# kir on every major platform

Plan for #1703: CUDA, Vulkan, HIP, Intel Arc and Metal from one kir. CUDA, WGSL through wgpu and HIP slice H1 are built; Metal M0 (#1371), HIP H2 to H4 (#1700) and kirlang (#1701) are in flight; the native Vulkan and Intel slices below are not built, so the file and type names they use are planned names. The per platform plans are [kir-metal.md](kir-metal.md) and [kir-hip.md](kir-hip.md); the WGSL path is [wgpu.md](wgpu.md); the IR the emitters read is [kir-ir.md](kir-ir.md).

The rule for every backend is the kir north star: a kernel is a config driven shape lowered by passes over one IR, and a backend adds an emitter, a prim library of single instruction wrappers, a `Target` preset and a runtime. No backend adds per family Rust or a hand written kernel.

## 1. Capability matrix

Facts read on 1 Dec 2026 from the tree, from `vulkaninfo` on this desktop (RTX PRO 6000 Blackwell, driver 595.112, and Mesa 25.0.7 lavapipe), from [../perf/amd-laptop.md](../perf/amd-laptop.md) for the Radeon 860M, and from the sources cited in sections 3 and 4.

| | CUDA | Vulkan, native (planned) | HIP | Intel Arc (planned, through Vulkan) | Metal, native (planned) | wgpu (fallback) |
|---|---|---|---|---|---|---|
| kir emits | CUDA C++ (`kir::cuda`) | SPIR-V 1.6 words, Shader capability, Vulkan memory model (`Language::Spirv`) | HIP C++ (`kir::hip`), the CUDA dialect with HIP prims | the same SPIR-V module as native Vulkan | MSL (`Language::Msl`) | WGSL (`kir::wgsl`) |
| Compile path | NVRTC to cubin, cached by `jit.rs`; prebuilt cubins per arch | the driver compiles the SPIR-V in `vkCreateComputePipelines`; `VkPipelineCache` on disk | hipRTC to a code object, `hipModuleLoadData` | Intel's driver compiler (IGC on Windows, Mesa anv on Linux) from the same SPIR-V | `newLibraryWithSource`, `MTLBinaryArchive` cache | naga translates WGSL to SPIR-V, MSL or HLSL inside wgpu |
| Runtime API, loaded at run time | cudarc dynamic loading of `nvcuda.dll` or `libcuda.so` and NVRTC | `ash` with its `loaded` feature (`libvulkan.so.1`, `vulkan-1.dll` through libloading); ash 0.38 is already in `Cargo.lock` through wgpu-hal | `amdhip64_7.dll` or `libamdhip64.so.7` and hipRTC through libloading (#1700 H2) | the Vulkan loader, as native Vulkan | Metal framework through `objc2-metal` 0.3 (in `Cargo.lock`), present on every Mac | wgpu-hal loads Vulkan, Metal or `d3d12.dll` itself |
| Matrix unit | `mma.sync` m16n8k16 bf16 and f16, m16n8k32 e4m3 (sm_89 on), block scaled mxf4nvf4 (sm_120), TMA (sm_90 on) | `VK_KHR_cooperative_matrix` with the shapes the driver lists (16x16x16 on radv for RDNA 3, `radv_physical_device.c`), plus `VK_NV_cooperative_matrix2` on NVIDIA, radv and anv | RDNA 3 and 3.5 WMMA 16x16x16 f16, bf16, iu8, iu4, wave32 only | XMX through `VK_KHR_cooperative_matrix`: M 8, N 8 (Xe-HPG) or 16 (Xe2), K 16 for f16 and bf16, K 32 for int8 | `simdgroup_matrix` 8x8 f32 and half; M5 `matmul2d` 16x32x16 | `coop_mat8x8<f32>` only (wgpu `EXPERIMENTAL_COOPERATIVE_MATRIX`) |
| Subgroup size | 32 | per device: 32 on NVIDIA, 32 to 64 on RDNA, 8 to 32 on Intel, 8 on lavapipe; fixed per pipeline with `VK_EXT_subgroup_size_control` | 32 (wave32 on RDNA) | 8, 16 or 32 on Xe-HPG; 16 or 32 on Xe2 | 32 | reported range only; wgpu-hal 30 sets `ALLOW_VARYING_SUBGROUP_SIZE` and never a required size, so kir turns subgroups off unless min equals max or the device is Apple (#1691) |
| Shared memory per block | 99 KB on sm_120 (`Target::sm_120`), 163 KB on sm_80 | 48 KB on the RTX PRO 6000, 32 KB on the 860M, 32 KB on lavapipe | 64 KB on RDNA 3 and 3.5 | 64 KB on Xe-HPG, 128 to 160 KB on Xe2 (Mesa `intel_device_info_get_max_slm_size`) | 32 KB on Apple7 to Apple9 | what the adapter reports; baseline 16 KB |
| fp8 | e4m3 MMA from sm_89 | `VK_EXT_shader_float8` with cooperative matrix on this NVIDIA driver and on radv from RDNA 4 (Mesa 25.2 notes); absent on Intel Arc and RDNA 3 | none on RDNA 3.5, convert in registers | none on Arc A and B series; the SYCL matrix table lists fp8 only for the next data centre part | none, convert in registers | none, refused |
| fp4 | block scaled MMA on sm_120 | none | none | none | none | none |
| Cannot run | (reference) | TMA, PDL, CUDA graphs, block scaled fp4, peer allreduce; fp8 where the extension is absent | `cp.async`, TMA, PDL, graphs, FP8 and FP4 MMA, peer memory | the same as Vulkan, plus fp8 MMA | `cp.async`, TMA, PDL, fp8 and fp4 MMA, 64 bit atomics on Apple7 and Apple8 | everything `wgsl::unsupported` lists: delta-net, MoE, MTP, FP8 and NVFP4 weights, sliding windows, batched serving |
| Model classes it could ever run | every class | bf16, f16, GGUF and int8 dense decoders and MoE; FP8 checkpoints with MMA where `VK_EXT_shader_float8` is present, decode in registers elsewhere; NVFP4 decode in registers only | bf16, f16, GGUF, int8; FP8 and NVFP4 decode only; delta-net, Mamba and MoE after their own slices | as Vulkan, bounded by 4 to 24 GB cards | bf16, GGUF, MLX affine; FP8 and NVFP4 decode only | small dense bf16 and GGUF decoders, one sequence |

What this says: every platform but CUDA lacks fp4 MMA, so NVFP4 checkpoints serve everywhere else only by decoding in registers into an f16 or bf16 MMA. The GEMV and decode families are already written that way; the IR's `Decode` stage plus a `Dot` atom (kir-ir.md section 2.3) is the shape every backend lowers.

## 2. Native Vulkan

### The question

Keep emitting WGSL and let wgpu and naga produce SPIR-V, or have kir emit SPIR-V itself and run it on its own Vulkan backend.

What WGSL through wgpu costs us, measured or read:

| Limit | Where it bites | Source |
|---|---|---|
| no required subgroup size: wgpu-hal 30 `device.rs` sets `ALLOW_VARYING_SUBGROUP_SIZE` when `SUBGROUP` is on and never chains `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` | on the 860M every subgroup kernel is off; forcing 32 broke `linear_matches_*` and `causal_attention_*` because the driver may run wave64 | #1691, [../perf/amd-laptop.md](../perf/amd-laptop.md) |
| `coop_mat8x8<f32>` only: naga 30's `CooperativeSize` is 8 or 16 and its scalars f32 or f16; no bf16, int8 or fp8 operands, no 16x16x16 with an f16 A and B and an f32 accumulator chosen by kir | the RDNA 3 WMMA and Intel XMX shapes are not reachable; the GEMM runs f32 8x8 | `backends/wgpu.rs`, naga `ir/mod.rs` |
| storage arrays are `u32` only | every byte or half read is a load, shift and mask (`wbyte`, `whalf` in `kir/src/ggml.rs`); Q4_K read its header words 5 times until #829 | [kir-metal.md](kir-metal.md) section 1 |
| shapes as uniforms | no specialisation constants, so loops run on runtime extents and guards stay | kir-metal.md section 1 |
| bind groups and validation per dispatch | host cost per dispatch, partly cached since #828 | [wgpu.md](wgpu.md) |
| `EXPERIMENTAL_COOPERATIVE_MATRIX` is experimental | a wgpu bump can move or drop it | `backends/wgpu.rs` |

What leaving wgpu would lose: DX12 (Windows machines with no Vulkan driver are rare: AMD, NVIDIA and Intel ship Vulkan on Windows 10 and 11), the browser (no target today), and the Mac (MoltenVK is not wanted; Metal gets its own backend, #1373). wgpu stays for those.

What native SPIR-V gains: one module for NVIDIA, AMD, Intel and Mesa; a required subgroup size per pipeline; every cooperative matrix shape the device lists, with f16, bf16, int8 and fp8 operands where offered; 8 and 16 bit storage (`VK_KHR_8bit_storage`, `VK_KHR_16bit_storage`, `VK_KHR_shader_float16_int8`) so a Q4_K block is read as stored; specialisation constants for shapes; push constants instead of a params buffer; and no WGSL text round trip, so the emitter is the last place a kernel is changed.

### Decision

kir gets `Language::Spirv` and specrt a native Vulkan backend beside wgpu, not instead of it.

- The emitter writes SPIR-V words directly from Rust. The `spirv` crate (0.4, already in `Cargo.lock` through naga) gives the opcode, capability and enum values; a small word writer in `kir/src/spirv/` dedups types and constants and assigns ids. `rspirv`'s builder was read and not taken: the compute subset is small, and the writer keeps kir free of a new dependency. If the writer passes about 600 lines, switch to `rspirv` 0.13 rather than grow it.
- SPIR-V has no text to splice, so the emitter does not translate CUDA or WGSL strings. It lowers `kir::ir` stages and `Compose` stage lists to instructions: `Expr` trees to SSA ids, `exp`, `log`, `tanh`, `rsqrt`, `floor` to `GLSL.std.450` instructions, `erf` through the same expansion the WGSL path uses, `Reduce` at warp scope to `OpGroupNonUniformFAdd` or a shuffle tree sized from the Target, `Dot` with a matrix atom to `OpCooperativeMatrixMulAddKHR`. That makes SPIR-V the first emitter that reads the IR instead of templates, which is the direction kir-ir.md section 4 pass 11 sets for every emitter.
- The profile is Vulkan 1.3 compute: `Shader`, `VulkanMemoryModel`, `GroupNonUniform*`, `StorageBuffer8BitAccess`, `StorageBuffer16BitAccess`, `Float16`, `Int8`, `CooperativeMatrixKHR` when the Target has the atom, `Float8EXT` and `BFloat16TypeKHR` when present. Every pipeline is created with `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` and a required subgroup size equal to the Target's `warp_size`, which the probe picks inside the device range (32 where 32 is in range, else the smallest).
- The backend is `backends/vulkan.rs` in specrt behind the existing `Backend` trait, on `ash` with dynamic loading, so a build without the Vulkan SDK still runs and CI needs nothing new to compile. Memory through plain `vkAllocateMemory` sub allocation in large blocks (weights are few and large); `gpu-allocator` is in the lock file if that stops being enough.
- Selection: `[runtime] backend = "vulkan"` in the spec or server config. `auto` keeps today's order (CUDA, then wgpu) until the V5 A/B says native Vulkan beats wgpu on the 860M and on GPU1; then `auto` picks HIP or Vulkan before wgpu on non NVIDIA machines. That last switch is a user decision.
- Validation without a GPU: `spirv-val` from the `spirv-tools` package where installed (CI installs it; this desktop does not have it), naga's `spv-in` parse as a second structural check for the subset it reads, and Mesa's lavapipe (`mesa-vulkan-drivers`, installed here: Vulkan 1.4, subgroup size 8, subgroup size control, 8 and 16 bit storage, no cooperative matrix) as a CPU Vulkan device that runs the numerics tests.

#1691 is not blocked on this. Its fix (WGSL subgroup kernels that read `subgroup_size` or work for any size from 8 to 64) stays in the WGSL emitter, and the same size generic reduction rule is what V4 uses on Intel and lavapipe.

### Slices

Each keeps every CUDA, WGSL, HIP and MSL golden and `kir_hash` byte identical and the `no_arch_names`, `codegen`, `golden`, `spec`, `linear_unchanged` and `docs_links` gates green.

| Slice | What | Check |
|---|---|---|
| V0 | `Language::Spirv`; `Target::vulkan(device facts)` and the named presets of section 5; every emitter and family refuses Spirv by name until its slice; `validate` refusals: threads over `maxComputeWorkGroupInvocations`, shared memory over the limit, `warp_size` outside the device range, a matrix atom the device does not list, `CpAsync`, `Tma`, `Mma16816`, `Fp8Mma`, `BlockScaledFp4` asked on Spirv, fp8 types without `Float8` | CPU: a test per refusal with its message; existing goldens identical |
| V1 | the word writer, the module header and capabilities from the Target, and the description bodies: `Compose` (every `kernels/compose_*.toml`), `RmsNorm`, `GatedActivation`, `Pointwise`, `Add`, `NormAdd`, `AddRmsNorm`, `RmsNormSegment` | CPU: goldens under `golden/spirv/` as the binary plus a disassembly printed by the writer's own printer; `spirv-val --target-env vulkan1.3` when on PATH; naga `spv-in` parse |
| V2 | `backends/vulkan.rs`: instance and device from the probe, buffers, pipelines with the required subgroup size, push constants, `VkPipelineCache` under `[runtime] cache_dir`, dispatch and submit; `[runtime] backend = "vulkan"`; `doctor` names the device and its subgroup range | lavapipe on any Linux box: rmsnorm and swiglu against an f64 CPU reference; by hand on GPU1 (`gpu-run 1 --min-free 2000`) and on the 860M |
| V3 | prims and decoders: embed, rope with qk norm and KV write, argmax and seeded sampling, bias, the ggml decoders as 8 and 16 bit typed loads | the shared kernel test set of section 5 on lavapipe, GPU1 and the 860M; ggml decoders bit exact against `gguf::dequantize_*` |
| V4 | GEMV from the `kir::ir` GEMV rule (bf16, Q8, ggml, fp8 and fp4 decode in registers) with the norm prologue and act epilogue slots, the warp reduce sized from the Target | interpreter equal to the SPIR-V run at small extents; GEMV against a CPU matmul; GB/s of weights against the roof on the 860M (75 to 79 GB/s) |
| V5 | `Family::SplitDecode` attention and the dense decode step through `dense.rs`; first end to end decode | Qwen3-0.6B bf16 and Q4_K_M greedy text equal to wgpu and CUDA; decode tok/s against wgpu and llama.cpp Vulkan on the 860M (prompt 512, 128 generated, ctx 2048, the amd-laptop method) |
| V6 | the `fragment` pass picks the Target's cooperative matrix atom for `Family::Tile` and `Batch`, f16 or bf16 operands with an f32 accumulator, then a flash prefill on the same atom | GEMM against a CPU matmul at odd extents; prefill tok/s against wgpu's `linear_coop` and llama.cpp Vulkan on the 860M; on GPU1 against the CUDA path as a sanity ceiling, not a target |

## 3. Intel Arc

### What Intel ships

| Fact | Source |
|---|---|
| Two discrete generations: Alchemist (Xe-HPG, DG2, A310 to A770) and Battlemage (Xe2-HPG, B570 and B580, December 2024); Xe2 debuted in Lunar Lake laptops in September 2024 | [Intel Arc on Wikipedia](https://en.wikipedia.org/wiki/Intel_Arc) and its Alchemist and Battlemage templates |
| The compute runtime (Level Zero 1.18 and OpenCL 3.0) is production quality on Alchemist, Battlemage, Lunar Lake, Meteor Lake and Arrow Lake, Panther Lake; apps must link the Level Zero loader (`ze_loader`), never the runtime library | [intel/compute-runtime README](https://github.com/intel/compute-runtime/blob/master/README.md), [oneapi-src/level-zero](https://github.com/oneapi-src/level-zero) |
| Mesa anv exposes `VK_KHR_cooperative_matrix` from Mesa 24.0 on any part with systolic arrays (XMX); the shapes are M 8, N equal to the EU width (8 on Xe-HPG, 16 on Xe2), K 16 for f16 and bf16 and K 32 for int8, accumulators f32 or i32, f16 into f16 on Xe2 only, bf16 from Mesa 25.2 (`VK_KHR_shader_bfloat16` on gfx125 on) | [Mesa 24.0.0 notes](https://docs.mesa3d.org/relnotes/24.0.0.html), [Mesa 25.2.0 notes](https://docs.mesa3d.org/relnotes/25.2.0.html), `src/intel/vulkan/anv_physical_device.c` (`anv_fill_all_cooperative_matrix_props`) |
| anv subgroup sizes: min 8 below Xe2 and 16 on Xe2, max 32; required size settable for compute; shared memory 64 KB on Xe-HPG, 128 or 160 KB on Xe2 | `anv_physical_device.c` `get_properties_1_3`, `src/intel/dev/intel_device_info.c` |
| SYCL `joint_matrix` lists the same XMX shapes per device (`intel_gpu_dg2_g10` to `g12` at N 8; `bmg_g21`, `bmg_g31`, `lnl_m` at N 16) and fp8 only on the next data centre part (`intel_gpu_cri`) | [sycl_ext_oneapi_matrix](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_matrix/sycl_ext_oneapi_matrix.asciidoc) |
| `SPV_INTEL_subgroup_matrix_multiply_accumulate` and `SPV_INTEL_2d_block_io` are the OpenCL flavoured (Kernel capability) way to reach XMX and the 2D block loads | [SPIRV-Registry INTEL extensions](https://github.com/KhronosGroup/SPIRV-Registry/tree/main/extensions/INTEL) |
| llama.cpp's Vulkan backend enables cooperative matrix on Intel only for Xe2 and later and for integrated Xe on the Windows driver, citing regressions on the A770; it pins the required subgroup size per matmul pipeline on Intel, and gates one kernel on Windows driver 32.0.101.8509 to 8860 for a crash | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`ggml_vk_khr_cooperative_matrix_support`) |

Driver versions: on Linux, cooperative matrix needs Mesa 24.0 and bf16 operands Mesa 25.2; the compute runtime needs its monthly release that names the platform. On Windows, Intel's release notes could not be read from here (intel.com refuses automated readers), so the minimum driver for `VK_KHR_cooperative_matrix` on Arc is unverified. The probe does not gate on a version: it reads the extension and the property list the driver reports, and the one known bad range (llama.cpp's above) goes into the probe's deny list with a test only when we reproduce it.

### Paths weighed

| Path | What it is | Verdict |
|---|---|---|
| Vulkan through `Language::Spirv` | the same module as section 2; XMX through `VK_KHR_cooperative_matrix`; works on the Windows driver and on Mesa anv | taken: no second emitter, no second runtime |
| Level Zero with OpenCL SPIR-V | `Kernel` capability, physical addressing, `SPV_INTEL_subgroup_matrix_multiply_accumulate`, `SPV_INTEL_2d_block_io`, loaded through `ze_loader` | not now: a second SPIR-V dialect (Kernel against Shader, a different memory model) and a second runtime, for one vendor. Reopened only if V6 on Arc shows the cooperative matrix path well short of llama.cpp's SYCL backend and the gap is the 2D block loads |
| SYCL | C++ with oneAPI DPC++ | refused: C++ is not an approved language, and it needs a build time toolchain |

What Intel adds to the Vulkan plan: presets `vk-xe-hpg` (subgroup 16 picked from 8 to 32, matrix atom 8x8x16 f16 into f32, 64 KB) and `vk-xe2` (subgroup 16, atom 8x16x16 f16 or bf16 into f32, 128 KB), a size generic warp reduce (16 lanes, not 32), and an XMX atom whose N is 8 or 16 in the fragment pass. Nothing Intel specific in the IR.

### Testable here, and not

| Without an Intel GPU | Needs one |
|---|---|
| the SPIR-V for the Intel presets: goldens, `spirv-val`, naga parse | every speed claim |
| numerics at subgroup size 8 on lavapipe, which is the Xe-HPG minimum | the XMX path: lavapipe has no cooperative matrix, so the 8x8x16 and 8x16x16 atoms run nowhere here |
| refusals: fp8 asked on an Intel preset, an atom shape the preset lacks | driver behaviour on Windows and anv, the required subgroup size at 16 and 32 |
| the cooperative matrix lowering itself, on GPU1 (NVIDIA lists 16x16x16) and the 860M (RDNA 3.5 lists its own) | |

Hardware: the cheapest card that exercises the XMX path is the Arc A310 (USD 110 at launch, 6 Xe cores, 4 GB), Xe-HPG with the N 8 atom, the one llama.cpp leaves off for speed. The card that tests the shape Intel ships now (Xe2, N 16, subgroup 16 minimum) is the Arc B570 (USD 219, 10 GB), which also fits a 7B Q4. The recommendation is one B570, in a box reachable over ssh like `winamd`.

## 4. HIP, Metal and CUDA in this plan

HIP follows [kir-hip.md](kir-hip.md) (H2 to H4 in #1700, H5 WMMA prefill and H6 prebuilt code objects later). Metal follows [kir-metal.md](kir-metal.md) (#1371 to #1381). CUDA stays the reference. On RDNA the HIP and Vulkan paths overlap: HIP has WMMA intrinsics and 64 KB of shared memory, Vulkan has 32 KB and the cooperative matrix extension but ships with every Adrenalin and Mesa install, where HIP needs ROCm, which lists gfx1152 only from 7.14. Both run on the 860M, and the V5 and H4 A/B decides which `auto` prefers on AMD.

## 5. Shared plan

The pieces every backend needs once:

| Piece | What | Lands in |
|---|---|---|
| `Feature` registry | append only bit positions, pinned by a test that lists every name with its bit; `describe()` prints features in bit order, so a new bit leaves every old hash alone. Positions: 0 to 8 today (`WarpShuffle` to `CoopMatrix`); 9 `SimdgroupMatrix` and 10 `NeuralAccel` (#1371); 11 `Wmma` (HIP H5); 12 `Storage8Bit`, 13 `Storage16Bit`, 14 `Int8Dot`, 15 `Float8`, 16 `Bf16` (Vulkan) | P0 |
| Target facts | `subgroup: (min, max)` beside `warp_size`, and `matrix: Option<MatrixAtom>` (m, n, k, operand and accumulator types, the one atom the `fragment` pass uses); `describe()` prints each only when set, so CUDA, WGSL, HIP and MSL hashes do not move | P0 |
| presets | one table in `target.rs` behind `Target::named`: `sm_120`, `sm_80`, `wgpu`, `wgpu-nosubgroups`, `gfx1152`, `gfx1100` (today), `apple7`, `apple10` (#1371), `vk-nv`, `vk-rdna3`, `vk-xe-hpg`, `vk-xe2`, `vk-lvp` (V0) | P0, V0 |
| probe | one function per runtime that fills a `Target` from the device: `codegen::cuda_target` (CUDA), `DeviceLimits::target` (wgpu), the HIP device properties (H2), the Metal device (M0 and #1373), the Vulkan physical device properties, subgroup size control, cooperative matrix property list (V2). Never a name match on a model or a GPU name; a deny list of driver ranges only with a test that reproduces the fault | each backend |
| refusals | `validate` refuses per Target with the kernel name and the number in the message; each refusal has a test; every emitter has one refusal line per foreign `Language`, kept in its own match arm | each backend |
| kernel test set | the CPU comparisons in `crates/specrt/tests/wgsl.rs` (decoders bit exact, rmsnorm, swiglu, rope with KV write, causal attention over several query blocks, linear at 1 and many tokens, argmax and gumbel) moved to one harness that runs on every backend with a device: wgpu, HIP, Metal, Vulkan, and lavapipe on the CPU | P1 |
| goldens | `golden/<lang>/<kernel>_<preset>.<ext>`: `golden/cuda/` and `golden/wgsl/` stay where they are today until a move is worth its diff, `golden/hip/` (built), `golden/msl/`, `golden/spirv/` (binary plus disassembly). Blessed with `KIR_BLESS=1` | each emitter |
| hand checks | one section per platform in [../guides/testing.md](../guides/testing.md): which box, which command, which tests | P2 |

CI, from `.github/workflows/ci.yml` (`ubuntu-22.04` and `ubuntu-24.04` runners, no GPU):

| Job | Runs on | Needs a device |
|---|---|---|
| every emitter's goldens and refusals (CUDA, WGSL, HIP, MSL, SPIR-V), naga validation of WGSL, naga parse of SPIR-V | any Linux runner | no |
| `spirv-val` over every SPIR-V golden | any Linux runner with `spirv-tools` from apt | no |
| the kernel test set on lavapipe | any Linux runner with `mesa-vulkan-drivers` from apt | no (CPU Vulkan) |
| CUDA numerics and the real model suites | the desktop, GPU1 only, `gpu-run 1` | yes |
| HIP and Vulkan on AMD | `ssh winamd` (Radeon 860M, Windows 11) | yes |
| Metal | `ssh mac` (M1 Pro) | yes |
| Intel | none yet | yes, hardware requested in section 3 |

## 6. Work in flight and merge order

| Issue | State on 1 Dec | Files it touches that this plan also touches |
|---|---|---|
| #1371 Metal M0 | uncommitted in its worktree | `crates/kir/src/target.rs` (`Language::Msl`, `Feature` bits 9 and 10, `Target::apple`, `apple7`, `apple10`, `BlockSum`), `expr.rs`, `layout.rs`, and every emitter's refusal list |
| #1700 HIP H2 to H4 | running, no commits yet | `kir/src/hip.rs`, `prims.rs` and `ggml.rs` (`languages()` gains `Hip`), specrt `hip` module, `codegen.rs` language arms |
| #1701 kirlang | running, no commits yet | a new crate; reads `Target::named` for `kirlang emit --target` |
| #1691 WGSL subgroups on RDNA | backlog | `kir/src/wgsl.rs` subgroup kernels, `backends/wgpu.rs` probe; would add the Target subgroup range |

Merge order:

1. #1371 M0 first: it appends `Language::Msl` and `Feature` bits 9 and 10 and adds a `Target` literal.
2. #1700 rebased on it: its refusal arms gain an `Msl` arm; H5's `Wmma` takes bit 11.
3. #1701 rebased on both: it only reads `Target::named`, so a new preset needs no change there.
4. P0 after those three: it adds the `subgroup` and `matrix` fields to every `Target` literal at once, so it must land when no other branch adds a literal. #1691 then takes the subgroup range from P0 instead of adding its own field.
5. V0 on P0: `Language::Spirv`, presets, refusal arms in every emitter.

Rules for every branch until then: append to `Language` and `Feature`, never reorder; one match arm per language; no wildcard arm that would swallow a new language silently; rebase before the final test run.

## 7. Slices filed

All in backlog, chained by `depends_on`; none promoted. Goal g4, except the speed slices V5, V6 and I1 (g1).

| Slice | Issue | Depends on |
|---|---|---|
| P0 Target registry: `Feature` bit table test, `subgroup` and `matrix` fields, preset table | #1709 | #1371 |
| P1 backend neutral kernel test set | #1710 | #1700 |
| V0 `Language::Spirv`, Vulkan presets, refusals | #1711 | #1709 |
| V1 SPIR-V word writer and description bodies, goldens, `spirv-val` | #1712 | #1711 |
| V2 Vulkan backend on `ash`, lavapipe numerics | #1713 | #1712, #1710 |
| V3 prims and ggml decoders as typed loads | #1715 | #1713 |
| V4 GEMV from the `kir::ir` rule | #1716 | #1715 |
| V5 decode attention, end to end decode, A/B on the 860M | #1717 | #1716 |
| V6 cooperative matrix GEMM and flash prefill | #1718 | #1717 |
| P2 CI jobs and per platform hand checks | #1714 | #1713 |
| I0 Intel presets and XMX atoms in the `fragment` pass, goldens | #1719 | #1718 |
| I1 Arc hand check and A/B (needs an Arc card) | #1720 | #1719 |
