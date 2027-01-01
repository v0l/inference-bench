# A HIP target for kir

Plan for ROCm on AMD GPUs through kir (#1684). Slice H1 is built (`Language::Hip`, the compose emitter, `crates/kir/tests/hip.rs`, `crates/specrt/tests/hip.rs`); the rest is not. It was read from the tree, from the AMD documents linked below, and checked on the Radeon 860M laptop described in [../perf/amd-laptop.md](../perf/amd-laptop.md).

## 1. What AMD ships for gfx1152

| Fact | Source |
|---|---|
| The HIP SDK for Windows (6.x and 7.2 installers) lists RDNA 3.5 APUs only as gfx1150 and gfx1151; gfx1152 (Ryzen AI 7 350, Radeon 860M) is not in the table, which the page calls unsupported | [HIP SDK for Windows system requirements](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html) |
| ROCm 7.14 lists gfx1152 (Ryzen AI 7 PRO 350, 7 350, 7 345, 5 340, 5 330 and the 400 series) as a supported Ryzen APU on Ubuntu 26.04 and 24.04.4 and on Windows 11 25H2, with Adrenalin 26.6.4 or the OEM driver 26.10 | [ROCm 7.14 compatibility matrix](https://rocm.docs.amd.com/en/docs-7.14.0/compatibility/compatibility-matrix.html) |
| On Windows, 7.14 installs from a tarball per GPU family (`therock-dist-windows-gfx1152-7.14.0.tar.gz`, 2.0 GB) or from pip wheels; the old HIP SDK installer must be removed first | [Install AMD ROCm 7.14](https://rocm.docs.amd.com/en/docs-7.14.0/install/rocm.html) |
| hipRTC is a separate library from 7.0 on: `hiprtcCreateProgram`, `hiprtcCompileProgram` with `--gpu-architecture=gfx...` (same as `--offload-arch`), `hiprtcGetCode`, then `hipModuleLoadData` and `hipModuleGetFunction` | [HIP RTC how-to](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html) |
| RDNA 3 and 3.5 (gfx1100 to gfx1103, gfx1150 to gfx1153) have WMMA in wave32 only: `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32`, `_f16_16x16x16_f16_w32`, `_bf16_16x16x16_bf16_w32`, `_i32_16x16x16_{iu8,iu4}_w32`; A and B are 16 elements per lane with lanes 0 to 15 and 16 to 31 holding identical copies, the 16x16 f32 result is 8 floats per lane, rows interleaved by lane half. No FP8 and no FP4 instruction | [RDNA3 dense WMMA builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html), [WMMA on RDNA 3](https://gpuopen.com/learn/wmma_on_rdna3/) |
| Tools built for a gfx list that stops at gfx1151 fail on gfx1152: llama.cpp's Windows HIP release ends in `ROCm error: invalid device function` on a Radeon 860M, and `HSA_OVERRIDE_GFX_VERSION=11.5.0` did not help there | [llama.cpp #26127](https://github.com/ggml-org/llama.cpp/issues/26127) |
| The gfx1151 TheRock Windows build reports `HIP error 100: no ROCm-capable device is detected` on a gfx1152 machine; Windows build support for gfx1152 was tracked in TheRock #2193 and rocm-systems #2077 | [TheRock #1980](https://github.com/ROCm/TheRock/issues/1980) |
| On Linux with ROCm 7.2 PyTorch wheels, `HSA_OVERRIDE_GFX_VERSION=11.0.0` makes the 860M usable by loading gfx1100 code objects (11.5.1 works too, slower); the override is a Linux runtime switch | [PyTorch ROCm on a Radeon 860M](https://thelogbook.kohod.fr/2026/10/03/pytorch-rocm-radeon-860m-igpu-hsa-override/) |

Checked on the laptop (1 Dec 2026): the 7.14 gfx1152 tarball unpacked into `C:\Users\tess\tools\rocm-7.14.0` with no installer and no system variables; `hipInfo.exe` reports `AMD Radeon(TM) 860M Graphics`, `major 11 minor 5`, `warpSize 32`, 64 KB shared memory per block, 4 multiprocessors, 16.87 GB `totalGlobalMem`; `hipconfig --version` says `7.14.60850-2b22ab01`. The tarball carries `hiprtc0714.dll`, `hiprtc-builtins0714.dll`, `amd_comgr.dll` (115 MB) and `amdhip64_7.dll`; the Adrenalin driver already ships its own `amdhip64_7.dll` in `System32`, which is the one the runtime loads, so only hipRTC and comgr come from the tarball. kir compiles for `gfx1152` by name, so no override is needed when the toolchain is 7.14.

The H1 proof on the laptop: `crates/specrt/tests/hip.rs` emits kir's `rmsnorm` (width 1024, 8 rows) and `swiglu` (width 3072, 5 rows) with `kir::hip::emit_module`, compiles them with hipRTC 7.14 for gfx1152 (5.7 KB code objects), runs them through `hipModuleLaunchKernel` on the 860M and compares with an f64 CPU reference: max relative error 1.5e-7 and 1.8e-7.

```
set HIP_PATH=C:\Users\tess\tools\rocm-7.14.0
cargo test --release -p inference-bench-specrt --test gpu -- hip:: --include-ignored --test-threads=1 --nocapture
```

## 2. Target

```
Target::hip(gfx, cus, smem, features)
  language            Hip
  compute_capability  (11, 52) for gfx1152: major and the two digit stepping, so gfx1100 is (11, 0) and gfx1201 is (12, 1)
  sm_count            compute units as hipDeviceProp multiProcessorCount reports them
  warp_size           32 (RDNA compiles wave32 by default; WMMA needs it)
  max_threads         1024
  smem_limit          65536 on RDNA 3 and 3.5
  features            WarpShuffle | ShaderF16 | Wmma (later slice); never CpAsync, Mma16816, Tma, Fp8Mma, BlockScaledFp4
  graphs, pdl         false
  max_regs            u32::MAX until a slice reads VGPR spills from the code object
```

`Target::named("gfx1152")` and `"gfx1100"` serve goldens and `inference-bench kernels --target`. `BlockSum::WarpShuffle` runs on CUDA and HIP; `BlockSum::fits(language)` replaces the single language check. `Target::describe` prints `Hip` and the cc pair, so every CUDA and WGSL hash stays the same and HIP kernels hash apart. `layout::Dialect` stays `Cuda` for HIP text: index expressions, `size_t`, `rsqrtf`, `expf`, `float4` and `__launch_bounds__` mean the same in HIP.

## 3. The CUDA prelude, line by line

| CUDA prim | HIP | Notes |
|---|---|---|
| `__shfl_xor_sync(0xffffffff, v, o)` in `kir_warp_sum`, `warp_sum`, `warp_max` | `__shfl_xor(v, o)` | same result in wave32; kir's loops start at 16, so they assume 32 lanes, which the Target guarantees |
| `__syncthreads`, `__shared__`, `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `extern "C" __global__`, `__launch_bounds__` | same | one to one |
| `__uint_as_float`, `__float_as_uint`, `__int_as_float`, `rsqrtf`, `expf`, `tanhf`, `fmaxf`, `float4`, `int4`, `uint4` | same | HIP headers provide them under hipRTC |
| `__ldg` | plain load, or `__builtin_nontemporal_load` | no read only cache path to name on RDNA |
| `ld.global.nc.L1::no_allocate.v4.u32` (`load_stream`, `load_stream8`) | `__builtin_nontemporal_load` on a `uint4` pointer | the GEMV weight stream; measured before it replaces a plain load |
| `cp.async.cg.shared.global`, `commit_group`, `wait_group` (`cp_async16`, `_zfill`) | a register staged copy: global load, `__syncthreads`, store to LDS; double buffered by hand | RDNA 3.5 has no async global to LDS copy instruction exposed to HIP |
| `mma.sync.aligned.m16n8k16` bf16 (`mma_bf16`), `ldmatrix` (`ldsm_x4`, `ldsm_x4_t`) | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` with a 16x16x16 tile, A and B as 16 bf16 per lane, both lane halves loaded alike | a new `Mainloop::Wmma` in `gemm.rs` and a WMMA attention family, not a translation of the m16n8 fragment code |
| `cvt.rn.satfinite.e4m3x2.f32` (`f32x2_to_e4m3x2`, `kir_e4m3_round`), e2m1 packs | integer bit code in C | no FP8 or FP4 conversion instruction on RDNA 3.5 |
| `griddepcontrol` (PDL), CUDA graphs | none | `pdl` and `graphs` are false on the Target |
| `red.global` and peer memory in allreduce | out of scope | one GPU |

What falls back to the generic scalar path, from the list in [kir.md](kir.md): any `Kind` or attention `Family` whose `needs()` includes `Mma16816`, `CpAsync`, `Fp8Mma` or `BlockScaledFp4` is refused on HIP by the existing `validate` (the target lacks the feature), and the builder's scalar variant serves instead: `gemm::Kind::Batch` with the scalar mainloop for prefill, `Family::FlashLegacy` for attention, the warp GEMVs for decode. `Kind::languages()` and `Family::needs()` gain `Hip` only where the text lowers.

## 4. How it compiles

hipRTC at load, the same shape as NVRTC in `crates/specrt/src/jit.rs`: the kir source, `--gpu-architecture=gfx1152 -O3`, the code object cached under the JIT cache dir keyed by `jit::cache_key(source, "gfx1152", options)` plus the hipRTC version. Loading is `hipModuleLoadData`, launches are `hipModuleLaunchKernel`. The libraries are opened at run time (`amdhip64_7.dll` or `libamdhip64.so.7`, `hiprtc0714.dll` or `libhiprtc.so.7`), as cudarc does for CUDA, so a build without ROCm still runs.

Prebuilt code objects for a gfx list (`prebuild` for HIP) come after the JIT path works, for machines without hipRTC. A gfx list must name gfx1152 itself: section 1 shows what happens when it stops at gfx1151.

## 5. What could run

| Model class | On HIP | Why |
|---|---|---|
| bf16 and f16 dense decoders (Qwen3, Llama 3, Mistral, Gemma) | yes, first | every op has a scalar or warp lowering; WMMA bf16 and f16 for prefill |
| GGUF K quants and Q8_0, decoded in the kernel | yes | the `Dec*` and ggml decoders are integer and float C, no PTX |
| int8 weight only (Q8 with scales) | yes | `iu8` WMMA exists for a later int8 activation path |
| FP8 weights (E4M3 checkpoints) | decode only, by converting in registers | no FP8 MMA on RDNA 3.5; same cost class as Q8 |
| NVFP4 weights | decode only, in registers, slow | no FP4 instruction; the block scaled GEMM is CUDA only |
| delta-net, Mamba, MoE | after the dense path | the recurrence, scan and MoE bodies are CUDA C with warp shuffles; they need their own HIP slice each |
| tensor parallel, RDMA, PDL, CUDA graph paths | no | one GPU, no peer memory, no equivalent wanted |

On the 860M the ceiling is memory bandwidth: 75 to 79 GB/s measured, so the HIP path is judged against llama.cpp Vulkan's 16.8 tok/s on a 7B Q4_K_M, not against CUDA.

## 6. Slices

| Slice | What | Check |
|---|---|---|
| H1 (built) | `Language::Hip`, `Target::hip`, `Target::named("gfx1152")`, `BlockSum::fits`, `kir::hip::emit_module` for the description bodies (rmsnorm, swiglu and every compose kernel) | CPU goldens in `crates/kir/tests/golden/hip/` and the refusal tests in `crates/kir/tests/hip.rs`; on the laptop `crates/specrt/tests/hip.rs` compiles rmsnorm and swiglu with hipRTC for gfx1152, runs them and compares with a CPU reference |
| H2 | specrt `hip` module: device, buffers, hipRTC JIT with the cache key, launch; `[runtime] backend = "hip"` | the H1 test moved onto it; `doctor` names the HIP device |
| H3 | prims: embed, rope with qk norm and KV write, argmax and sampling, the ggml decoders | the `tests/wgsl.rs` set of CPU comparisons run on HIP |
| H4 | decode: warp GEMVs (bf16, Q8, ggml) with `__builtin_nontemporal_load`, `Family::SplitDecode` attention | Qwen3-0.6B greedy text equal to the wgpu backend; decode tok/s against llama.cpp Vulkan |
| H5 | prefill: `Mainloop::Wmma` bf16 and f16 16x16x16, then a WMMA flash attention | GEMM against a CPU matmul; prefill tok/s against llama.cpp Vulkan |
| H6 | `prebuild` code objects per gfx list, Linux check on a gfx11 box | load with no hipRTC present |

Each slice keeps every CUDA and WGSL golden byte identical and the `no_arch_names`, `codegen` and `docs_links` guards green.
