# AMD laptop: Ryzen AI 7 PRO 350, Radeon 860M

What the engine does on an AMD laptop with no NVIDIA card, measured on 1 Dec 2026 on the #1684 branch merged with master at 07356be1 (master 1f7015ca). The box is reachable as `ssh winamd`.

## Hardware

| Part | Value |
|---|---|
| CPU | AMD Ryzen AI 7 PRO 350, 8 cores, 16 threads |
| GPU | Radeon 860M, RDNA 3.5, gfx1152, 8 compute units (HIP reports 4, one per WGP), wave32 or wave64 |
| Memory | 2 x 16 GB DDR5-5600 on a 128 bit bus, 23.6 GB visible to Windows, shared by CPU and GPU |
| Driver | Adrenalin 32.0.22024.17002, Vulkan 1.4.325 (AMD proprietary, LLPC) |
| OS | Windows 11 Pro 25H2 (build 26200) |
| Vulkan heaps | 13.22 GiB device local, 6.61 GiB host |
| Subgroups | 32 to 64 (`VK_EXT_subgroup_size_control`), cooperative matrices offered (3 configurations to wgpu) |
| Shared memory | 32 KB per workgroup on Vulkan, 64 KB per block on HIP |

## What the app sees

`inference-bench doctor`:

```
ok   gpu                AMD Radeon(TM) 860M Graphics (Vulkan) vulkan (13.3 GiB free of 23.6 GiB)
ok   jit_cache          C:\Users\tess\AppData\Local\specrt is writable
```

CUDA is absent, so `backend = "auto"` picks wgpu, which picks the Vulkan adapter (DX12 is the same GPU and is folded into one device). Memory is the host's physical memory (`GlobalMemoryStatusEx`), as on the Mac. The wgpu device turns cooperative matrices on (8x8 f32) and subgroups off, because the adapter reports a range of 32 to 64 and the subgroup kernels assume 32 (#1691). specrt has no CPU path: the engine needs CUDA or a wgpu GPU adapter, and the software adapter (Microsoft Basic Render Driver) is refused.

## Measured

Prompt 512 tokens, 128 generated, context 2048, greedy, one sequence. specrt numbers are `inference-bench run --prompt-len 512 --max-tokens 128 --max-ctx 2048 --json`, on 07356be1; an earlier run on 2ced16b9 gave the same within 10%. llama.cpp is release b12870 (`llama-bench -p 512 -n 128 -r 3`, the `win-cpu-x64` and `win-vulkan-x64` zips), 8 threads on the CPU and every layer on the GPU for Vulkan. Load is the wall time of a 1 token run, warm file cache.

| Model | Quant | Engine | Backend | Load s | Prefill tok/s | Decode tok/s | Memory |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | bf16 safetensors | specrt | wgpu Vulkan | 1.7 | 487 | 32.3 | 1.5 GB |
| Qwen3-0.6B | bf16 GGUF | llama.cpp | Vulkan | | 1,106 | 61.9 | 1.1 GiB weights |
| Qwen3-0.6B | bf16 GGUF | llama.cpp | CPU | | 562 | 35.3 | 1.1 GiB weights |
| Qwen3-0.6B | Q4_K_M | specrt | wgpu Vulkan | 1.0 | 526 | 28.6 | 0.54 GB |
| Qwen3-0.6B | Q4_K_M | llama.cpp | Vulkan | | 1,923 | 138.8 | 373 MiB weights |
| Qwen3-0.6B | Q4_K_M | llama.cpp | CPU | | 795 | 91.7 | 373 MiB weights |
| Qwen2.5-7B-Instruct | Q4_K_M | specrt | wgpu Vulkan | about 3.4 | 51 | 2.2 | 4.8 GB |
| Qwen2.5-7B-Instruct | Q4_K_M | llama.cpp | Vulkan | | 222 | 16.8 | 4.36 GiB weights |
| Qwen2.5-7B-Instruct | Q4_K_M | llama.cpp | CPU | | 90 | 10.2 | 4.36 GiB weights |

The 7B specrt load is the run wall time (68 s on 2ced16b9) less the 9.4 s prefill and the 55 s decode.

## Memory bandwidth

Measured, not quoted: `swiglu_stream_bandwidth` in `crates/specrt/tests/wgsl.rs` runs the kir WGSL `swiglu` kernel over 184 MB (reads 2 f32, writes 1 per item) 50 times on the 860M: 2.34 to 2.47 ms per pass, 75 to 79 GB/s over four runs (78.4 GB/s on 07356be1). DDR5-5600 on 128 bits is 89.6 GB/s on paper, so the GPU reaches about 86% of it.

## What limits it

Decode is bound by memory bandwidth. llama.cpp Vulkan decodes the 7B Q4_K_M at 16.8 tok/s, which is 4.36 GiB x 16.8 = 79 GB/s, the measured roof; llama.cpp on the CPU reaches 10.2 tok/s, 47 GB/s. specrt reaches 2.2 tok/s on the 7B and less on Q4_K_M than on bf16 for the 0.6B, which says its decode is not bandwidth bound here: with subgroups off, every GEMV, attention and glue op takes the generic WGSL kernels (#1691). Prefill on this GPU is compute bound (4 WGPs); specrt's cooperative matrix GEMM runs, at a quarter to a half of llama.cpp's Vulkan rate.

Sizing from the roof: a 4 bit 7B to 8B decodes at about 17 tok/s at best, a 14B at about 9, and a model over about 12 GB of weights does not fit the device local heap beside the desktop.

## Running it

- Build on the laptop: `cargo build --release -p inference-bench-cli -p inference-bench-ui` in `C:\Users\tess\ib` with `CARGO_TARGET_DIR=C:\Users\tess\ibt`.
- wgpu kernel tests: `cargo test --release -p inference-bench-specrt --features wgpu --test suite -- wgsl:: --include-ignored --test-threads=1 --skip qwen3_q4 --skip llama_3_2 --skip two_wgpu --skip qwen3_bf16_logits` (the skipped ones need CUDA references). 24 of 24 pass on 07356be1 (23 in one run plus `qwen3_bf16_speed_on_wgpu`).
- Models live in the normal HF cache, `C:\Users\tess\.cache\huggingface\hub`.
- llama.cpp b12870 is in `C:\Users\tess\tools\llama-b12870-cpu` and `llama-b12870-vulkan`.
- ROCm 7.14 for gfx1152 is unpacked in `C:\Users\tess\tools\rocm-7.14.0` (see [../design/kir-hip.md](../design/kir-hip.md)).
