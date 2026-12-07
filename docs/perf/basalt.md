# Basalt comparison

Basalt (https://github.com/jesdga95/basalt, MIT, C++ and CUDA, Blackwell sm_120) is the speed reference for the dev comparisons in issue 2043. Its own published numbers come from other hardware, so only runs of both engines on this desktop count. Read at commit `0a0f07a`.

## Licences

Basalt is MIT. `THIRD_PARTY_LICENSES` credits Strata, Infernix and NInfer (Apache-2.0) and ggml (MIT); many of its prompt kernels (`src/prefill/fp4_dense.cu`, `fp8_gemm.cu`, `moe_fp4.cu`, `src/kernels/cuda/gdn_prompt.cu`, `window_gemm*.cu`) adapt Infernix code. We read their code for ideas only. Any copied code needs its licence text and attribution kept; every issue below says to re-derive from the idea inside kir.

## Feature comparison

Where "ours" is blank, the feature does not exist in specrt. "Adopt" is judged against the kir rule: kernels are data composed from shared parametric prims, never per architecture Rust.

| Feature | Basalt (file) | Ours | Adopt under kir |
|---|---|---|---|
| Model pack format | single `.basalt` file with named sections, hashed, tokenizer and metadata inside, `include/basalt/core/model_format.hpp`, `tools/model_file.py`, `tools/convert/convert.py`; NVFP4 as planes (`NVFP4_PLANES`, type 45), FP8 head rows with a per-row scale | safetensors and GGUF as published, repacked at load (27B NVFP4 loads in 2.3 s warm) | No. Our load path already reads checkpoints in place and the specs are the model support story. Not worth a second format |
| Block drafter (DFlash 2, UBTree) | `docs/models/qwen38-27b.md`, drafter projections rounded to NVFP4 at load, one block of 8 rows, wider block after fully taken windows | MTP only (`docs/design/mtp.md`) | Yes, as a spec level drafter kind: a block drafter is a small graph over the target's tapped hidden states, so it is a `[[drafter]]` block of kir prims plus a verify window. Issue filed |
| Draft policy | `include/basalt/spec/draft_policy.hpp`, `src/spec/draft_policy.cpp`: expected committed tokens per millisecond per window size, acceptance by stated draft confidence bin, measured round cost per size, margin 3 percent | `draft_tokens=auto` in the scheduler, acceptance based | Yes, small: pick the window by expected tokens per measured ms. Issue filed |
| Suffix (prompt lookup) drafter | `include/basalt/spec/suffix_drafter.hpp`, trigram and long gram tables, longest match; taken only when the policy says it pays | not built, docs/design/mtp.md records +0.16 tokens per step in replay (#405) | Measure first: Basalt's structured fixture decodes at 809 tok/s on a 5090 with it. The A/B run here decides. Issue filed with the number |
| Expert placement and slot cache | `include/basalt/core/expert_cache.hpp`, `src/core/expert_cache.cpp`, shipped profiles `data/profiles/*.prof` (which experts start in VRAM), saved learned placement, hit-rate and `pcie` share per request | `[offload]` score policy, decaying use scores, promotion on a low priority stream (`docs/design/moe-offload.md`); routing trace replay | Partly have it. Taking shipped per model profiles (a first fill from a routing trace) is data, not code. Issue filed after the Qwen4 run, not run here |
| CPU tier for experts | experts in page-locked RAM computed by CPU AVX2 and AVX-512 kernels (`src/kernels/cpu`), `--pool-workers` | host round trip and copy, a CPU tier was measured at 2.7x copy rate on bandwidth but not built | Not now. kir has no CPU target for these prims. Needs the DeepSeek decision, so not run |
| Engram table by row | `include/basalt/ngram/ple_reader.hpp`: 4 KiB direct reads of one row per lookup, issue at token id, collect before layer 1, row cache with clock eviction | Engram table mmap views, rows gathered through a pinned buffer (`docs/design/moe-offload.md`) | Maybe. Only matters for DeepSeek on NVMe. Out of scope here, no issue |
| Prompt skip and chunking | `docs/configuration/index.md` (`no-prompt-skip`, `prefill auto`), `include/basalt/prefill/chunk_plan.hpp`; DeepSeek rows skip layers they do not need | chunk size from the scheduler budget (`docs/design/scheduler.md`) | No, architecture specific |
| Continuous batching | `docs/architecture/continuous.md`: slots are state slots, KV from one pool (`include/basalt/core/kv_pool.hpp`), preempt newest to RAM, session affinity by header | paged KV, prefix cache, scheduler with fused prefill and decode rows | We have the substance. The session affinity headers and park to RAM on preempt are small. No issue |
| Long prompt peer share | `gpu-mode peer`, `src/prefill/peer_share.cpp`, second card reads the last layers of long chunks as a pipeline (17 percent faster 64K prefill on 5090 plus 5060 Ti) | pipeline stages for DeepSeek, no peer prefill for a model that fits one card | Low. Needs two equal cards and one run on this box is a TP2 job. No issue |
| KV formats | fp16, int8 (scale per 64), nvfp4 with Hadamard on K, `k8v5`; prompt attention in int8 with 8 bit P V | fp16, fp8 KV | Worth a measurement: nvfp4 KV at 18 KiB per position against 33 KiB for fp8. Issue filed |
| Prompt GEMM | W4A4 FP4 tensor core chunks, FP8 W8A8, grouped NVFP4 expert GEMM (Infernix derived) | our prefill is 0.5 to 0.7 of vLLM on the 27B (docs/models/qwen3.8-27b.md) | The measured prefill numbers below decide; the idea (activation quantised to FP4 per row inside the chunk GEMM) is a kir epilogue and prologue pass |
| Bench harness | `src/program/bench_main.cpp`: fixtures conv, struct, prose as token ids, fresh engine per fixture, `--community`, hardware probe (cpu, ram_gbps, pcie, h2d), ABBA runs | `bench --ab` with A/A control and refusal rules | We are stricter on statistics. Their pre tokenised fixtures are reused here |
| Quality suite | `tools/quality_suite`, 417 conversations, BF16 reference through vLLM prompt_logprobs, KLD, top-1, PPL with conversation bootstrap | teacher forced gate against vLLM, 20 prompts (`real27b.rs`) | Yes in the dev tooling: a larger fixed corpus gives error bars. Issue filed |

## Results

Filled by `crates/specrt/scripts/basalt_compare.sh` runs, below.
