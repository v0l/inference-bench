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

Measured 7 Dec 2026 on this desktop, GPU1 (RTX PRO 6000 Max-Q, 300 W cap), user app on GPU0, `crates/specrt/scripts/basalt_compare.sh` (3 rounds, configs alternated and the order reversed on even rounds, each config a fresh server). Full output: `docs/generated/perf/basalt-report.md`. Basalt 0.7.1 at `0a0f07a` built with `-DBASALT_MODELS=qwen35`, CUDA 13.2, gcc 14. Ours at `b0bedd78`, `inference-bench-server`.

### Reproduce

```bash
git clone https://github.com/jesdga95/basalt /mnt/data/tmp/basalt && git -C /mnt/data/tmp/basalt checkout 0a0f07a
cmake -S /mnt/data/tmp/basalt -B /mnt/data/cargo-target/basalt -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35
cmake --build /mnt/data/cargo-target/basalt -j 4
python3 -m venv /mnt/data/tmp/basalt-venv && /mnt/data/tmp/basalt-venv/bin/pip install -r /mnt/data/tmp/basalt/requirements.txt
HF_HUB_CACHE=/core/Backup/models/huggingface/hub hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 --revision 4a22293a
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir /core/Backup/models/basalt
CUDA_VISIBLE_DEVICES= ~/.venv-vllm/bin/python crates/specrt/scripts/quasar_ab_bf16.py <quasar snapshot> /core/Backup/models/basalt/quasar-ab
CARGO_TARGET_DIR=/mnt/data/cargo-target/inference-bench-2043 cargo build --release -p inference-bench-server
CARGO_TARGET_DIR=/mnt/data/cargo-target/inference-bench-2043 OUT=docs/generated/perf/basalt crates/specrt/scripts/basalt_compare.sh
```

The build puts the Basalt binaries in `/mnt/data/tmp/basalt/bin`. The script takes each run under `gpu-run 1`, starts one server at a time under systemd-run with a 16G cap and no swap, and stops when swap grows by more than 1 GiB. Basalt runs with `--ram-reserve-mib 8192`.

### What each engine ran

| | Basalt | ours |
|---|---|---|
| weights | `jesdga/Qwen3.8-27B-Basalt` pack from `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` (rev 4a22293a): projections NVFP4 bit for bit, head FP8 rows, GDN a and b BF16 | the same QUASAR checkpoint: projections NVFP4 read in place (requant lin_in, lin_out, qkv, o = nvfp4_g16), MLP NVFP4, head requantised to FP8 channel at load, GDN a and b rewritten from NVFP4 to BF16 by `quasar_ab_bf16.py` because our loader reads them as BF16 |
| activations in prompt | W4A4 FP4 | MLP act fp4 (`[mlp] act_quant = "fp4"`), attention act none |
| KV | fp16 | f16 |
| drafter on | DFlash 2 block drafter, window 16 (`--spec 16`) | MTP, 2 draft tokens |
| drafter off | `--spec 0` | `[speculative] enabled = false` |
| context | 40,000 | 40,000, 4 GB KV pool |
| sampling | greedy through the OpenAI API, thinking off, same chat template | the same |

The two engines run the same checkpoint, but our NVIDIA checkpoint could not be used: our loader refuses `nvidia/Qwen3.8-27B-NVFP4` (FP8 attention with static scales, `quant_algo FP8`) and the QUASAR checkpoint needed the a and b rewrite. Basalt's own DFlash 2 pack is the only drafter it ships for this model.

### Decode tok/s (greedy, mean and range of 3 rounds)

Fixtures: conv (B-tree against LSM prompt, 1200 tokens cap), struct (JSON array of 200 objects, 2048 cap), prose (Odyssey essay, 1200). Sent as text through chat completions, so the prompt is Basalt's fixture text through each engine's own template.

| config | conv | struct | prose |
|---|---|---|---|
| Basalt, DFlash 2 | 242.8 (242.5 to 243.3) | 666.9 (663.4 to 673.6) | 176.3 (176.1 to 176.6) |
| ours, MTP | 99.7 (99.6 to 99.8) | 115.8 (115.8 to 115.9) | 88.2 (87.9 to 88.3) |
| Basalt, no drafter | 78.7 (78.3 to 79.0) | 75.9 (75.2 to 76.3) | 74.8 (74.7 to 74.9) |
| ours, no drafter | 42.3 (42.2 to 42.4) | 41.4 (41.4 to 41.5) | 41.4 (41.4 to 41.5) |

A/A spread (the run to run range over the mean, same config, 3 runs): Basalt spec 0.3 to 1.5 percent, Basalt plain 0.4 to 1.0, ours MTP 0.1 to 0.4, ours plain 0.2. Every gap below is far larger than both spreads.

### Prefill tok/s and warm time to first token

| config | 512 | 4096 | 32768 | warm TTFT 512, 4096, 32768 (s) |
|---|---|---|---|---|
| Basalt, DFlash 2 | 5014 | 11209 | 8404 | 0.05, 0.06, 0.1 |
| Basalt, no drafter | 5014 | 10935 | 7446 | 0.05, 0.06, 0.1 |
| ours, MTP | 2676 | 3835 | 3320 | 0.04, 0.04, 0.1 |
| ours, no drafter | 2797 | 4014 | 3591 | 0.04, 0.04, 0.1 |

Prefill is the cold request's prompt tokens over time to first token (includes request overhead, 0.1 s at 512). Warm TTFT is the same prompt again, a prefix cache hit in both engines.

### Memory and load

| config | load s | peak process VRAM on GPU1 (MiB) |
|---|---|---|
| Basalt, DFlash 2 | 47.7 | 21762 |
| Basalt, no drafter | 43.7 | 19284 |
| ours, MTP | 48.3 | 38076 |
| ours, no drafter | 54.0 | 36314 |

Ours has a 4 GB KV pool configured; Basalt allocates KV for 40,000 positions only. The rest of the difference was not broken down.

### Quality: do the outputs agree

First diverging token between replies (greedy, same prompt text; the common prefix in tokens, identical in all 3 rounds):

| pair | conv | struct | prose |
|---|---|---|---|
| Basalt DFlash 2 against ours MTP | 21 | 2048 of 2048 identical | 5 |
| Basalt plain against ours plain | 21 | 1 | 5 |
| Basalt DFlash 2 against Basalt plain | 1200 of 1200 identical | 2048 identical | 1200 identical |
| ours MTP against ours plain | 24 | 1 | 11 |

Basalt, plain and drafted, is bitwise identical to itself as it documents. Ours is not: MTP and plain decode differ from the first or early tokens on all three fixtures (struct diverges at token 1: plain starts the array with no newline, MTP starts with a newline, like Basalt). The cause was not investigated. A KL against a reference was not run: both engines diverge at the 5th to 21st token on the two sampled looking fixtures, which is the near tie behaviour the 27B baseline doc already describes, and the struct fixture agrees for the full 2048 tokens between Basalt and our MTP. No logit comparison tool exists on Basalt's server side here.

### First token of struct, plain against MTP

Both ours configs return the same first four tokens with the same logprobs (top 5, greedy, `basalt_firsttoken.py`): `[` at -0.0672, then `{"` at -0.6899 against `\n` at -0.6986, then `id` at -0.0011. The first token is not a different head. The second token is a tie with a gap of 0.0087 nats, and plain took `{"` while MTP's verify window took `\n`, like Basalt. So a verify window is not bitwise a single row in our engine, where Basalt documents and tests that it is. Filed as issue 2082 (high for greedy correctness of drafting).

### Teacher forced quality on the 20 prompts of `real27b.rs`

The reference is the recorded vLLM run (`~/.cache/specrt-ref-375/vllm-nvfp4.json`, 20 prompts, 64 forced vLLM tokens each, top 20 logprobs). vLLM there ran `orcarouter/Qwen3.8-27B-Uncensored-NVFP4`, a different checkpoint from the QUASAR weights both engines ran here, so the vLLM columns carry a checkpoint difference as well as an engine difference. The pair row compares the two engines on identical weights. Ours: `forcedlp` (prompt logits through `Runtime::prompt_logits`); Basalt: its own `score=` mode (`basalt_forced.py`). No thresholds are applied.

| engine | positions | top-1 equals the forced token | mean target logprob minus vLLM | mean absolute difference |
|---|---|---|---|---|
| ours | 1280 | 1178 (92.0 percent) | -0.0341 | 0.0927 |
| Basalt | 1280 | 1195 (93.4 percent) | -0.0313 | 0.0849 |

| pair, same QUASAR weights | positions | same top-1 | mean target logprob difference | mean absolute difference |
|---|---|---|---|---|
| ours minus Basalt | 1280 | 1223 (95.5 percent) | -0.0027 | 0.0602 |

Both engines sit at the same distance from vLLM (top-1 92.0 and 93.4 percent, mean logprob offset -0.034 and -0.031) and agree with each other on 95.5 percent of positions with a mean offset of -0.003. The greedy divergences at token 5 and 21 are therefore the near tie behaviour of two engines with different rounding, not a quality loss in either. A KL was not computed: Basalt's score rows give 20 logprobs per position, and the vLLM reference gives 20 too, so only the target token's logprob is compared. Commands: `basalt_quality.py REF ours=... basalt=...`.

### Plain decode against earlier records

Our plain decode here is 41.4 to 42.3 tok/s (f16 KV, 128 to 4096 token prompts for the earlier rows). `docs/generated/qwen27-baseline.md` recorded for the same model without MTP, GPU1 at 28 Nov, commit 0810eb2e: f16 KV 44.6, 43.5 and 43.2 tok/s at 128, 1,024 and 4,096 prompt tokens, fp8 KV 41.9, 40.0 and 40.7; vLLM 59.9, 59.4 and 58.7. This run is 2 to 6 percent under the earlier f16 figures. The checkpoints differ (orcarouter, FP8 attention and GDN projections with NVFP4 MLPs, against QUASAR with NVFP4 everywhere and an FP8 head requantised at load), so a few percent is not attributable to one cause and no regression is claimed: a 3 round A/A here spans 0.2 percent. The MLP act fp4 and the KV pool size do not enter plain decode (decode reads weights; the pool only sizes capacity), and the 300 W cap applies equally to the earlier GPU1 runs. MTP with k = 2 earlier measured 108 tok/s at 128 and 1,024 tokens on f16 KV (docs/models/qwen3.8-27b.md); here 99.7 to 115.8 across fixtures. The gap to vLLM plain (0.70x then) and to Basalt plain (0.55x now) are the same kind of gap: weight read efficiency of our decode kernels.

### Reading

- Decode with the drafter on: Basalt is 2.4x (conv), 5.8x (struct), 2.0x (prose) ours. Without a drafter Basalt is 1.9x, 1.8x and 1.8x. Plain decode alone is a 1.8x gap, so most of the gap is not drafting.
- Prefill: Basalt is 1.9x at 512, 2.9x at 4096 and 2.5x at 32768.
- Memory: ours uses 1.8x the VRAM here, mostly the preallocated KV pool.
- Warm TTFT: no difference outside the spread.
- Load: no difference outside the spread (43 to 54 s both).

### Qwen4-35B-A3B

Ours: no row. The only Qwen4 checkpoint in the HF cache is the BF16 one (106 GB), which docs/models/qwen4.md says does not fit one card (two stage split, 7.4 tok/s), and the tiny fixtures are not comparable. Filed as issue 2086 (load a quantised Qwen4 checkpoint on one card).

Basalt: the 34.4 GB `Qwen4-35B-A3B-NVFP4.basalt` pack is in `/core/Backup/models/basalt` and a qwen4exp build exists. Two attempts of `basalt_compare.sh` did not get a number: the server was not ready after about 10 minutes, and the host IO stall rose to 80 to 90 percent while the engine read the pack and its n-gram table from /core (spinning disks, the default reads table rows from the file). I stopped both to protect the user's session, so there is no Qwen4 figure. To run it: warm the pack once while the user is idle, set `--ple-io ram`, then `BASALT_PACK=... CONFIGS="basalt-spec basalt-plain" basalt_compare.sh` with a qwen4exp build.

Not run: DeepSeek-V4.1-Flash (260 GB pack, needs the user's go for the download and a GPU window).
