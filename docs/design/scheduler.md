# Scheduler and serving core

The part of specrt that serves many requests at once: the paged KV pool, the scheduler, admission and preemption, the serving thread and the load generator. Options and defaults are the `serve.*` rows of [../generated/engine-options.md](../generated/engine-options.md); the same names are server.toml keys and `inference-bench serve` flags.

## Pieces

| Piece | Where | What |
|---|---|---|
| KV pool | `crates/specrt/src/runtime.rs` (`Layout`, `kv_block_bytes`) | blocks of 16 tokens, block major `[block][attention layer][kv head][16][head_dim]`, K and V pools, one f16 plane in the serving layout (fp8 options in [quantisation.md](quantisation.md)); state kinds from `[[state]]` |
| block tables | `Buffers::block_table` | one row of `max_model_len / 16` entries per slot, host mirror, only changed entries copied |
| recurrent state | `crates/specrt/src/statepool.rs` | conv and delta-net state per slot (157 MB on the 27B) in a virtual range reserved at load, mapped on admission and unmapped on finish, cancel or preemption |
| step interface | `crates/specrt/src/runtime/step.rs` | `prefill_slot` and `decode(rows)`; sampling on the device in `sample_rows` |
| scheduler | `crates/specrt/src/sched.rs` | `BlockPool`, `Scheduler<E: Executor>`, events; no CUDA |
| serving thread | `crates/specrt/src/serve.rs` | `Core` owns the scheduler on its own thread; `Serving` tokenises, submits and detokenises. With `decode_cpu` in the server config the thread pins itself to that CPU once the model is loaded and the vision encode thread is started, so loader and encode threads keep every CPU (`crates/specrt/src/affinity.rs`). `Stats` keeps the step time and token gap histograms twice: the Prometheus buckets and 1% wide buckets from 0.25 ms to 2 s (`step_secs_fine`, `inter_token_secs_fine`) that `/v1/bench` reads for its p99 |
| server | `crates/core/src/serving.rs`, `crates/server` | `ServingTarget` shares one `Core`; `/metrics` from `crates/core/src/metrics_text.rs` |
| load generator | `crates/core/src/loadtest.rs`, `inference-bench loadtest` | open loop Poisson arrivals against any OpenAI compatible URL |

## A step

1. Cancel flags are checked; a dropped SSE stream frees its blocks within one step.
2. Every running decoder decodes. `Runtime::decode` pads rows to the next of `GRAPH_SIZES` (1, 2, 4, 8, 16, 32) and replays one CUDA graph per size; pad rows point at a spare slot and spare block.
3. Prefill budget beside decoders: `(step_cost - 1)` times the measured decode step, times the measured prefill rate, in multiples of 64, at least `min_prefill_tokens`; `itl_target_ms` is an optional absolute cap; a prompt up to `whole_prompt_tokens` is read whole; while a prompt over 2,048 tokens waits or reads, up to `prefill_burst_tokens` per step, at most `max_long_in_flight` such prompts at once. While any stream decodes, a step makes at most `prefill_calls_per_step` prefill calls; a call is at most the engine's chunk (`Executor::chunk_limit`) and, on a hybrid model with the prefix cache, ends at the next state snapshot point, so the longest wait a decoder sees is that many chunks plus the decode step. Running prefills are served shortest remaining first. `stall_budget_ms` with `min_stall_chunk_tokens` caps the chunk by the longest decoder wait. The prefill rate is measured after a stream sync and only from steps of a useful size.
4. With `[runtime] fuse`, decode rows and the prefill chunk run as one batch through every linear (`Runtime::fused_step`), so each weight is read once; attention and the delta-net step stay per kind of row. The fused step is not graph captured.
5. When the model drafts (MTP), `[runtime] fuse_speculate` (on by default) does the same for the speculative step: the verify rows (`k + 1` per decoder) and the first prefill call of the step go through each linear together (`Runtime::fused_speculate`), then the draft head runs on both. It emits the same tokens and drafts as a separate `speculate_k` and `prefill_slot`. When the rows and the chunk do not fit the input capacity, or the chunk is the last one of a constrained prompt, the step falls back to the separate passes.

## Admission and preemption

- Stall watchdog: when requests wait, nothing runs and no sequence has been admitted for as long as the slowest request that finished in the last 10 minutes took (measured per request, no fixed number; nothing happens until one request has finished), the serving thread logs the scheduler state at error level (waiting and running ids, encoding count, free blocks and slots, what admission is blocked on, last step kind and age), fails the waiting requests with `the engine stalled: ...` and counts a trip. The same state is `Stats::scheduler`, served at `GET /v1/debug/scheduler` and shown as a red `stalled for N s` chip on the Serving panel. This is separate from the hung step watchdog (`watchdog_secs`), which fails everything and marks the model for reload.
- A recurrent state that the device refuses is retried once after trimming the CUDA default memory pool (`Executor::reclaim_memory`), because the vision tower frees its large workspaces into that pool and the free memory check then sees it as used.
- A waiting request is admitted when a slot and a recurrent state are free and the pool has blocks for its prompt plus one, plus a 1 percent reserve once anything runs, plus `admit_lookahead` tokens of growth for it and the running rows. A request that can never fit (prompt plus `max_tokens` over the pool or `max_model_len`) is a 400 at submit.
- `Scheduler::admit_until` scans the queue in arrival order and admits everything that fits; a request held for the long prompt cap or for KV is skipped. Full slots, a refused state and a parked sequence that cannot resume end the scan; parked and preempted sequences are never overtaken. A request held for KV blocks the queue again after `max_overtakes` later starts. The long prompt cap counts tokens left after the prefix cache (`PrefixCache::peek`).
- When a decoder needs a block and the pool is empty, the most recently admitted sequence is preempted. With `swap_space_gb` above 0 its KV blocks and state (and MTP pending hidden) go to pinned host memory and come back byte for byte; otherwise it is recomputed from its prompt and generated tokens, without resending streamed tokens.
- `serve.kv_cache_bytes` (server `kv_cache_gb`) fixes the pool; without it the pool takes free memory after weights, states and scratch, minus 1 GB, allocated last so the block count is exact.

Structured output and constrained tool calls compile a grammar (`crates/specrt/src/grammar.rs`) cached per model (`grammar_cache`, default 32); constrained rows decode without speculation. JSON schema objects are strict unless `additionalProperties` allows more.

## Why the defaults

| Default | Reason |
|---|---|
| `max_num_seqs` 8 | single stream decodes at full speed and aggregate still grows at 8 (#598) |
| `step_cost` 3 | no step cost cut the 29k prefill 2x on the 27B (#404) |
| `min_prefill_tokens` 512, `whole_prompt_tokens` 1024 | 1.2k TTFT p95 5 to 6 s at 8 to 20 decoders instead of 35 to 68 s, step p95 2.4 to 3.1x the target (#655) |
| `prefill_burst_tokens` 16384, `max_long_in_flight` 4 | fastest long prefill (29k at 19.3 s); no burst kept both decoder p99 under 0.5 s and long TTFT within 25 percent (#989) |
| `prefill_calls_per_step` 2 | the burst read 8k to 16k tokens in one step, so every decoder waited 1.3 to 2.0 s for each long prompt; 2 calls cut the longest wait to 0.9 s and the decoder wait p99 from 1.66 s to 0.87 s at the same TTFT; 1 call cuts it to 0.47 s but adds 0.34 s to TTFT p50 and 1.2 s to fresh prompt TTFT p95 (#1644) |
| `stall_budget_ms` 0 | any cap while decoders run cost the long mix 2x TTFT p50 (#1007) |
| `swap_space_gb` 0, `admit_lookahead` 0 | recompute until a 27B run shows a win |
| `max_overtakes` 32 | 1.2k TTFT p95 under 0.9 s beside long prompts; a large prompt still starts (#1518) |

Latency profile for chat beside long prompts: `--prefill-calls-per-step 1` (longest decoder wait 0.51 to 0.55 s instead of 0.9 s on the trace below, TTFT p50 3.1 s instead of 2.8 s). The older `--prefill-burst-tokens 384 --min-prefill-tokens 256 --whole-prompt-tokens 256` trades further: decoder ITL p99 0.35 s, 29k prefill 26 s on the 27B.

## Measured state

27B NVFP4, MTP, prefix cache, 8 slots, 26 GB KV, server defaults, desktop GPU1, 28 Nov 2026, master 2bc21c2d, 60 requests at 1/s, 12 clients, 55 percent 1k to 8k word prompts and 45 percent 15k to 30k (`crates/specrt/scripts/admit1518_rounds.sh`, 5 rounds):

| Measure | Value |
|---|---|
| queue wait p50 | 0.05 s |
| TTFT p50 / p95 | 10.8 / 19.5 s |
| long prompt TTFT p95 | 21.5 s |
| decode tok/s per request p50 | 16.9 to 18.5 |
| ITL p95 | 49 ms |
| admission blocked steps | 0 |

Agent trace (#1644): 27B NVFP4, MTP, prefix cache, 8 slots, 26 GB KV, desktop GPU1, 30 Nov 2026, 60 requests, Poisson at 18 a minute, 8 clients, 13k to 18k word prompts (about 16.7k tokens), 40 percent with no shared prefix and the rest 90 percent shared across 2 conversations, 300 to 1,100 output tokens (`crates/specrt/scripts/stall1644_rounds.sh`, vLLM 0.34 with its defaults through `stall1644_vllm.sh`). Decoder wait is the time between two streamed token bursts of one request (an MTP step streams up to 3 tokens at once); ranges are across rounds.

| Measure | master (3 rounds) | calls 1 (3) | calls 2, default (6) | vLLM (2) |
|---|---|---|---|---|
| decoder wait p50 | 43 ms | 43 ms | 43 ms | 27 ms |
| decoder wait p95 | 0.33 s | 0.43 to 0.44 s | 0.72 to 0.75 s | 0.04 s |
| decoder wait p99 | 1.63 to 1.69 s | 0.47 to 0.48 s | 0.87 to 0.89 s | 0.99 to 1.01 s |
| longest wait while anything decodes | 1.90 to 2.00 s | 0.51 to 0.55 s | 0.90 to 0.93 s (one round 2.05 s) | 1.76 to 1.77 s |
| seconds with no token out of about 175 | 36 to 37 | 5 | 5 to 7 | 8 to 9 |
| TTFT p50 | 2.78 s | 3.12 s | 2.79 s | 1.89 s |
| TTFT p95 | 5.46 to 5.90 s | 5.41 to 6.29 s | 5.21 to 5.93 s | 3.08 to 3.17 s |
| decode tok/s per request p50 | 34.0 | 34.1 | 34.4 | 64.1 |
| generated tok/s | 206 to 212 | 207 to 210 | 208 to 214 | 255 |

Where vLLM still wins: a plain decode step of 8 rows with MTP is 43 ms here against its 27 ms, so its median wait, per request decode speed and TTFT stay ahead. It has no per call cap, so its own p99 wait is 1 s.

Fused speculative step on the same trace (#1674), 30 Nov 2026, 6 interleaved pairs with `fuse_speculate` off and on, the off rounds serving as the A/A control; medians with the range across rounds:

| Measure | split (6) | fused, default (6) |
|---|---|---|
| fused steps per run | 0 | 198 to 214 |
| mixed step p50 | 652 ms (651 to 655) | 638 ms (637 to 641) |
| plain decode step p50 | 40.6 ms | 40.5 ms |
| decoder wait p95 | 0.674 s (0.657 to 0.680) | 0.647 s (0.638 to 0.674) |
| decoder wait p99 | 0.777 s (0.772 to 0.781) | 0.765 s (0.747 to 0.767) |
| TTFT p50 | 2.66 s (2.61 to 2.72) | 2.55 s (2.35 to 2.63) |
| TTFT p95 | 4.77 s (4.33 to 5.27) | 4.36 s (4.15 to 4.96) |
| fresh prompt TTFT p95 | 5.37 s | 5.34 s |
| generated tok/s | 228 (215 to 230) | 232 (231 to 247) |

The fused arm had the lower decoder wait p99 in all 6 pairs and the lower TTFT p95 in 5. The A/A spread of the split rounds is 0.009 s on the p99 wait and 0.94 s on TTFT p95. Each arm had one round with a single step of 4.6 to 8.5 s while other jobs loaded the host.

## Engine process

Set `engine_process = true` in the server config to run the engine in a child process (the same executable started with `--engine-child`). The child holds the CUDA context and talks to the app over JSON lines on stdin and stdout (`crates/core/src/child.rs`). It sends a heartbeat carrying the engine failure flag, stats and props. When the watchdog trips, the child exits or the heartbeat stops for 10 s, the app kills the child, answers in-flight requests with 503, starts a new child and reloads the model; requests wait for the reload. Restarts are counted in `inference_engine_restarts_total`.

Without `max_num_seqs` (single sequence) the app runs its own watchdog on the child: with a request in flight and no streamed output for `watchdog_secs` (four times that before the first piece, to cover prefill), it kills and restarts the child the same way.

IPC cost on qwen3-0.6b, desktop GPU1, 28 Nov 2026, 512 greedy tokens per request, mean of 3 runs, serving mode: batch 1 is 2.458 ms per step in process and 2.459 ms in the child (+0.05%); batch 8 is 2.550 and 2.553 ms (+0.11%). The fake child alone costs 1.0 us per token step at batch 1 and 6.3 us at batch 8 (`cargo test --release -p inference-bench-core --test suite child::ipc_cost -- --ignored --nocapture`).

Stuck kernel check: `debug_engine_stall_after_tokens = 1` beside `engine_process = true` makes the first child launch a CUDA kernel that never finishes after its first streamed piece. Restarted children start without the hook. On GPU1 with qwen3-0.6b and `watchdog_secs = 5`, the stuck kernel held the card at 100% util in both modes. Single sequence: 503 at 5.1 s. Serving with `max_num_seqs = 8`: 503 at 6.2 s. Each time the child (2538 MiB single, 3114 MiB serving) was killed and its VRAM came back. A new child reloaded in 0.5 s, the next request and 8 concurrent ones answered 200, and `inference_engine_restarts_total` read 1.

## Tests

`crates/specrt/src/sched.rs` unit tests (leaks, preemption on a fake executor, admission, the load tables `print_load_table` and `print_sweep_table`), `crates/specrt/tests/serving.rs` (shuffled block tables, mixed length decode, 64 sequences with preemption, streaming and cancel), `fused.rs`, `statepool.rs`, `crates/server/tests/serving.rs`.

```
inference-bench loadtest --url http://127.0.0.1:8080 --model qwen3.8-27b \
    --requests 200 --rate 2 --clients 32 --mix 0.6:1k-8k,0.3:8k-32k,0.1:32k-128k --output 128-1024
```
