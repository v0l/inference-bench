# DeepSeek V4

`family-deepseek_v4.kir` extends `family-deepseek_v4_attention.kir` (compressed sparse, heavily compressed and sliding attention) and adds the rest of the model, all from the config and the spec.

| Piece | Where |
|---|---|
| Layer kinds | `compress_ratios` (0 sliding, 4 indexed, 128 compressed), cut to `num_hidden_layers` because checkpoints also list the MTP layer (`[blocks] types_truncate`) |
| mHC | `[hyper]`: `hc_mult`, `hc_sinkhorn_iters`, `hc_eps`, sites `hc_attn`, `hc_ffn`, final collapse `hc_head`; kir rows `hyper_pre`, `hyper_post`, `hyper_expand`, `hyper_head` |
| Router | `sqrtsoftplus` scores (`RouterAct::Sqrtsoftplus`, `MOE_SOFTPLUS`), score bias on learned layers, `tid2eid` hash table on the first `num_hash_layers` |
| Experts | fused `gate_up_proj` and `down_proj`, one shared expert, clamped SwiGLU (`swiglu_limit`) |
| Tensor names | `[tensors]` maps `attn_hc.fn` to `hc_attn_fn` and the head names |

Test: `crates/specrt/tests/v4_model.rs`. The ignored GPU test compares the tiny fixture `tiny-deepseek-v4` (2 layers, 4 experts, one hash layer, one indexed layer) with transformers, prefill max abs 4.8e-4 and equal greedy decode.

Real checkpoints are over one card (V4-Flash 160 GB), so they load through placement with host RAM and NVMe offload. No real checkpoint has been run.

## V4.1 (`deepseek_v41`)

`family-deepseek_v41.kir` extends this family. The checkpoint config nests the text model under `text_config` beside a `vision_config`; the family reads `text_config` and the padded `vision_config` (see `docs/design/vision.md`). Reference: vLLM `vllm/models/deepseek_v41/` (`attention.py`, `compressor.py`, `common/ops/fused_compress_quant_cache.py`, `common/ops/indexer_k_store.py`, `common/engram.py`, `nvidia/model.py`) and `model_executor/kernels/attention/dsa/candidate_blocks.py`. There is no transformers class.

### The math

Notation: token position `p`, layer `l`, `r = compress_ratios[l]`, `rms(v, w) = v / sqrt(mean(v^2) + eps) * w`, `rope_at(v, q)` rotates the trailing `qk_rope_head_dim` channels of `v` in pairs at position `q`. Layers with `r = 0` use the plain rope (`rope_theta`); layers with `r > 0` use the compress rope (`compress_rope_theta`, yarn).

**Attention input.** `qr = rms(wq_a x, q_norm)`, `kv = rms(wkv x, kv_norm)`, `q = rope_at(wq_b qr, p)` per head. Unlike V4 there is no unweighted per head RMS on `q`. `kv` is roped at `p` and written to the layer's own sliding window cache (`sliding_window` tokens).

**Compressor** (only on `kv_source_layer_ids`). `kv_score = [wkv_c x ; wgate_c x]`; ratio 1 has no `wgate_c`. Token group `e` is positions `e r .. e r + r - 1` and closes at its last token `p = e r + r - 1`.

- `r = 1`: `latent_p = rms(wkv_c x_p, norm)`.
- `r = 2`: per channel `d`, `latent_e[d] = rms(sum_j softmax_j(score_j[d]) kv_j[d], norm)` over the two tokens of the group. There is no position bias (V4's `ape`) and no overlap with the previous group.
- The compressed entry is `rope_at(latent_e, e r)` (the group's first position), stored for the group.

**Index keys** (on kv sources): `k_e = rope_at(rms(wk latent_e, k_norm), e r)`, from the pre rope latent.

**Sharing.** A layer with `r > 0` reads the compressed entries and index keys of `kv_src(l) = max{s in kv_source_layer_ids : s <= l}`. Index sources (`index_source_layer_ids`) score: `q_i = rope_at(wq_b_i qr, p)` per index head, weights `w = weights_proj x`, `score(p, e) = sum_h w_h n_h^-1/2 d_i^-1/2 relu(q_i,h . k_e)` over visible entries `e < (p + 1) / r`, keep the `index_topk` best (all visible when there are fewer). Every other `r > 0` layer reuses the selection of `idx_src(l) = max{s in index_source_layer_ids : s <= l}`, so index sources that are not kv sources (24 to 36 on V4.1-Flash) score their own queries against the keys of the kv source below them.

**Candidate blocks.** At `candidate_source_layer_id`, before its own top k, the visible entries are cut into blocks of `candidate_block_size`; a block scores the max of its entries, the block holding the newest visible entry is pinned, and the best `candidate_topk_blocks` blocks are kept. Later index sources set every entry outside those blocks to minus infinity before their top k. Index sources below the candidate source score densely.

**Attention** (`r > 0`): softmax with the learned sink over the own window keys and the selected compressed entries, `kv` used as key and value, scale `head_dim^-1/2`; `r = 0` attends the window only. The output's rope channels are rotated back by `-p`, then `wo_a` per group and `wo_b`, as in V4.

**mHC with a carried pre mix.** The hyper connection math is V4's (`hc_*` sites, Sinkhorn on the comb mix, post `2 sigmoid`), but a sublayer collapses its input with the pre mix of the previous sublayer: attention of layer `l` with the FFN pre mix of layer `l - 1`, the FFN with the attention pre mix of layer `l`, and the first attention with stream 0. The final collapse uses the last FFN's pre mix; there is no `hc_head`.

**Engram** (on `engram_layer_ids`, before the layer's attention mix, on all streams). Token ids go through a compressed map built from the tokenizer (`NFKC, NFD, strip accents, lowercase, collapse whitespace, strip`; a token whose single token decode holds U+FFFD keys by its raw piece), size `engram_compressed_vocab_size`. With `N = engram_max_ngram_size`, multipliers `m_k = 2 numpy default_rng(10007 l).integers(0, max(1, (2^63 - 1) / V_c / 2))[k] + 1`, `k < N`. For order `n = 2 .. N`: `h_n = xor_{k < n} m_k t_{p-k}` (positions before 0 read the mapped `engram_pad_token_id`); head `j` of order `n` gathers row `h_n mod P + O` of the layer's table, where the primes `P` are the primes above `engram_vocab_size - 1` taken in order over (layer, order, head) and `O` sums the earlier primes of the layer. The `(N - 1) engram_n_heads` rows of `engram_head_dim` go through `wkv` to `hc_mult` keys and one value of `hidden_size`; per stream `s`: `g = sum(x_s q_s k_s key_s) rsqrt(mean x_s^2 + eps) rsqrt(mean key_s^2 + eps) / sqrt(hidden)`, `x_s += sigmoid(sign(g) sqrt(max(|g|, 1e-6))) value`.

**DSpark draft (`mtp.*`, in progress #1866).** The `num_nextn_predict_layers` stack is a block parallel drafter, not a chained MTP. A round reads the mean over hc streams of the attention input of `dspark_target_layer_ids` (before the layer), `main_x = main_norm(main_proj(concat))`, and runs one forward over `dspark_block_size` positions (token 0 the last accepted token, the rest `dspark_noise_token_id`) through the stacked hyper connection blocks. Attention keys are the sliding window of `kv_norm(wkv(main_x))` plus the block's own keys, not causal inside the block, with sinks. Logits are the target `norm`, `head` plus a markov bias from the previous drafted token, argmax feeding the next position, and an fp32 confidence head over the hidden and markov embedding. `src/draft_block.rs` is the CPU reference, checked against the torch oracle in `scripts/tiny_deepseek_v41.py` (`tests/cpu/draft_block.rs`). The engine taps the stream mean of the `dspark_target_layer_ids` layers (`hyper_tap` row family, `[hyper] taps` and `tap_rows` from `family-deepseek_v41.kir`, a ring of `sliding_window` rows per slot). The spec reads the drafter as `[mtp.block]` (`mtp_block` in the family: `dspark_block_size`, `dspark_noise_token_id`, `dspark_markov_rank`), which replaces the one layer and hyper refusals; `Spec::block_drafter` returns it and `Spec::speculative` stays off for it. The kir prims are in place: `peers` on `scan_attention` (`specs/v41_block_attn.kir`, block keys visible to every row of the block), and the `markov_bias` and `confidence_head` row families. Their kernels have no CPU path, so `tests/cpu/draft_block.rs` compares a Rust reference of each kernel's semantics with `draft_block.rs`. The runtime runs the round from `Plan.block_draft` (`block_in`, `block_q`, `block_kv`, `block_out`, `block_head` beside the shared hyper and moe ops, `runtime/block_device.rs`, weights from `Checkpoint::block_draft`), on by default and off with `speculative.enabled = false`, and `GpuExecutor` verifies drafts greedily against the main model (`runtime/block_draft.rs`, a wrong draft rolls back to the accepted prefix). It is checked on the tiny fixture on GPU1, next to the live server: `tests/v41_block_draft.rs` (ignored tests) compares the tap ring with `dspark.taps.bin`, every stage of both layers and the draft tokens with the host reference (worst difference 3.5e-6, same tokens in all 4 rounds), and the greedy output with and without the draft, including accept all, reject at 2 and accept none. It is not yet checked on the real checkpoint: the acceptance rate and tokens per second there need their own run.

**DSpark from a `.basalt` pack** (#3879). `[gguf.draft]` in the family names the pack's `dspark/gguf` section; its experts keep their own count, active count and MXFP4 format (`Spec::drafter_moe`) and run in their own kernel module. It is on by default and `[speculative] enabled = false` turns it off. Its experts sit in pages borrowed from the expert cache and go back while drafting measures slower than plain decode (`drafts::WindowChooser`, `Runtime::park_block_drafter`). The two stage pipeline does not run the drafter. Image input is implemented (tower, aligner, span, `bias_vl`, Engram mask) and checked on the tiny fixture on CPU against torch. On the real Flash shards (two stage offloaded layout, 78 GB budget per card, Engram tables from `runtime.offload.table_dir` on NVMe) an `image_url` chat request through the API describes the picture (a red apple, then a yellow banana for a second picture): 199 prompt tokens with 184 vision tokens, ttft 13.1 s warm, 1.36 tok/s decode, stage 0 busy 0.57 s per call and stage 1 0.47 s (against 2.7 to 3.6 s and 0.4 s with the tables on /core). Cold, the first request took 1061 s because it loads the 510 GB through the offload layer.

### In the family

| Piece | Spec data |
|---|---|
| Layer kinds | `compress_ratios` 0 is `sliding`, 1 and 2 are `indexed`; the ratio itself is the layer value `ratio` |
| Compressor | `v41_raw_write` keeps `[kv ; gate]` rows, `v41_pool` (`block_pool` with no position bias and `overlap = 0`) pools each closed group, writes the roped entry to `comp` and the pre rope latent to scratch; only kv sources (`on = "own_kv"`, `[[state]] only = "own_kv"`) |
| Index keys | `v41_ik_proj`, `v41_ik_norm`, `v41_ik_rope` (rope at the group start, `ratio`), `v41_ik_write` into `comp_i` |
| Sharing | `comp@kv_from` and `comp_i@kv_from` bind the slot of the kv source below the layer; index sources run `v41_topk` (`on = "scores"`) and the other layers attend over the `idx` scratch the last index source left |
| Candidate blocks | `v41_topk` (`index_topk` with `candidates`, `block`) writes the `cand` scratch on the candidate source (`cand_mode` 1) and masks later index sources to it (`cand_mode` 2) |
| Attention | `v41_attn` (`scan_attention` over the window plus `[blocks]` with `slot`) on compressed layers, `v4_swa_attn` on sliding layers |
| mHC | `[hyper] carry = true`, `head = ""` |
| Engram | `[prelude]` on `engram_layer_ids`: `v41_engram_hash` (`token_hash` with the map from `[prelude.token_map]`, orders 2 to 4), `v41_engram_gather`, `v41_engram_key`, `v41_engram_value`, `v41_engram_gate` |
| Names | `[tensors]` maps the raw DeepSeek names (`layers.N.attn.wq_a`, `ffn.experts.E.w1`) to the V4 ones |

Test: `crates/specrt/tests/v41_model.rs` on `tests/fixtures/tiny-deepseek-v41` (6 layers: ratios 0, 2, 2, 2, 1, 1; kv sources 1 and 4; index sources 1, 3, 4; candidate source 1 with 3 blocks of 4; Engram on layers 2 and 4 with orders 2 to 4; 2 streams). The reference is `scripts/tiny_deepseek_v41.py`, a plain torch port of the vLLM modules run on the CPU, which also writes the fixture and its word level tokenizer. `scripts/check_v41_reference.py` runs vLLM's own kernels (`fused_save_compress_norm` for ratios 1 and 2, `select_candidate_blocks` and `apply_candidate_mask`, `_hash_ids_kernel`, `_fused_engram_post_wkv_kernel`) on GPU1 against the port: compressor 1e-2 (bf16 latent), the rest equal or 4.8e-7. CPU: the nested config, layer kinds and values, slots of shared state, the stage cut rule, the plan, the module and the token map. GPU1: prefill max abs 3.9e-5 and 32 equal greedy decode steps, and four red checks (no Engram, no candidate blocks, no carried pre mix, the wrong kv source) that each miss by more than 1.3.

Coverage: the architecture and the checkpoint format pass; V4.1-Flash and V4.1-Flash-1017 read SUPPORTED-WITH-OFFLOAD. Format (#1695): the flat rule `fp8` with `weight_block_size [32, 32]` and `scale_fmt ue8m0` reads linears as F8_E4M3 with a `<module>.scale` F8_E8M0 grid (`Checkpoint::block_scale`, decoded to bf16 at load); `[[quantization.expert_block_rules]]` gives `expert_dtype = fp4` the MXFP4 `expert_block`, loaded per expert from I8 `.weight` plus `.scale` (`block_per_expert`, the shared expert requantised to MXFP4). Engram tables with a `.scale` sibling load as `fp8g`: `kir_e4m3(table[i]) * kir_e8m0(table_scale[i / group])` in `v41_engram_gather` (`scale_of` param, `table_group` words). Engram tables of at least `min_bytes` (`[prelude.host."table.weight"]` and `table.scale` in the family) are not uploaded: the loader keeps the mapped shard, and each prelude launch copies only the gathered rows to a staging buffer (`stage_host_rows`, graphs off for such a model). The NVIDIA NVFP4 copies (modelopt NVFP4 experts with `quant_method fp8`, `engram_embed_quant = mxfp4`) are still UNKNOWN-QUANT, #1698. Real shards (#1697): `tests/v41_real.rs` loads a 4 layer cut of Flash and of Flash-1017 (layers 0, 1 with the 98 GB hosted Engram table, 2 at ratio 2, and layer 20 at ratio 1 as layer 3; 64 of 384 experts, built by `scripts/v41_real_subset.py`) and matches a torch reference from the same shard tensors (`scripts/v41_real_reference.py`, shared expert requantised to MXFP4 as specrt does) to 2.6e-5 per layer and 1e-4 on the logits, 6.7 GB peak host memory. Hosted tables are not in the prefetch plan. The attention nodes of the spec replace the stock attention kernels, and the rope kernel takes head_dim 512. Real format tiny fixture `tiny-deepseek-v41-ue8m0` (`tiny_deepseek_v41.py <dir> real`: F8_E4M3 32x32 blocks with e8m0 `.scale`, I8 MXFP4 experts, fp8 table with `[rows, groups]` scales; the reference runs the dequantised weights) is tested in `v41_ue8m0.rs`.

### Decode bound on two cards (V4.1-Flash-1017, issue 1954)

Setup: two stage layout (gpu0 layers 0 to 20, gpu1 20 to 40), 78 GB budget per card, 3,307 expert slots per stage, 24 GB host budget, experts in an NVMe page file, Engram tables of 1017 on NVMe (`models-nvme/deepseek-v4.1-flash-1017-engram`, different bytes from the base copy), greedy, one sequence. The 1017 checkpoint has 49 shards and every blob sha256 equals its Hub blob name.

Measured link and disk (`src/bin/hostbench.rs`, 5 runs):

| Path | Copy or read size | GB/s |
|---|---|---|
| Host to device, pinned | 64 KiB, 1 MiB, 18.9 MB (one expert), 64 MB | 31.5, 54.5, 57.2, 57.3 |
| Host to device, pageable | same sizes | 6.5, 14.6, 19.9, 23.2 |
| NVMe O_DIRECT random, 18.9 MB reads | queue depth 1, 4, 16, 32 | 10.4, 12.5, 11.7, 11.6 |
| NVMe O_DIRECT random, 1 MiB reads | queue depth 1, 4, 16 | 4.9, 11.0, 11.8 |

The 2.3 GB/s assumed in earlier placement configs is far under both the link and the disk. One decode token reads 6 experts in each of 40 layers, 4.51 GB (240 experts of 18.8 MB).

Expert reuse, real trace of 127 decode steps (`scripts/expert_histogram.py`, per stage trace): the top 16 of 384 experts of a layer hold 37 percent of the picks (uniform 4.2), the top 64 hold 71.5 percent, the top 128 hold 90 percent.

Cache policy on the same prompts (stage report after 127 calls):

| Policy | Hit ratio stage 0, 1 | Host to VRAM bytes | Stage busy ms per call (0, 1) | NVMe wait ms per call (0, 1) |
|---|---|---|---|---|
| score (old default) | 0.0001, 0.0007 | 401 GB | 471, 369 | 265, 239 |
| lru | 0.72, 0.73 | 192 GB | 342, 240 | 148, 134 |

`score` promotes only experts whose pages are pinned in host memory, so with the experts on NVMe it never filled the cache. `effective_policy` now falls back to lru when any cached layer is not pinned. Replay of the real trace at 3,307 slots, cold start: lru 0.78 and 0.79, frequency 0.78 and 0.79, held out hotlist 0.85 and 0.90.

Compute per token, measured. The stage busy time contains the router sync wait (`router_wait_ms_per_call`, the host blocked on the previous layers' compute before it can read the router result), so with the lru fallback it is the compute time of the layers: 125 ms on stage 0 and 73 ms on stage 1 per token, 0.2 s in total. nsys of a 25 s decode window (87 tokens, `--trace=cuda`), kernel time per token:

| Kernel | Stage 0 ms | Stage 1 ms | Launches per token (per stage) |
|---|---|---|---|
| `v4_o_group` (grouped o projection) | 39.5 | 40.9 | 20 |
| `v41_engram_key` | 29.6 | 0 | 2 |
| `v41_engram_value` | 28.4 | 0 | 2 |
| `v4_q_matvec` | 8.4 | 8.5 | 20 |
| `hyper_carry_pre` | 5.3 | 5.2 | 40 |
| `moe_up_mx`, `moe_down_mx` | 3.6, 2.0 | 3.7, 2.0 | 20 |
| `v41_topk` | 2.1 | 3.9 | 3 to 5 |
| all kernels | 124.9 | 71.1 | about 480 |

The kernel sum equals the stage compute: nothing is lost to launch gaps (gaps under 20 us total 0.15 ms per token, gaps from 20 us to 1 ms 0.6 ms). The 0.2 s was three head matvec kernels (`v4_o_group`, the two Engram projections and `v4_q_matvec`), which launched 8, 4, 1 and 64 blocks of 128 threads with one thread per output and a serial inner loop over thousands of inputs on a card with 188 SMs. The `head_matvec` row family now runs one warp per output with a shuffle reduction and takes a third grid axis that splits outputs over more blocks (`grid = [heads, rows, 256]` in the family spec). Same weights, same inputs: the tiny fixture on GPU1 matches the torch reference (`v41_model`, 14 passed), per token kernel time falls to 24.3 ms and 25.6 ms (`v4_o_group` 2.0, `v4_q_matvec` 2.5, the Engram projections off the top), and the 96 token request on two cards goes from 27.4 s to 12.6 s (0.13 s per token, 7.6 tok/s) with identical text. What is left per token is `hyper_carry_pre` 5.3 ms, `moe_up_mx` 3.5, `v41_topk` 2.1 to 3.8 and smaller kernels, about 25 ms per stage, 50 ms for two stages. The published four card system at 196 to 227 tok/s spends under 5 ms per token.

Host syncs: the cached expert path reads the router result back once per layer (`router_syncs_per_call` 20 on each stage, 40 per token), each stalling the host until the layer's kernels finish, and only then queues the expert copy and the launches, so the copy cannot overlap the previous layer's compute. The time from the sync returning to the layer's kernels being queued (`load_ms_per_call`) is 55 and 49 ms per token, of which the NVMe read wait is 59 and 53 ms: the load time is the NVMe read.

Bound with compute added, no overlap (what the code does today): time per token is the measured compute (50 ms for both stages) plus the missed bytes over the rate of the tier the miss comes from.

| Hit ratio | Missed GB per token | NVMe at 12.5 GB/s | Pinned host at 57 GB/s |
|---|---|---|---|
| 0.50 | 2.25 | 5.2 tok/s | 9.9 |
| 0.72 | 1.26 | 7.0 | 12.6 |
| 0.90 | 0.45 | 10.5 | 16.3 |
| 0.95 | 0.23 | 12.3 | 17.9 |
| 1.00 | 0 | 20 | 20 |

With every expert resident the same code gives about 20 tok/s, so compute is the first bound on the way to 100 tok/s. The measured 0.13 s per token is the 50 ms of compute plus about 80 ms of waiting for misses at expert hit ratio 0.76 (51,224 hits against 16,020 missed experts on stage 0, the report's `misses` counts five tensor reads per expert). The load and router wait averages in the step report include the cold first request, so only the wall time of the later requests (12.6 s per 96 tokens) is a steady figure. The pipelined server runs without the block drafter (`pipelined serving runs without MTP speculative decoding` in the log, `speculative.enabled` had no effect), so there is no acceptance figure and the with-draft bound is open.

Decode after the lru fallback (two cards, 91 prompt tokens, 96 new tokens, second pass): 38.7 s wall, against 79.9 s with score (first pass, 56.2 s with lru).

Paired runs with the run to run spread (five server sessions alternating new, old, new, old, master; each session loads the model, then answers the same 96 token prompt four times after a warm up; greedy, every answer has the same md5 in all five sessions). Wall seconds per request, mean and range of the four measured requests:

| Arm | Session | Mean | Range within session |
|---|---|---|---|
| master (`score` policy, old matvec) | 5 | 76.5 | 76.3 to 76.7 |
| old (`lru` fallback, old matvec) | 2 | 27.2 | 26.8 to 27.7 |
| old (same binary again) | 4 | 29.7 | 29.6 to 29.7 |
| new (`lru`, warp matvec) | 1 | 12.55 | 12.54 to 12.57 |
| new (same binary again) | 3 | 13.4 | 13.0 to 13.7 |

The A/A control is the same binary in two sessions: old differs by 2.5 s between sessions (9 percent), new by 0.8 s (6 percent), and the in session range is under 1 s. The warp matvec gain is 2.19 times on the means and 1.96 times on the worst pairing (slowest new against fastest old); the `lru` fallback gain is 2.69 times and 2.57 on the worst pairing. Both gains are several times the spread, so both changes stay. Decode rates: master 1.25 tok/s, old 3.4, new 7.4.

Hot set lever (`hot_fraction` 0.5: half of each stage's 3,307 slots filled from a hotlist built from the 127 step trace and never evicted, the rest under lru; four sessions alternating hot, plain, hot, plain, same prompt, same answer md5): hot 15.3 s and 15.4 s per request (range 15.2 to 15.5), plain 12.7 s and 12.7 s (range 12.7 to 12.9). The spread is 0.1 s, the hot set is 2.7 s slower, so it does not pay and `hot_fraction` stays 0 (the option remains, off). The held out replay (`scripts/hotset_replay.py`) had predicted a higher hit ratio at 50 percent reserved (0.84 against 0.74 on stage 0) on the same trace the hotlist came from, so the replay and the live run disagree. The cause was not measured: the replay does not model the scratch slots, the per pass slot cap or the start up copies.

Per tier report: the step report now carries, per stage, `tiers resident_bytes`, `pinned_host_bytes`, `page_file_bytes`, `host_row_cache_hits` and `layer_hit_ratio=[layer:ratio ...]` (tests in `sched.rs`). Resident bytes are slot hits times the expert size, page file bytes are the O_DIRECT reads, pinned host bytes are the rest of the host to VRAM copies.

### Result on two cards (issue 1954)

Same prompts, greedy, one sequence, 96 token request, steady requests of one session (the first request of a session is slower while the row caches warm), 1017 on two RTX PRO 6000, experts on NVMe, Engram tables on NVMe, 3,307 expert slots per stage:

| | Start of the issue | Now |
|---|---|---|
| Decode tok/s | 1.24 to 1.41 (1.23 measured here on master) | 7.4 (12.5 to 13.7 s per 96 tokens, five session spread above) |
| Expert slot hit ratio, stage 0 and 1 | 0.0001, 0.0007 | 0.72, 0.73 on a cold session, per layer 0.91 to 0.96 on stage 1 after the whole run |
| Compute per token, both stages | 0.2 s | about 50 ms |
| Router syncs per token | 40 | 40 |
| Bytes from the page file per generated token, both stages | 5.7 GB (master: 275 and 277 GB per 96 call request) | 0.71 GB (new: 34.3 GB on each stage per 96 call request; a request is one prefill call of 58 tokens plus 95 decode calls, so this slightly overstates the decode figure) |
| Bytes from pinned host memory per generated token, both stages | n/a | 0.04 GB (36.1 minus 34.3 GB of host to VRAM copies per stage per request) |
| Ttft warm | 13.1 s (image request, #1865) | 0.59 s for the 11 token prompts (1 token reply, 3 repeats 0.59 to 0.79 s), 2.9 s for the 58 token agent prompt (first repeat 9.2 s) |
| With DSpark | not served | not served: the pipelined path does not run the drafter |
| Published 4 card system | 196 to 227 tok/s, 705 to 729 tok/s with 8 requests | |

100 tok/s is 13 times away. The measured bound on this machine with the code as it is: 50 ms of compute plus 40 router syncs plus the miss wait, which is the NVMe read at 12.5 GB/s for about 0.71 GB per token, about 57 ms. Compute alone allows 20 tok/s. To reach 100 tok/s the compute per token has to fall from 50 ms to under 5 ms (the published system spends under 5 ms), which needs the remaining kernels (`hyper_carry_pre` 5.3 ms, `moe_up_mx` 3.5, `v41_topk` 2.1 to 3.8 per stage) fused or launched once per step instead of per layer, and the missed experts have to come from memory at 57 GB/s, not from NVMe: 4.51 GB per token at hit ratio 0.95 is 0.23 GB, 4 ms, so a hit ratio near 0.95 from host memory would fit, but 62 GB of host RAM holds under a quarter of the 272 GB of experts. Two more cards would hold the experts the way the published system does (320 GB of compute weights over 384 GB of cards).

Levers tried in the last round, with the same alternating session method:

| Lever | Result | Decision |
|---|---|---|
| Prefetch the next layer's experts from the previous token's picks (device copy overlapping this layer's kernels) | Not built. Replay of the real trace (`scripts/guess_misses.py`, 3,307 slots): of 4,147 and 4,007 misses on stage 0 and 1, none was among the previous token's picks at that layer, which is expected since those picks are resident. The previous token's picks cover 0.25 and 0.28 of the experts a layer needs (`scripts/guess_coverage.py`), and those are the ones the cache already holds. | The guess has no value as a prefetch for the misses. The router result of the same layer is the only predictor, so removing the 40 syncs needs a device side gather of the missing list, not done. |
| 8 I/O threads instead of 4 for the page file reads | base 12.67 and 12.54 s, 8 threads 12.80 and 12.64 s per request, same answer md5 | Not kept, within the 6 to 9 percent spread. 4 threads stay. |
| DSpark round touching the union of 5 positions | Replay of the real trace (`scripts/round_union.py`): a round of 5 needs 20.5 and 19.3 experts per layer against 6 for one token, and misses per token at 100 percent acceptance stay 23 and 21 (one token: 22 and 21). | With the experts on NVMe a 5 position round does not lower the miss bytes per accepted token, so the drafter can only pay through its fewer sequential steps, not through fewer misses. The pipelined path does not run the drafter, so no acceptance was measured. |

### Compute round (issue 1959)

Same setup as above, 26 token prompt, 96 new tokens, greedy, one request at a time after a warm up, every answer has md5 b83ac22e in every session. Seconds per request, four requests per session:

| Arm | Session | Seconds per request |
|---|---|---|
| master | 1, 2 | 19.55 to 19.68, 20.46 to 20.83 |
| shared experts kept on the card | 1, 2 | 11.83 to 11.91, 12.38 to 12.56 |
| `async_gather` on top | 1 | 16.90 to 16.96 |

The A/A spread of the same binary between sessions is 5 percent (master 19.6 and 20.6, shared 11.9 and 12.5), in session under 0.4 s. Resident shared experts: 1.65 times, far outside the spread, kept. The shared expert was copied from the host or the page file on every layer call (20 of the 28 reads per stage 0 call), now it is loaded once per layer and stays in a per layer slot after the cache slots.

`async_gather` (a `moe_gather` kernel writes the router picks to a pinned ring, a host thread stages the missing experts and the layer's slot table on the copy stream, `moe_wait` makes the expert kernels wait on the device): router syncs per call fall from 20.0 to 0.2 and router wait from 25 ms to 1.3 ms, but a request takes 16.9 s against 11.9 s, so it is slower and stays off. The expert reads still start only after the router kernel and the NVMe wait is unchanged (50 ms per call on stage 0, 53 on stage 1) with nothing earlier to hide it behind, while the host thread adds a handoff per layer. The kernels, ring and event ordering are checked bit identical on the tiny fixtures (`device_side_gather_decodes_bit_identically_with_missing_experts`).

Paired window run on two cards (same prompt, greedy, md5 b83ac22e in all 28 requests, mean of the four measured requests per session, seconds per request; session order shared, gather alternating three times, then fused, shared, fused):

| Arm | Sessions | Seconds per request |
|---|---|---|
| shared (the kept code) | 1, 2, 3, 4 | 12.23 (one request at 20.09 s, a stall, left out of the mean 14.2 with it), 12.09, 12.10, 12.03 |
| `async_gather` | 1, 2, 3 | 17.19, 17.30, 16.96 |
| `hyper_pre` single pass (fused) | 1, 2 | 12.26, 12.24 |

The A/A spread of the shared binary over four sessions is 12.03 to 12.23 s (1.7 percent). `async_gather` is 1.41 times slower than shared in all three alternations, far outside the spread, so it stays off. The single pass `hyper_pre` is 12.25 against 12.12 s for shared: not faster, inside the spread, so the change was reverted (`Revert "Fused projection pass in hyper pre"`). The one projection pass saves no time because the layer is bound by the expert miss wait, not by the stage kernel sum (stage busy 43 ms per call on stage 0 and 106 ms on stage 1 in the shared run, of which the NVMe wait is 13 and 67 ms).

The nsys timelines were started for both arms but the profiler wrote no report file (`--trace=cuda,nvtx` under `gpu-run` left no `.nsys-rep`), so there is no per layer timeline. The step report fields stand in for it: router syncs per call 20.0 shared against 0.2 gather, router wait 25 ms against 1.3 ms, NVMe wait unchanged.

Step 2 is not done: fusing `moe_up_mx` and `v41_topk` was not tried, because the shared run shows the kernel sum is not the bound.
