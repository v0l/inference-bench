# Linear attention, attention and long context

Hybrid models (Qwen3.5 and 3.8, Qwen3-Next, Kimi Linear, the Mamba hybrids) mix full attention layers with recurrent ones. This doc covers the gated delta-net layer, the attention kernels and long context. Described mixers (Mamba2, KDA) are spec only, see [kir.md](kir.md).

## Gated delta-net

Spec, for example `crates/specrt/tests/fixtures/qwen3.8-27b.toml`:

```toml
[layers]
count = 64
pattern = ["linear", "linear", "linear", "full"]

[attention]
kind = "gqa"
heads = 24
kv_heads = 4
head_dim = 256
qk_norm = true
output_gate = true
rotary_dim = 64

[linear_attention]
kind = "gated_delta_net"
key_heads = 16
value_heads = 48
key_head_dim = 128
value_head_dim = 128
conv_kernel = 4
numerics = "exact"
```

`norm.unit_offset` stores RMSNorm weights as `w - 1`; `attention.output_gate` doubles `q_proj` to `[query, gate]` per head; `rotary_dim` rotates only part of each head. `validate` refuses value heads that are not a multiple of key heads, head dims that differ or are not a multiple of 32 up to 128, a conv kernel outside 2 to 8, and a layer count that is not a multiple of the pattern.

Per token per linear layer: one `in_proj` GEMM over `[qkv | z | b | a]`; causal depthwise conv over qkv then SiLU; L2 normalised q and k (q scaled by `1/sqrt(dk)`); `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`; the delta rule on an f32 state per value head (`S = exp(g) S; S += k (beta (v - S^T k))^T; o = S^T q`); gated RMSNorm `norm_w * rmsnorm(o) * silu(z)`; `out_proj` into the residual. Kernels are in `crates/kir/src/cuda/linear/`.

- Decode: `gdn_conv_step`, `gdn_step` (the recurrent form, one block per value head, state slice in registers).
- Prefill: five plan ops, each with its own signature (`signature.rs`, `Signer::gdn_prefill`), so the fusion engine sees the row ops between the projections and the scan:

| Op | Reads | Writes | Kernels |
|---|---|---|---|
| `GdnConv` | `lin`, conv weight, conv state | `delta mix`, conv state | `gdn_conv_prefill`, `gdn_conv_keep` |
| `GdnQkNorm` | `delta mix` q and k | `delta qn`, `delta kn` (L2 norm per 128 column head) | `delta_qk_norm` |
| `GdnGates` | `ba`, `A_log`, `dt_bias` | `delta g`, `delta beta` | `delta_gates` |
| `GdnScan` | `delta qn`, `kn`, `mix`, `g`, `beta`, ssm state | `delta o`, ssm state | `gdn_chunk_prep`, `gdn_chunk_scan` |
| `GdnGatedNorm` | `delta o`, `lin` z | `gdn planes` (RMS norm per head times the gate) | `delta_gated_norm` |

  `delta_qk_norm`, `delta_gates` and `delta_gated_norm` are `group_map` descriptions in `crates/specrt/specs/`, bound to the spec by `codegen::delta_symbols` (head width, offsets, the output gate `silu` or `sigmoid`); they give the same bits as the hand kernels they replaced. A `group_map` whose block is as wide as its group lowers to one element per thread with the loads held in registers, and two plane stores of neighbouring columns become one `split_store2`.
- The scan: chunk 64 in the WY form, the same algorithm as flash-linear-attention `chunk_gated_delta_rule`. `gdn_chunk_prep` (all chunks in parallel: cumulative g, the strictly lower `A`, block merged inverse `(I - A)^-1`, `u`, `w`, masked intra chunk qk) and `gdn_chunk_scan` (sequential over chunks, 32 state columns per block). Products run on tensor cores. Prep publishes a per (chunk, head) ready flag with a release store of the call's epoch; the scan waits on the flag before it reads each chunk, so it runs beside prep on a top priority side stream and starts on chunk 0 while later chunks are still being prepared. The runtime only does this when one wave of scan blocks plus a prep block fit an SM together (`scan_beside_prep`, from the kernels' registers and shared memory); otherwise both run in order on the main stream and the flags are already set. Scans on side streams are chained through one event per device (`launch::one_spinner_per_device`), so two runtimes on the same card never hold two spinning scans that together crowd out the prep blocks they wait on. The result is bit identical either way.
- Verify and commit for MTP: [mtp.md](mtp.md).

The fusion dry run (`inference-bench kernels --plan --phase prefill --tokens 4096 --fusion`) on the 27B NVFP4 spec now groups `delta conv + delta qk norm` (`Epilogue`: a 256 thread conv block holds two whole 128 column heads), `lin_ba + delta gates` (`Epilogue`) and `delta gated norm + lin_out quant` (`Light`: both read whole rows of 6,144), 21 launches per linear layer to 12 (15 when the delta rule was one opaque op). It keeps apart `lin_in -> delta conv` and `delta rule prep -> delta rule` (`Rows`: they read earlier token rows), and `delta rule -> delta gated norm` (`Footprint`: a scan block owns 32 of a head's 128 columns), which `fusion_plan.rs` `delta_net_prefill_row_ops_fuse_with_their_neighbours` checks. The `fuse` pass compiles the planes prefill plan too, and two of those groups now launch as one kernel each, built by kir join passes over the `group_map` descriptions (no hand fused text):

  - `delta_conv_qk_norm`: `kir::group::join_groups` runs `delta_conv` (`conv` stage: the history window over earlier token rows of `lin`, then the conv state) as a 256 thread block, syncs, and hands each block's two 128 column heads to `delta_qk_norm`. The head sums use `kir_group_sum`, the warp order of `kir_block_sum` over each 128 thread half, so qn and kn keep their bits. `gdn_conv_keep` still runs after it.
  - `delta_gated_norm_quant`: `kir::group::join_rows` runs the 48 heads of `delta_gated_norm` as 64 thread groups of one 1,024 thread row block, then `act_quant_fp8_token` (`planes_load`, a block max, the scale `amax / 448` put once per row, `e4m3` pair stores) over the same row. The `lin_out` GEMM then reads that fp8 row and scale straight away; the GEMM's own `quant_rows_fp8_token` launch is gone. Only for per token fp8 `lin_out` (`codegen::delta_quant_joins`).

  Both joins are off by default: `[runtime] delta_joins = true` turns them on (`compile::Options::with_delta_joins`), because nsys shows them no faster than the two kernel path (#1749 tunes them; the switch goes on by default once a paired A/B shows 5 percent or better).

  `delta_join.rs` checks the plan, the kernel text and, on a GPU, that both joined kernels give the same bits as the kernels they replace. `lin_ba + delta gates` still runs as two launches.
- `[runtime] chunked_scan` (on) reads long prompts through described recurrent mixers with tensor core chunk kernels.

The conv window and state live in the state pool beside the KV cache, so the KV pool holds only the full attention layers (16 of 64 on the 27B). The state is 151 MB per sequence on the 27B and is reset at the start of each sequence.

`[linear_attention] numerics`:

| Value | Chunk products | Allowed |
|---|---|---|
| `exact` (default) | hi/lo bf16 split, three MMAs per tile | always; checkpoint configs and the exact specs are always exact |
| `act` | single bf16 operands, f32 accumulate, on the products in `act_products` | only with `act_quant` on |

`act_products` names the products `act` rounds, default `["ws", "qs"]`: `kk` (K K^T), `qk` (masked Q K^T), `wy` (the inverse times v beta and k beta exp(g)), `ws` (scan `w S` and the bf16 state planes), `qs` (scan `q S`), `av` (scan `Aqk v'` and the bf16 `v'` planes), `kv` (state update `k^T v'`). Products left out stay exact. The default keeps only the scan products whose error does not carry into the state; `kv` (the state update) passes the gate alone but stays exact so the rounding never accumulates across chunks. `kk`, `qk`, `wy` and `av` each miss the vLLM gate on the NVFP4 act spec alone (#1559):

| `act_products` | teacher forced top-1 of 1,280 | KL mean | prep + scan per layer at 4k (synthetic) |
|---|---|---|---|
| exact | 1,219 | 0.01327 | 1.34 ms |
| `kk` | 1,204 | 0.01572 | |
| `qk` | 1,216 | 0.01422 | |
| `wy` | 1,216 | 0.01276 | |
| `ws` | 1,219 | 0.01265 | |
| `qs` | 1,222 | 0.01292 | |
| `av` | 1,216 | 0.01479 | |
| `kv` | 1,225 | 0.01287 | |
| `ws`, `qs` (default) | 1,221 | 0.01288 | |
| `ws`, `qs`, `kv` | 1,218 | 0.01286 | 1.01 ms |
| `ws`, `qs`, `kv`, `wy` | 1,210 | 0.01259 | |
| all seven | 1,207 | 0.01353 | 0.81 ms |

The gate is top-1 at least 1,217. KL mean stays above 0.0126 for every set but `ws` alone, so `act` is still off in every checked in spec.

The merge levels of the inverse do not take bf16 MMAs: hi/lo split products in place of the f32 scalar merge move only 4.5e-6 on the synthetic layer but drop the exact path to top-1 1,208 and KL 0.01467 on the real 27B. The inverse stays scalar f32.

The chunk layout was measured against the alternatives on `gdn_speed` at 4,096 tokens (exact, per layer, #1572): 32 token chunks halve prep (0.62 ms) but double the scan (1.17 ms, twice the sequential steps); 16 state columns per scan block double the blocks and slow the scan to 0.91 ms; L2 prefetch of the next chunk in the scan and building the scan's `q` and `k` operands from `qn` and `kn` instead of prep's fragments (prep 0.61 ms, scan 1.72 ms) are both slower. FLA's split into separate intra and inter chunk kernels writes the per chunk states and `v'` to memory, which this layout keeps on chip.

Prep writes `qe` and `kt` as one whole mma fragment record per thread (`gdn_frag_rec`, two 16 byte stores) and `w` and `u` as row pairs (`gdn_frag_put_rows`, `float2`), so its stores fill whole sectors; at 4k this took prep from 0.71 to 0.64 ms and the overlapped pair from 1.21 to 1.08 ms on `gdn_speed` (#1632). Measured and not kept (#1632): starting the scan after a first launch of 2 to 56 prep chunks (within 2 percent of one launch); `w` and `u` in two passes over `T` (prep 0.80 ms); and moving the scan's `q S` and `Aqk v'` off the sequential path. Dropping those two products altogether only takes the overlapped pair from 1.08 to 0.99 ms, while handing each chunk's state to another kernel writes and reads 200 MB of state planes per layer, and a second warp group in the scan block doubles its threads at the scan's 226 registers, which no longer fits beside a prep block, so the overlap would be lost.

The chunked state equals the recurrent state to 1.5e-5 and prefill then decode gives the logits of one long prefill to 3e-5; it is not bit identical because the two forms sum in a different order.

### State dtype

`[runtime] ssm_dtype` (default `f32`; `f16` or `bf16`, also "delta-net state type" in the load dialog) stores the recurrent state in 16 bits. All arithmetic stays f32; the kir lowering only converts on load and store (`prim.rs` `St`) in `gdn_step`, `gdn_verify`, `gdn_commit` and `gdn_chunk_scan`. The conv window and the MTP logs stay f32. The state pool, `state::sequence_bytes`, the fit, snapshots and parking follow the dtype: on the 27B the state is 75.5 MB per sequence instead of 151 MB (81.4 against 156.9 MB with the conv window). The prefix cache namespace includes the dtype. `tests/fixtures/qwen3.8-27b-nvfp4-f16-state.toml` is the 27B NVFP4 spec with `f16`.

Drift against the f32 state on the real 27B NVFP4: 512 prompt tokens, then 16,384 teacher forced decode steps (`real27b.rs` `real_27b_16_bit_delta_net_state_drift_over_16k_tokens`):

| tokens | f16 mean KL | f16 top-1 | bf16 mean KL | bf16 top-1 |
|---|---|---|---|---|
| 512 to 4,608 | 1.8e-5 | 0.998 | 8.7e-4 | 0.989 |
| 4,608 to 8,704 | 9.4e-5 | 0.996 | 2.5e-3 | 0.979 |
| 8,704 to 12,800 | 2.1e-4 | 0.995 | 3.8e-3 | 0.976 |
| 12,800 to 16,896 | 2.1e-4 | 0.996 | 4.0e-3 | 0.970 |

The test bounds each quarter at mean KL 1e-3 and top-1 0.99 for f16, 1e-2 and 0.96 for bf16. Free greedy after 16.9k tokens matches f32 for 6 of 128 tokens with either dtype, then branches at a near tie. f16 drifts about 20 times less than bf16 for the same bytes, so use f16.

Turn it on for MTP batches of 32 sequences or more, where it wins (below). At batch 16 and under the gain is inside the noise. Leave it off when matching an f32 reference.

Speed with f16 against f32 (GPU1):

| Measure | f32 | f16 |
|---|---|---|
| `gdn_step` x 48 at 32 rows, synthetic layer | 6.48 ms | 3.40 ms |
| `gdn_step` x 48 at 32 rows, in the 27B | 4.63 ms | 3.16 ms |
| `gdn_verify` x 48 per MTP round at 32 sequences, in the 27B | 7.65 ms | 6.45 ms |
| `bench --ab --rounds 6` MTP batch 32 | 875.6 tok/s | 930.5 tok/s (+6.3%, PASS) |
| `bench --ab --rounds 6` MTP batch 16 | 835.5 tok/s | 829.2 tok/s (no difference) |

`gdn_step` runs at the copy ceiling, so 16 bits cannot reach 2.5 ms at 32 rows: one read and one write of 32 x 75.5 MB is 3.28 ms at the 1,472 GB/s copy probe. `gdn_verify` is bound by its per row reductions and barriers, so halving its bytes saves 15 to 30 percent, not half.

## Attention kernels

`kir::attention` families ([kir.md](kir.md)): `RopeKv` (qk norm, rope, KV write in bf16 or fp8), `SplitDecode` (single stream decode on targets without tensor cores), `FlashLegacy` (scalar prefill), `FlashMma` (tensor core prefill, online softmax, Q norm and rope in the kernel, 64 query rows and 16 key tiles above head dim 128 so it fits 99 KB) and `GroupedDecode` (batched decode, verify, and the single row step).

`batch_decode_attention` runs one block per (KV head, verify group, split): the group's GQA heads times its rows form one query tile, so each KV page is read once per sequence. `mma.m16n8k16` in fp16 with hi/lo Q and P keeps the result within 4e-6 of an f64 reference. Each 16 row tile is split over head_dim across `decode_dim_split(head_dim)` warps, the smallest of 1, 2, 4, 8 that keeps the Q fragments and accumulators per warp within `DECODE_FRAGMENT_REGS` (64) registers (4 at head dim 256, 2 at 128); the warps add their QK partial scores through shared memory and each keeps its slice of the output, so the head dim 256 kernel no longer spills. K and V tiles of `DECODE_KEYS` (16) keys go through shared memory in `DECODE_STAGES` (2) cp.async stages; a split covers at least `DECODE_CHUNK_MIN` keys and is doubled until the grid fits one wave of the card or reaches `DECODE_CHUNK` (256), and further while `splits` chunks do not cover the length. Batches use at most `DECODE_MAX_SPLITS` (64) splits; the single row step (`StepAttention` on a tensor core target) launches the same kernel for one sequence with `decode_step_splits(max_ctx)`, up to `DECODE_STEP_SPLITS` (256), and `decode_step_combine` writes the f32 row the GEMV path reads. The combines (`batch_decode_combine`, `decode_step_combine`) take one block of `DECODE_COMBINE_WARPS` warps per head and 64 dims: the split weights are computed in parallel and the warps share the splits. A row gives the same bits alone or in its verify group when both pick the same chunk. Constants are in `crates/kir/src/attention.rs`; 3 stages and 32 key tiles lost to occupancy and registers at head dim 256 (#617).

Sliding windows, soft caps, query scales and per layer rope bases come from the spec. Variant attentions (sinks, chunked masks, MLA, DSA, compressed sparse attention) are described kernels.

## YaRN context extension

`spec::yarn_inv_freq` and `Spec::rope_constants` follow transformers' `_compute_yarn_parameters` (the ramp between the `beta_fast` and `beta_slow` correction dims, the attention factor, only rotated dims, composes with interleaved mrope). The constants are baked into the kernels. A checkpoint that declares YaRN gets it from its config; others can opt in:

```toml
[runtime]
rope_extension = { type = "yarn", factor = 4 }
```

It multiplies `max_position_embeddings`, which the serving `max_model_len` check and the load dialog follow. Off by default because it changes short context numerics; refused when the model already declares rope scaling; part of the prefix cache namespace. Dynamic YaRN is not supported.

KV on the 27B per token: 64 KiB in f16, about 33 KiB in fp8; 64 and 33 GiB at 1,048,576 tokens.

## Measured state

27B NVFP4, desktop GPU1:

| Measure | Value | Source |
|---|---|---|
| prefill delta-net kernels at 4,096 tokens, exact | 106.8 ms over 48 layers (prep 46.4, scan 36.5) | #1559, 28 Nov 2026 |
| prep and scan wall time at 4,096 tokens, exact, scan beside prep | 64.2 ms over 48 layers, against 71.4 ms before prep wrote whole fragments and vector rows (nsys, 2 rounds each) | #1632, 30 Nov 2026 |
| other delta-net prefill kernels at 4,096 tokens | `delta_conv_qk_norm` 12.5 ms (was `gdn_conv_prefill` 11.0 + `delta_qk_norm` 2.7), `delta_gated_norm_quant` 10.3 ms (was `delta_gated_norm` 7.3 + the `lin_out` share of `quant_rows_fp8_token` 2.5), `delta_gates` 0.3 ms; delta-net kernels through `lin_out` 194.0 ms per prompt against 194.7 and 195.9 for two old runs, prefill 7,025 tok/s against 6,997 and 6,944 (nsys, 5 prompts each, `nsys_gdn_prefill.sh`, GPU1) | #1689 |
| the same, `numerics = "act"` with `ws`, `qs`, `kv` (before `kv` left the default) | 86.5 ms (prep 39.9, scan 21.7) | #1559 |
| prefill tok/s at 4k / 32k / 128k | 6,139 / 4,932 / 2,899 | #1517 |
| `batch_decode_attention` at 12 x 32k inside the model | 85 percent of the 1,640 GB/s read ceiling | #617 |
| decode at 1 x 128k, MTP k = 2 | 77 tok/s | #617 |
| aggregate decode at 12 x 32k | 559 tok/s | #646 |

At 12 x 32k the round is bound by weights, bf16 KV and the recurrent state: about 31 ms at 1,640 GB/s against 56 ms measured; fp8 KV halves the KV term.

## Tests

`crates/specrt/tests/linear.rs` (tiny Qwen3.5 fixtures against transformers: decode, chunked prefill, state hand off, 1e-3 activations and 1e-4 states), `ssm_dtype.rs` (16-bit state against f32, snapshots, MTP identity, 16k on the tiny 27B fixture), `tiny27b.rs` (chunked against recurrent over 16k), `decode_attention.rs` (the kernel against f64 across splits, lengths 1 to 16,397, verify groups, the 122B GQA 32/2 shape), `gdn_speed.rs` and `flash_speed.rs` (timing), `yarn.rs` (tables against `tests/fixtures/yarn_reference.json`, 1M positions on GPU), `real27b.rs` needle tests at 500k and 1M. References: `crates/specrt/scripts/reference.py tiny <fixture> <dir> [256]`, see [../guides/testing.md](../guides/testing.md).
