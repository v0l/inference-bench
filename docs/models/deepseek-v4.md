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

**DSpark draft (`mtp.*`, in progress #1866).** The `num_nextn_predict_layers` stack is a block parallel drafter, not a chained MTP. A round reads the mean over hc streams of the attention input of `dspark_target_layer_ids` (before the layer), `main_x = main_norm(main_proj(concat))`, and runs one forward over `dspark_block_size` positions (token 0 the last accepted token, the rest `dspark_noise_token_id`) through the stacked hyper connection blocks. Attention keys are the sliding window of `kv_norm(wkv(main_x))` plus the block's own keys, not causal inside the block, with sinks. Logits are the target `norm`, `head` plus a markov bias from the previous drafted token, argmax feeding the next position, and an fp32 confidence head over the hidden and markov embedding. `src/draft_block.rs` is the CPU reference, checked against the torch oracle in `scripts/tiny_deepseek_v41.py` (`tests/cpu/draft_block.rs`). The engine taps the stream mean of the `dspark_target_layer_ids` layers (`hyper_tap` row family, `[hyper] taps` and `tap_rows` from `family-deepseek_v41.kir`, a ring of `sliding_window` rows per slot). The spec reads the drafter as `[mtp.block]` (`mtp_block` in the family: `dspark_block_size`, `dspark_noise_token_id`, `dspark_markov_rank`), which replaces the one layer and hyper refusals; `Spec::block_drafter` returns it and `Spec::speculative` stays off for it. The kir prims are in place: `peers` on `scan_attention` (`specs/v41_block_attn.kir`, block keys visible to every row of the block), and the `markov_bias` and `confidence_head` row families. Their kernels have no CPU path, so `tests/cpu/draft_block.rs` compares a Rust reference of each kernel's semantics with `draft_block.rs`. The runtime does not run the draft round yet.

**Not served:** the DSpark draft in the runtime. Image input is implemented (tower, aligner, span, `bias_vl`, Engram mask) and checked on the tiny fixture on CPU against torch; the GPU run and the real shards are not verified yet.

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
