# DeepSeek V4

`family-deepseek_v4.toml` extends `family-deepseek_v4_attention.toml` (compressed sparse, heavily compressed and sliding attention) and adds the rest of the model, all from the config and the spec.

| Piece | Where |
|---|---|
| Layer kinds | `compress_ratios` (0 sliding, 4 indexed, 128 compressed), cut to `num_hidden_layers` because checkpoints also list the MTP layer (`[blocks] types_truncate`) |
| mHC | `[hyper]`: `hc_mult`, `hc_sinkhorn_iters`, `hc_eps`, sites `hc_attn`, `hc_ffn`, final collapse `hc_head`; kir rows `hyper_pre`, `hyper_post`, `hyper_expand`, `hyper_head` |
| Router | `sqrtsoftplus` scores (`RouterAct::Sqrtsoftplus`, `MOE_SOFTPLUS`), score bias on learned layers, `tid2eid` hash table on the first `num_hash_layers` |
| Experts | fused `gate_up_proj` and `down_proj`, one shared expert, clamped SwiGLU (`swiglu_limit`) |
| Tensor names | `[tensors]` maps `attn_hc.fn` to `hc_attn_fn` and the head names |

Test: `crates/specrt/tests/v4_model.rs`. The ignored GPU test compares the tiny fixture `tiny-deepseek-v4` (2 layers, 4 experts, one hash layer, one indexed layer) with transformers, prefill max abs 4.8e-4 and equal greedy decode.

Real checkpoints are over one card (V4-Flash 160 GB), so they load through placement with host RAM and NVMe offload. No real checkpoint has been run.

## V4.1 (`family-deepseek_v41.toml`, extends this family)

The family reads the nested `text_config` and ignores `vision_config`. Loading is refused with a named message (#1646) until the gaps below are in the spec; `[[refuse]]` fires on `candidate_topk_blocks` and `engram_max_ngram_size`.

| Key | Needed |
|---|---|
| `kv_source_layer_ids`, `index_source_layer_ids`, `candidate_source_layer_id` | layers read another layer's KV and index state |
| `candidate_topk_blocks`, `candidate_block_size` | block candidate selection before the indexer |
| `engram_*` | n-gram memory, compare the n-gram embeddings of the Hy4 prelude |
| `compress_ratios` 1 and 2 | other compression ratios than 4 and 128 |
| `num_nextn_predict_layers` 3, `dspark_*` | multi token heads |
