# Qwen4-35B-A3B (qwen4_moe)

`Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, model_type `qwen4_moe`, text `qwen4_moe_text`) is served by `specs/family-qwen4_exp.kir`, the same family as Qwen3.8-Flash-Next ([qwen4exp.md](qwen4exp.md)), as text only. The family `[match]` lists the `qwen4_moe` architectures and model types; no Rust changed. Reference: transformers 5.27 `models/qwen4_moe/modeling_qwen4_moe.py`, generated from `modular_qwen4_moe.py`.

## Gap list against qwen4_exp

The modular file subclasses every `Qwen4Exp` class unchanged. Comparing the generated `modeling_qwen4_moe.py` with `modeling_qwen4_exp.py` class by class (names mapped), the only code differences are the load key filter (`^mtp\.` instead of `^mtp.*`) and the position of the splitmix constants. The config class adds defaults and two MTP keys. So every difference is in the config values:

| Piece | qwen4_exp | qwen4_moe | Verdict |
|---|---|---|---|
| Layers, hidden, heads | 48, 2560, 24 heads | 40, 2048, 16 heads, 2 KV, head_dim 256 | config only |
| Delta net | 48 value heads | 32 value heads, 16 key heads, dim 128 | config only |
| Experts | 512 top 10, width 640 | 256 top 8, width 512, shared 512, sigmoid shared gate, softmax router with `norm_topk_prob` (new default `True`) | config only |
| Fused expert tensors | `experts.gate_up_proj` [E, 2I, H] | same | config only (`[moe] fused_experts`) |
| Gated residual | `hc_lowrank` 320 | `hc_lowrank` 256, `hc_count` 4 | config only |
| QSA indexer | head dim 128, budget 2048, ratio 4 | same values; the config class now defaults to head dim 256, 4 heads, 1 kv head, budget 2048, ratio 4 | config only (the real config sets 128) |
| n-gram PLE and hash | base 20,000,000, divisible by 128 | base 10,000,000, divisible by 512, 128 shards | config only (`ngram_base`, `ngram_rows` read both keys); hash is `kir::int` over config values |
| PLE layer ids | `[2]` | `[2]` | config only |
| Output gate | `output_gate_type` sigmoid | same | config only |
| mrope | interleaved [11, 11, 10] | same | config only |
| MTP | one `mtp.layers.0`, fc, fc_hidden, mixer | same tensor names; config adds `num_mtp_layers` and `mtp_layer_types` (`full_attention` is renamed `indexed_attention`), read from `mtp_num_hidden_layers` and `mtp.layer_types` | config only |
| Context | 262,144 | 1,048,576 | config only; the QSA select keeps its group scores in global scratch past 47,104 tokens (`[attention.scratch] index_scores`), 262,144 groups at 1 M |
| Vision tower | ignored | `model.visual.*` 333 tensors, `qwen4_moe_vision` | out of scope (`[vision] ignore`, a later slice like #1860) |
| Weights | bf16, FP8 and NVFP4 copies | bf16 base, no `quantization_config` | config only (bf16 path) |

Nothing needs a new kir primitive or pipeline feature, so the engine pieces step has no items.

## Tiny fixture

`tests/fixtures/tiny-qwen4` (and `tiny-qwen4-mtp`) from `scripts/tiny_qwen4.py`, run with transformers 5.27 and CPU torch in a private venv: 4 layers (3 delta net, 1 QSA full attention), PLE on layer 2 with 4 n-gram shards, 8 experts top 2 plus the shared expert (fused `gate_up_proj` as in the real checkpoint), the 4 stream residual, one MTP layer. The script adapts `tiny_qwen4_exp.py`: the transformers model is `Qwen4MoeTextModel`, the n-gram table is written as `shard_N` tensors and joined on load, the indexer mask now comes from `select_compression_indices` (row indices with `-1` padding), and the MTP mask from `create_compression_mask`. Tolerances are the ones of `tiny-qwen4-exp` (1e-3 logits and streams; the reference decode against its own recompute measured 2.1e-5).

## Tests

`crates/specrt/tests/qwen4.rs`: CPU checks that the tiny and the real config resolve to the family (40 layers, 10 full, 256 experts top 8, 512 group indexer, 16 n-gram heads, `hc_lowrank` 256, MTP streamed), the planner counts the real bf16 checkpoint under the 113.6 GB hub size, the plan wraps every block, the loader joins the shards; GPU1 tests (ignored here) for the streams of layers 0, 1 and 3, prefill logits, 4 decode steps and two served slots. The GPU tests have not run: this session had no GPU. Command for the supervisor:

```
~/.agents/bin/gpu-run 1 --min-free 2000 -- cargo test -p inference-bench-specrt --test suite -- qwen4:: --ignored
```

## RadixArk NVFP4 checkpoint (modelopt 0.48.0)

`RadixArk/Qwen4-35B-A3B-NVFP4` writes `hf_quant_config.json` with `producer.name = modelopt` and no `quant_method`, and its `quantized_layers` entries carry no `weight_scale_encoding`. The loader reads the producer name as the method (a rule's `defaults` already fill a missing `weight_scale_encoding`, the missing `quant_method` was what stopped the match), so the entries map to the plain `nvfp4` rule. 40 expert entries are NVFP4 (`mlp.experts`, stored per expert as `gate_proj`, `up_proj`, `down_proj` with `weight`, `weight_scale`, `weight_scale_2`, `input_scale`), one is FP8 (`layers.1.ple.ple_embedding.ngram_embedding`, 128 `shard_N.weight` tensors with one `weight_scale` for the joined table). Everything else is bf16: attention (`self_attn` with the indexer on the 10 full layers, `linear_attn` on the 30 others), the router `mlp.gate`, `shared_expert`, `shared_expert_gate`, the hyper connection mixers, norms, `lm_head`, and the `mtp.*` layer. The vision tower is 333 bf16 `model.visual.*` tensors, ignored. No new kir primitive is needed. Loaded on one 96 GB card (45.6 GB of weights, `max_num_seqs = 2`, 2048 context), greedy `The capital of France is` continues ` Paris. The capital of France is Paris.` and a chat turn answers `Paris`. A family whose spec has hyper connections, a mixer, a gated residual or mlp-only layers is batched only (`Spec::batched_only`). With `max_num_seqs` unset the app engine (`crates/core/src/engine.rs`, `open`) and the server (`manager.rs`, `load`) load it through the serving engine with one slot instead of the single stream engine, and never fall back to the single stream engine on a failure. Test: `a_batched_only_family_loads_through_the_serving_engine_when_parallel_requests_are_unset`. Run through the real server binary with no `max_num_seqs` in the config (2048 context, GPU 1): load 162 s, 45.6 GB of weights, chat answers `Paris`, greedy `The capital of France is` continues ` Paris. The capital of France is Paris. ...`.

## Reference check

No external logit comparison has run yet, so no tolerance is set: the comparison test only asserts what it can justify and prints the measured numbers. A transformers 5.27 reference exists: `crates/specrt/scripts/qwen4_real_reference.py` runs `Qwen/Qwen4-35B-A3B` in bf16 (venv `/mnt/data/supw/ref-venv`, transformers 5.27.0, torch 2.15, `device_map=auto` on GPU1 with `max_memory` 88 GiB) for the prompt `The capital of France is` and 64 greedy tokens, and writes `real.ref.json`, `real.logits.bin` (64 rows of f32 logits) and `real.final.bin` (the last layer stream of the last prompt token). vLLM 0.34.0 in `~/.venv-vllm` has no Qwen4 Moe model and the model card prints no expected output. Both real gates run through `crates/specrt/scripts/qwen4_real_gate.sh <test name>` under `gpu-run 1` after waiting for 47 GB of MemAvailable.

Gates in `crates/specrt/tests/qwen4.rs`:

- `the_real_nvfp4_checkpoint_decodes_deterministically_and_one_slot_agrees_with_two`: structural only. Logits finite, 64 greedy tokens equal across two runs on one slot, and equal between a one slot and a two slot runtime (the request on slot 1), with the max abs logit difference printed for both.
- `the_real_nvfp4_checkpoint_agrees_with_the_transformers_bf16_reference` (needs `QWEN4_REAL_REF_DIR`): prints the cosine of the final stream, the prefill and decode max abs logit differences, teacher forced top 1 agreement and the first divergent free running greedy token. It asserts the prefill top token and teacher forced top 1 at 90 percent or more of 63 positions, the same rule as `real_27b_nvfp4_agrees_with_vllm_greedy_and_logprobs` in `real27b.rs` (`top1 * 10 >= total * 9`). Max abs logit difference has no bound: the NVFP4 quantisation error of a 35B MoE is not known until measured, and the `ERROR_BOUND` of 1e-4 in `fp4_batch.rs` compares a kernel with its own reference, which does not apply to bf16 against NVFP4.

The tiny fixture tolerance is 1e-3 (the reference decode against its own recompute measured 2.1e-5).

## Real load plan

The planner counts 111.0 GB for the text and MTP weights (hub 113.6 GB with the vision tower), so one 96 GB card does not hold it. Two cards (192 GB) hold it with about 80 GB left for KV and activations, so the plan is a two stage split across both cards with no host or NVMe tier; one card plus host RAM also works but is slower. The n-gram table (128 shards joined into one `ple_table`, bf16) sits on the first stage. 
## Real load result (5 Dec, #1952, both cards)

Weights come from `/core/Backup/models/huggingface/hub` (`HF_HUB_CACHE`). The 128 n-gram shards (41.0 GB bf16) are one stored `ple_table`: the loader keeps them as bf16 parts and uploads them part by part into one device buffer, never as f32 (test `the_ngram_table_is_uploaded_in_its_stored_bf16_bytes_and_the_planner_counts_those_bytes`). The planner and the loader agree on TP through the served spec (`fit::as_served` takes the whole served spec, test `the_planner_offers_tp_only_where_the_loader_accepts_it`), the profiles pick fp8 KV only for stock k and v states (`solve::tests::the_profiles_pick_fp8_kv_only_for_stock_states`), and a model folder that is the hub dir lists each snapshot by its repo id.

Server run on both cards (`inference-bench-server --config` with two `[[placement.devices]]`, 90 GiB each), 4096 context, 2 slots:

| Measure | Result |
|---|---|
| Plan | pipeline, GPU 0 layers 0..2 (45.5 GB), GPU 1 layers 2..40 (66.2 GB); MTP off in a pipeline |
| Load time (cold /core) | 285 s (128 s and 138 s weight reads per stage) |
| Host RAM after stage load | 0.56 GB anonymous |
| "The capital of France is" | `The capital of France is **Paris**.`, 8 tokens |
| TTFT | 0.14 to 0.16 s (5 and 36 token prompts) |
| Decode | 7.4 tok/s, 134 ms per step, stage 1 holds 123 ms of it |
| Cards after the run | no process of ours on either card (checked by uuid) |

One card does not hold the model (103.4 GB of weights against 86 GiB after the reserve), and the planner says so instead of failing at upload. TP 2 stays off for qwen4 because the QSA indexer projection is appended, which `tp::supports` refuses.

## Dialog walk (5 Dec, #1952)

`inference-bench-ui` in a private headless sway on lavapipe, model folder set to the hub dir itself, both cards through `gpu-run 0,1`. Max performance showed pipeline GPU 0 layers 0..22 (77.8 GB) and GPU 1 layers 22..39 (32.3 GB), MTP on, 32 requests. The server then placed the same split (`solved placement ... GPU 0 layers 0..22, GPU 1 layers 22..40`), and nvidia-smi showed 46.7 GB and 32.7 GB while the first stages loaded. Low memory first planned fp8 KV and layers 0..23 and 23..39; with the fix it plans f16 KV, MTP off, GPU 0 layers 0..2 (42.3 GB) and GPU 1 layers 2..40 (61.4 GB). The app loaded it in 281 s on GPU 0 + GPU 1 (111.2 GB) and answered `/v1/chat/completions` through its own server, 7.5 tok/s, TTFT 0.14 s, stage busy 15.8 ms and 118.0 ms.

Split A/B at 4096 context, one stream, greedy decode: GPU 0 layers 0..2 and GPU 1 layers 2..40 gave 7.40 to 7.50 tok/s (stage busy 15.8 ms and 118.0 ms per step); GPU 0 layers 0..23 and GPU 1 layers 23..40 gave 7.40 tok/s (79.8 ms and 55.4 ms). The two stage times add up to about 134 ms either way, because one stream runs the stages one after the other, so balancing the layers does not speed up a single stream (it helps only when several requests keep both stages busy). Run to run spread was 7.39 to 7.41 tok/s inside one run. The first stage must hold the 41 GB table: `placement::fit_stage` refuses a prelude layer on any later stage (`hold a prelude layer, which needs the token history only the first stage has`), and the planner then fills GPU 0 up to its free memory.

Peak host memory while loading (VmHWM of the server process at the end of the load) was 16.8 GB, of which the anonymous part was 0.5 GB after each stage load (the rest is mmap'd shard pages that the kernel drops under pressure).
