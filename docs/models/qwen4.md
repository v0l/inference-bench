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
~/.agents/bin/gpu-run 1 --min-free 2000 -- cargo test -p inference-bench-specrt --test qwen4 -- --ignored
```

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
