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
## Real load result (5 Dec, #1917, both cards, GLM stopped by the user)

Download: `HF_HUB_CACHE=/core/Backup/models/huggingface/hub hf download Qwen/Qwen4-35B-A3B`, 113.6 GB in 33 shards plus tokenizer files, about 16 min on /core (3.1 TB free before). The load dialog lists it through a symlink in `~/.cache/huggingface/hub` to the /core hub folder (a model folder pointing at the hub dir itself gives a mangled id).

The repo ships `tokenizer.json` only under `tokenizer-compat/`; `find_in_snapshot` now looks there too (test `find_in_snapshot_reads_the_tokenizer_compat_folder`).

The real load did not reach serving. Dialog journey in headless sway on lavapipe, read from screenshots:

| Step | Result |
|---|---|
| Models page, search Qwen4 | one card, 105.8 GB, `Qwen4MoeForConditionalGeneration`, BF16, context 1,048,576, runs here |
| Load dialog, max performance | plans TP 2 on both cards, 36.5 GB each, 187.9 GB free; load fails: `tp does not split appended attention projections yet` |
| Load dialog, low memory | plans one card, 64.9 GB on GPU 0; load fails: `fp8 KV needs the stock k and v states` |
| Low memory with FP16 KV | plans 65.0 GB on GPU 0; load fails after about 6 min at 2.7 GB used: `CUDA_ERROR_OUT_OF_MEMORY`, log `device weights allocation of 0 bytes failed; gpu0 free 98.4 GB` |

The last failure is the n-gram table: 41.0 GB of the 113.6 GB are `ngram_embedding` shards, and `Checkpoint::ple_head` reads them as f32 and `upload_ple` uploads f32, so the table is about 82 GB on one stage while the planner counts bf16. Filed as #1952 with the other two gaps. No prompt was sent, so there are no TTFT or decode numbers; the tiny fixture result stays the numeric proof (a transformers run of this size does not fit on CPU). `nvidia-smi --query-compute-apps` showed no process of ours on either card after each failure; GLM was not restarted (the user's call).
