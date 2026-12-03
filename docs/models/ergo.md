# Amazon Ergo (ErgoForCausalLM)

`Amazon-FMR/Ergo`, released 1 Dec 2026: 64 layers, hidden 8192, 256 routed experts (8 per token) in MXFP4, 626 GB in 65 shards. Status: refused (`model_type ergo is not supported`). The fixture and the gap list below exist; the family file does not, because the engine lacks three generic pieces.

## Reference

A reference exists. Hugging Face transformers 5.25 ships `models/ergo/modeling_ergo.py` and `configuration_ergo.py` (the repo itself ships no modeling file and no `auto_map`). Every layer detail below is read from that file and checked by running it. The checkpoint key layout is the conversion map in `transformers/conversion_mapping.py` (key `ergo`). Nothing here is unverified against a reference; the real 626 GB checkpoint has not been loaded.

## Gap list

Status: covered (engine and kir express it today), generic change (needs a new generic piece, no architecture name), unknown.

| Element | Ergo | Engine today | Status |
|---|---|---|---|
| Layer pattern | local window 512, every 4th layer global (`global_attention_every_n_layers`) | `blocks.sliding_period_key` (gemma3) | covered |
| Window key | `local_attention_window` | `fields` alias (gpt_oss) | covered |
| Fused QKV | `attention.wqkv` rows q, k, v | `attention.fused_qkv` | covered, tensor rename in `tensors` |
| QK norm | RMS norm per head, f32 weight, no unit offset, on local and global layers | `attention.qk_norm`, `norm.unit_offset = false` | covered |
| Rope on local layers | theta 1e6, pair interleaved (`repeat_interleave`, `rotate_half` over pairs) | `rope.interleaved` | covered |
| No rope on global layers | `rope_parameters["full_attention"] = None` | `rope.nope_layers`, derived only from config flag lists or all layers | generic change: derive nope layers from the layer pattern |
| Global attention scale | `global_attention_scale` null in the release; when set, q and k both times its square root on global layers | none | generic change, not needed for the release config |
| Sinks, softcap, attention bias | none | n/a | covered |
| Sandwich norms | input, post attention, pre ffn, post ffn; f32 weights | `norm.sandwich` (gemma3) | covered, tensor renames |
| Residual gate | `h = sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-0.5 softplus(w)) * h`, w per hidden dim, after each sandwich norm | `norm_add` adds `norm(branch) * w` to the residual with a plain unit residual; `residual_scale` is a constant | generic change: residual mix op with a per dim branch and residual coefficient |
| f32 residual stream, bf16 branches | embeddings f32, branch rounded to bf16 | the engine residual is f32 | covered |
| Dense MLP | layer 0, up then relu squared then down, width `first_dense_intermediate_size` 32768, no gate | `mlp.mapped` (nemotron_h relu2), `mlp.dense_intermediate_key`, `moe.dense_layers` | covered, `num_dense_blocks` to dense layers needs a key |
| Routed experts | ungated: up, relu squared, down, width 4096 | `mlp.mapped` experts, but `check_moe_runnable` allows mapped experts on bf16 only | generic change: mapped experts on MXFP4 blocks |
| MXFP4 expert tensors | `up_proj` U8 `[E, 4096, 4096]`, `up_proj_scale` U8 `[E, 4096, 256]`, same for down; group 32, e8m0 | `moe.expert_block` e2m1 group 32 e8m0, `block_stack` (gpt_oss reads `_blocks` and `_scales`) | covered for the format, generic change for the names `up_proj` and `up_proj_scale` |
| Router | sigmoid, bias for selection only, weights renormalised then times 2.8284, f32 logits | `moe.router = "sigmoid"`, `score_bias`, `norm_topk`, `routed_scale` | covered |
| Router tensor | `gate_kernel` stored `[hidden, experts]` | loader expects `[experts, hidden]` | generic change: transposed router weight |
| Shared expert | ungated, up relu squared down, width 8192, stored `[in, out]` | `moe.shared_module`, `shared_gate = false` | covered except the transposed storage and the norm below |
| `moe_expert_output_rms_norm` | per expert RMS norm (learned `[E, hidden]` scale, f32) on each routed expert output before the weighted sum | `moe.latent.norm` and `post_experts` norm are one norm after the combine; none is per route | generic change: per route scaled RMS norm stage in the combine |
| Shared expert output norm | RMS norm (`shared_expert_output_norm.scale`) on the shared output | none | generic change, same stage family |
| `moe_load_balance_strategy` deepseek | training time only; the bias tensor is the serving input | `score_bias` | covered |
| `moe_latent_size` 0 | no latent experts | `moe.latent` unset | covered |
| Embeddings, head | f32 table, untied bf16 head with f32 accumulate | `embedding.tie = false` | covered |
| `rms_norm_eps` 1e-12 | | `norm.eps` | covered |
| MTP | none | | covered (absent) |
| Context | 1048576 positions, no rope scaling | | covered |
| Chat template, tokenizer | `chat_template.jinja`, `tokenizer.json` with `<ctrl0>` and `<ctrl100>` turn markers | template engine | unknown: not run against the engine |

The only new element is `moe_expert_output_rms_norm`. The engine has no per route norm under another name: `post_experts` (`post_feedforward_layernorm_2`) and `moe.latent.norm` act once on the summed output. The residual gate and the shared expert norm are also new.

## Fixture

`crates/specrt/tests/fixtures/tiny-ergo` (1.3 MB with references): 4 layers, hidden 128, 8 experts, 2 per token, window 8, global layer 3, layer 0 dense, MXFP4 experts in the real tensor names and dtypes, f32 norms. Regenerate with:

```
python crates/specrt/scripts/tiny_ergo.py all
```

Needs transformers 5.25 and torch (CPU, seconds). The reference runs the transformers `ErgoForCausalLM` on the dequantised weights: prefill logits for 30 tokens, 4 greedy decode steps (decode against recompute 2.9e-5), and hidden states of layers 0, 1 and 3. `ergo.config.json` beside it is the real config. Tests in `crates/specrt/tests/cpu/spec.rs` pin the real flags in the tiny config and that both configs are refused today; the second changes to a supported check when the family lands.

## Remaining work

1. Residual mix op (per dim gate), per route expert norm stage, shared expert norm, as kir kernels and plan ops with goldens.
2. Mapped experts on MXFP4, transposed router and shared expert tensors, nope layers from the layer pattern.
3. `family-ergo.kir` and a CUDA tiny fixture test against the references above (GPU1 window).
4. Real checkpoint load: both cards, host RAM and NVMe offload; separate issue.
