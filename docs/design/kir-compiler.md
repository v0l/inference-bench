# kir compiler: plan passes and fusion

A model's plan (`Vec<Op>` lowered from a graph spec, see [kir.md](kir.md)) goes through typed passes that decide which ops share a kernel. The passes read only the typed op signatures and the `Target`, never an architecture name. The kernel IR the passes rewrite is `kir::heavy::Heavy`. The plan to replace it with one block-level IR down to the mainloop is [kir-ir.md](kir-ir.md).

```
graph + Spec -> Plan -> validate_plan -> compile passes (partition, gemv_layout, fuse) -> Plan the runtime runs
Plan -> kernel selection (gemm::select, attention formulas) -> Heavy / Compose IR -> slot passes -> emit -> NVRTC
```

## Signatures and plan checks

`crates/specrt/src/signature.rs` gives every `Op` a signature (`Signer::signature`, one exhaustive match): tensors read and written with rows, cols and form (f32, bf16, hi/lo planes, fp8 or fp4 with scales, paged cache), a class (`Elementwise`, `RowReduce`, `Gemm`, `Attention`, `Scan`, `Gather`) and its bytes and launches. `validate_plan` fails naming the op when a buffer is read before it is written, shapes disagree or a plane form does not match. `plan_report` prints per layer kind the ops, bytes and launches:

```
inference-bench kernels --spec S --plan [--phase prefill|decode|verify] [--tokens N] [--context C] [--target T] [--compiled] [--fusion]
```

## Fusion engine

`crates/specrt/src/fusion.rs`. Each plan op lowers to units over the signatures (a `Linear` is its mainloop with geometry from `gemm::select`, a split reduce when splits > 1, an act quant row op on the act quant paths, and its epilogue). Candidates are dataflow edges between groups. Rules (`Rule`):

| Rule | Fuses |
|---|---|
| `Epilogue` | a light consumer into a heavy producer's output tile (residual add, gated act, scale) |
| `Light` | adjacent row and elementwise ops into one `Compose` (qk norm, rope and KV write; allreduce plus norm) |
| `Fill` | a constant write into the group that reads it (`clear_branch` into a store epilogue) |
| `Prologue` | a row norm into the input load of the following GEMV or GEMM, duplicated into every heavy consumer |
| `Pair` | two anchored groups |
| `Split` | re-split a group that no longer fits the target (`split_over_budget`, slot fit) |

The engine is greedy: epilogue, light and fill merges run to a fixed point first, then prologues (`PHASES`); the best net saving wins each round. When the fixed point holds a group over the shared memory or register budget, slot fit splits it at op boundaries, and the merge rounds run again with the budget (`Engine::budget`) as part of every candidate's legality, so a smaller group that fits (`qkv + rope` after `input norm + qkv + rope` was split) is rebuilt.

Cost (`Costs::for_target`): saving is the launch cost plus the intermediate's write and reads; penalties are prologue rereads (`(col_blocks - 1) x row bytes x reread_rate`, less `reread_overlap`), for an epilogue on a split mainloop `(splits + 1) x round_trip_bytes`, and the extra time of a negotiated tiling (below).

| Target | launch | round trip | bandwidth | reread rate | overlap |
|---|---|---|---|---|---|
| CUDA | 2 us | 0.8 us | 1,600 GB/s | 0.25 | 1.0 |
| WGSL | 5 us | 2 us | 200 GB/s | 1.0 | 0.0 |

`Costs::with_compute` adds a compute ridge; a compute bound GEMM refuses a norm prologue (`Reason::ComputeBound`) unless `compute_prologue` is set (denoiser plans).

Legality is footprint inclusion ([kir-ir.md](kir-ir.md) section 3), checked on the merged group, so it does not depend on the order the group was built in. Each unit carries column index maps (`Map`: a column range, the read coords as `kir::ir::Ix` over the column `c`, the span each read covers, the output and its column and row map). `Lower::rope` gives rope the head pair map (`head(c) * hd + (c % hd + rot / 2) % rot` for NeoX, `(2 i, 2 i + 1)` for pairs), qk norm a whole head window, and the kv write the cache map (k and v column ranges to the cache column, rows by page and slot); other units get a map from their read and write widths. The group's first anchored unit binds the grid (`Geometry`: `cols` per block, `serial` split K partials, `flat` for the split reduce; `Geometry::owner` derives `Owner::{Tile, Flat, Split}`). From that binding `Engine::footprints` walks the group in order and computes per value which block writes each column (`F(v, b)`); a reader's map gives what each consumer block reads (`R(v, b)`). Each edge is `Edge::InTile` (the reader's columns fall in one producer block), `Recompute` (a light producer redone per block, the prologue) or `GridBarrier` (the value is a split K partial, read only by its reduce). A failed inclusion is `Reason::Footprint { value, dim, need, owned }`: rows (a consumer reading `context` rows of a `tokens` value), columns (a row norm over a 32 column tile, a second GEMV whose reduction axis is wider than the first's block, a rope partner in another block). A scattered write (the kv cache) has no column footprint, so its readers stay in a later launch. A value with readers outside the group keeps its store as a side output; the saving loses only that store.

Tile negotiation: when inclusion fails only on block width, `Engine::negotiate` tries the producer tilings `gemm::tilings` lists for the same path (wider GEMV row blocks, the wider tile variants), cheapest first by `kir::gemm::estimate` over the selected one, within the slot budget, and keeps the first that passes. The extra time is a penalty, so a whole row GEMV for a post attention norm is priced out rather than refused. The negotiated tiling is a dry run decision: the compiled plans do not change, because the passes emit no rope or row norm epilogue on a GEMV (`Ctx::emit` returns none).

Legality refusals are `Reason` values printed by `--fusion`: `Opaque`, `Barrier`, `GridBarrier`, `Boundary`, `Footprint`, `Schedule`, `Path`, `NotElementwise`, `Duplicated` (a duplicated prologue with a light reader), `Live` (a duplicated prologue whose output is live after the group), `Smem`, `Regs`, `Cost`, `Outscored`, `NoKernel` (the passes emit no kernel for the group), `Layout`, `SlotFit`, `Rows` (a unit with a token `history`, such as a causal conv or a chunk scan, reads earlier token rows that other row blocks write, so it takes no in-group producer). `TwoHeavy`, `Ownership` and `Readers` stay in the enum and in `describe` but the engine no longer emits them.

One ordering rule stays: an epilogue merge whose consumer is the producer of a legal prologue that saves more waits for the prologue phase, so a norm stays free to be a prologue of the next GEMV.

On the dense and hybrid fixtures the engine picks the hand fusions the runtime had: norm into the qkv, gate_up, lin_in, lin_ba and head GEMVs; residual and act epilogues on GEMV, tile and split reduce; qk norm, rope and KV write; allreduce plus the next norm. On models without a per head qk norm it also builds `[input norm + qkv + rope + kv write]` (decode and prefill), and on prefill plans with a qk norm `[qkv + qk norm + rope + kv write]` where the tile owns a head. It keeps apart `add_rmsnorm` (the residual already fused into its producer), attention reduce into the split (ticket penalty larger than the launch saving), the norm fold into a wgpu GEMV (rereads larger than the saving), and NeoX rope on a tile narrower than the rotary partner (the footprint refuses what the old `Ownership` check let through).

## Compile passes

`crates/specrt/src/compile.rs`, `compile::compile(spec, plan, target, opts)`:

1. `partition`: with `[tp]` shards, row parallel linears and the MoE combine write a rank `Partial` followed by an `AllReduce`.
2. `gemv_layout` (single row family): planes buffers become f32 rows, a `Split` of x becomes an alias, decode attention and the delta rule step become `StepAttention` and `GdnStep`.
3. `fuse`: the engine above at one row. The predicate it runs with is `Ctx::launches`: a group is legal only when the passes emit one kernel for it on every layer of the section, and it answers how many launches that kernel costs. `Ctx::emit` builds that kernel: a row norm with a whole GEMV goes through `prologue_attach` (and `epilogue_attach` for the act epilogue), the branch clear with a store GEMV (with `[runtime] store_epilogue`) through `epilogue_fill`, a lone GEMV through the slot budget, the allreduce with the next planes norm (with `[runtime] fuse`) through `kir::allreduce`'s `AddRmsNorm` mode. Each emitted group becomes `Op::Fused(&Fused)`: its member ops, and per layer an `Emitted` (kernel name, its parameter list, threads, rows, rows per block, blocks per SM). A group the passes cannot emit fails as `pass fuse: the passes emit no kernel for group [...]`.

`Plans::compile` builds prefill, decode and verify through these passes, plus `single`, the one row decode plan `Runtime::step` runs through `executor::run_plan`. The runtime launches a fused op by its parameter list (`Runtime::fused_op` binds `w`, `s`, `b`, `x`, `xt`, `nw`, `out`; the allreduce kernel binds its own); its signature, contract terms, kernels and tensors are those of its members (`Signer::fused`, `plan::flatten`), so `kernels --plan --compiled` and the pass contract read the emitted groups. `compile::single_traced` returns the fusion trace; `Options::capture_groups` marks independent fused GEMV runs (`lin_in` and `lin_ba`) for the report. `compile_plan.rs` checks every emitted parameter list against the kernel's signature in the module text.

Kernel slots (`kir::heavy`): `Heavy::lift` and `lift_gemv` lift a built kernel, `Heavy::attach` appends stages to the prologue or epilogue slot, `Heavy::fill` folds a constant, `Heavy::budget` checks threads, shared memory and registers, and `Heavy::lower` maps the stage lists back onto the builders, so the emitted text is the reference text. The GEMV families (`Gemv`, `GgmlGemv`, `Fp4Gemv`) go through `kir::ir` ([kir-ir.md](kir-ir.md)): `Heavy::ir` builds the kernel by the GEMV lowering rule, and `lower_gemv`, `lower_fp4` and the `GgmlGemv` lowering pick the template whose IR equals it. `heavy::norm_prologue` is the rmsnorm stage list; `Heavy::recompute` attaches it through the IR fuse pass (`ir::fuse`, decision `Recompute`), and `gemm::normed` builds the fused GEMVs with it under the pass names `prologue_attach` and `epilogue_attach`. The tile families (`Tile`, `Fp8Act`, `Fp4Act`, `Batch`, `GgmlBatch`, `Swap`, `BatchReduce`) lower through the gemm rule: `Heavy::ir_for(target)` builds the kernel, `Heavy::lower` spells the epilogue by comparing its IR with the four spelt ones, and a norm prologue on `Tile` is a staged `Recompute` per row of the block (`ir::fuse::recompute` over the operand's row region), priced in `Heavy::budget` as the staged rows. Its CUDA text comes with the emitted kernels of #1593, so until then `Heavy::lower` returns `Unsupported` for it and the planner's `ComputeBound` refusal is what keeps it off compute bound tiles. A failure reads `pass P: kernel K needs N what, the target has L`.

## Options

| Option | Default | Effect |
|---|---|---|
| `[runtime] fuse` | true | allreduce plus norm fusion |
| `[runtime] store_epilogue` | false | branch clear folded into a store GEMV: 58 to 50 launches on tiny-olmo2, 226 to 194 on OLMo-2 1B, decode 1.2 to 1.5 percent faster (#1058), under the 5 percent bar |
| `[runtime] pdl_hoist` | false | with `pdl`, prefetch weights into L2 before `griddepcontrol.wait`; 0.4 percent on the 27B NVFP4 batch 1 (#1060) |

## Pass contract

A pass chooses how the model runs, never what it computes. `signature::contract` reads per section each op's write forms, its accumulators, the rounding writes, the ordered reduction chains and the boundary tensors; `check_contract` runs after every compile pass and fails as `pass P: section S, op O: field` with field `tensor dtype`, `accumulator`, `cast`, `reduction order into B` or `boundary`.

A pass may change grouping, kernel family, tile, splits and launch geometry, buffer aliasing, the order of independent launches, and, with `[tp]` shards, the sharding into rank partials. It may not change a tensor's form, an accumulator, an explicit rounding, the order of adds into one accumulator, the tensors read from or left outside the plan, or which partials an allreduce sums.

Representation changes are declared, never chosen by a pass:

| Change | Declared in |
|---|---|
| bf16 hi/lo planes instead of f32 activations | the graph (`*_planes` buffers); `[runtime] split_activations` and `unsplit` |
| NVFP4 activation quant | spec `[mlp] act_quant = "fp4"` |
| fp8 activation quant | spec `act_quant = "fp8"` |
| split K partials | the kernel family (`BatchShape::splits`, `ggml_splits`) |
| fp8 KV cache | `[runtime] kv_dtype`, `kv_f16_layers` |
| NVFP4 requant of fp8 linears | `[runtime] requant` |
| fp32 accumulate | `[runtime] gemm_fp32` |
| rank partials and allreduce | `[tp]` shards |

Two changes are let through by a pass flag instead of the spec (#1398): `gemv_layout` drops the plane rounding in the single row plan, and drops the media splice from the decode head. Tests: `crates/specrt/tests/cpu/plan_check.rs`, `compile_plan.rs`, `fusion_plan.rs`, `capture_plan.rs`, `prologue_bits.rs`, `spec_mix.rs`.

## Greedy versus exhaustive

`fusion_exhaustive.rs` walks every grouping reachable by the merges the engine itself offers (same candidates, legality, emitter and budget; `Cost` refusals stay open), deduplicated, capped at 200,000 states per section, and scores both on the final grouping with `Engine::cost`. It covers every fixture config and spec at decode 1 token and prefill 512 on sm_120 and sm_80, the compiled single step plans and the klein-4b denoiser (436 plans, #1370).

Every plan, dry run and compiled, is at 0, so the gap table below has no rows. `greedy_stays_within_the_recorded_gap_of_the_exhaustive_pick_*` (six tests: sm_120 and sm_80 over a covering set of specs in the gate, and tiny-gemma3n split by phase and target in `scripts/ci-sweep.sh`, which also runs every spec) reads this table and fails when a plan's gap goes above its row (an unlisted plan is held at 0) or a search hits the cap; `a_worse_pair_order_breaks_the_recorded_gaps` checks the table catches a bad order. When a new gap is found, add its cause and rows; print fresh rows with `TEST_SWEEP=1 cargo test -p inference-bench-specrt --test suite -- --ignored --nocapture cpu::fusion_exhaustive::print_doc_rows -- --nocapture`.

| Cause | What greedy builds | What the best builds | Why greedy missed it | Issue |
|---|---|---|---|---|
| A | fixed by #1591 | | legality was a property of the merge path: `Epilogue qkv + rope -> kv write` was refused as `Readers` while the other order passed. Legality is now footprint inclusion over the final group's tiling, and a held value stays a side output store | #1386 |
| B | fixed by #1387 | | merge order: light merges ran to a fixed point before any prologue (`PHASES`), so a norm joined its light neighbour (`[hyper pre 0 + input norm]`, `[PostAttention norm and add + pre mlp norm]`) and could no longer be a prologue of the next GEMV. A light merge now waits as `Outscored` when a legal prologue of either group saves more and the merged group would be refused as a prologue (`Live`, `Duplicated` or `Path`, `Engine::defer_blocking_lights`) | #1387 |

## Greedy gap table

Gap in percent of the best saving, sm_120 then sm_80 (decode 1 token, prefill 512). A row marked capped is a plan whose exhaustive search passes the 200,000 state cap, so greedy is not checked against it and the tests skip its search.

| Plan | Phase | sm_120 | sm_80 | Cause |
|---|---|---|---|---|
| tiny-deepseek-v4 | prefill | 12.55 | 12.55 | the sparse MoE block with mHC: greedy keeps `[hyper pre 0 + input norm]` apart from `[o + o residual + hyper post + hyper pre 1]`, the best pick is one group of all five. Same family of cause as B, on the MoE block where `hyper pre 1` has no GEMV to feed |
| tiny-deepseek-v41 | prefill | 7.91 | 4.06 | the sparse MoE block with mHC and the Engram prelude: greedy builds `[described prelude kernel 5 + hyper pre 0 + input norm + qkv]` (the Engram gate, which writes the streams, joined to the attention input), the best pick leaves all four unfused. The same hyper site as tiny-deepseek-v4, reached through the prelude; #1696 |
| tiny-deepseek-v41-ue8m0 | prefill | 8.84 | 4.06 | the real format V4.1 fixture, same block and same cause as tiny-deepseek-v41; #1696 |
| tiny-deepseek-v41-int4s32 | prefill | 3.63 | 3.63 | the int4 Engram table V4.1 fixture, same block and same cause as tiny-deepseek-v41; #1696 and #2716 |
| tiny-hy4-flash | decode | capped | capped | the sliding MoE layer section holds 49 units (Engram prelude, two iHC sites, gated MLA, latent MoE); #1642 |
| tiny-hy4-flash | prefill | capped | capped | as decode |

## Open structural gaps

From the static and timed kernel comparison against FlashInfer, vLLM, CUTLASS, cuBLAS and Triton on GPU1 (`crates/specrt/scripts/kernel_static.sh`, `kernel_vs.sh`; tables with every number in [../generated/perf/kernel-static-tables.md](../generated/perf/kernel-static-tables.md) and [../generated/perf/kernel-vs-tables.md](../generated/perf/kernel-vs-tables.md), 25 Nov 2026, commit bf1bd3a1). Our time over theirs, cold:

| Kernel | Ours over best competitor | Issue |
|---|---|---|
| 27B batch decode attention, 8 seqs, 1k / 32k | 0.95 / 0.96 (29 Nov 2026, commit 910f1edb) | |
| 122B single seq decode (`batch_decode_attention` with `decode_step_combine`, hd256, group 16), 1k / 8k / 32k | 1.13 / 1.00 / 1.10 (29 Nov 2026, commit 910f1edb) | #1421 |
| NVFP4 prefill GEMM, 27B gate_up and down at 512 to 4,096 rows | 0.94 to 1.00 of CUTLASS (`_f4a_tma`, `_f4a_tma_mid`, 1 Dec 2026, 26fad12f) | #1594 |
| `flash_mma` prefill, 27B, 1k / 16k queries; 4k queries at 32k / 128k keys | 0.69 / 0.96; 0.95 / 0.94 (29 Nov 2026, d7e40366). The kernel's q norm, rope and store with one key take 75% of its cold time at 1k and 2% at 32k keys | #1423 |
| rmsnorm and add_rmsnorm, 4096 rows | 0.32 to 0.49 (f32 rows move twice the bytes) | #1161 |
| bf16 GEMM, 4B gate_up | 0.79 to 0.84 of cuBLAS | #1422 |
| `down_proj_f4` at batch 1 | 1255 GB/s cold, 70 percent of DRAM (was 48); a bare 16 byte read of the same 50 MB reaches 76 percent cold on GPU1, so the 80 percent goal is above the card (no competitor) | #1424 |

Also open: no sm_75 plan for the Qwen3.5 and 27B specs (#1163), and `--split-compile=8` gives different binaries from run to run, costing up to 22 percent on `flash_mma` in a bad build (#1164).
