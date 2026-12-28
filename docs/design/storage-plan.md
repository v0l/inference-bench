# Storage plan

Every memory consumer of a model is a `Dataset`, every place bytes can live is a `Tier`, and `specrt::storage::plan` is a pure function that places each dataset across the tiers of one machine. Slices 1 to 3 of #2111 are built: the dataset list, the tiers with the stored machine profile, and the plan with partial loads and ceilings. The engine reads the plan for the layer split, the four sizing rules, and shows it (see Visible plan).

## Datasets

Defined in `crates/specrt/src/storage/dataset.rs`. Each dataset has an access unit, an access pattern, the tiers it may legally live on and the policy for the part that is not resident in VRAM.

| Dataset | Unit | Access | Not on | Miss policy |
|---|---|---|---|---|
| weights, shared experts, head, drafter | layers or experts | sequential stream | none | stream |
| experts | expert | hot set with skew | none | stream |
| embedding, engram tables, ple table | rows | random row gather | network | row gather |
| kv full, kv sliding window, kv compressed | token cells | write heavy append | nvme, network | recompute |
| recurrent state | slots | write heavy append | nvme, network | recompute |
| hyper connection | layers | sequential stream | nvme, network | stream |
| vision tower, prompt cache | one block | cold | network | recompute |
| activations, workspace | bytes | scratch | everything but VRAM and pageable RAM | refuse |

## Tiers and the machine profile

`Tier` is `Vram(card)`, `PeerVram(card)`, `HostPinned`, `HostPageable`, `ModelFile`, `Nvme` or `Network`. `ModelFile` is the `.basalt` pack itself: its bytes are already on disk, so it needs no free space, and its speed is the profile's disk that holds the file. Capacity is measured: free VRAM per card minus the reserve, available RAM minus the RAM reserve, free space of the NVMe path. A unified memory machine is one pool. A machine with no card places everything in pageable RAM.

Bandwidth comes only from the stored profile (`MachineProfile`, `hostbench.json` in the data dir), written by `hostbench --profile` from the pinned and pageable copies of 16 MiB and larger and the NVMe O_DIRECT reads of 16 MiB and larger, and merged with earlier runs. When a tier that carries traffic has no measured number the bound is `Unmeasured` and no speed is given.

## Placement rule

Each dataset is cut into chunks at its access unit (see Chunking). Chunks are sorted by decode bytes moved per resident byte, highest first, and each goes to the fastest legal tier with room, tiers ordered VRAM, peer VRAM, pinned RAM, pageable RAM, model file, NVMe. Experts of different sizes take a slot of the largest one in memory and their own bytes in the model file. Scratch datasets and the embedding sort first. A demand that names a card (a pipeline stage owns a layer range, its weights, shared experts, KV, state and scratch live on that stage's card) is only offered that card's VRAM, plus the host tiers. Whatever fits nowhere is reported as unplaced.

## Reading the plan

`StoragePlan.rows` is dataset, tier, units, resident bytes, total bytes, fraction and bytes moved per decode and prefill token. `partial` states each dataset that is not wholly in VRAM, for example `experts: 10240 of 10240 experts (8191 in vram0, 2049 in host pinned); not resident in vram: stream`. The bound is the slowest link: bytes per token on a tier divided by its measured bandwidth, flagged `ceiling, not a prediction`. There is no compute term.

## Machine profile on this desktop

`~/.local/share/inference-bench/hostbench.json`, written in one invocation (refresh it the same way):

```bash
hostbench --profile --path nvme=$HOME/models-nvme/deepseek-v4.1-flash-engram --nvme-tier nvme --path data=/mnt/data/lg-tv4 --path core=<hub snapshots dir> --gpu 1
```

`--path name=dir` is repeatable and reads the largest file under the directory with O_DIRECT 18.9 MB reads at queue depth 1, 4 and 16, and records the free space of that directory (`statvfs`, refreshed per run). `--nvme-tier name` marks which of those paths is the NVMe tier, so a slow disk such as `/core` is measured and listed but never planned as NVMe. `--gpu 1` runs the GPU phase through `~/.agents/bin/gpu-run 1` (GPU 0 is refused): pinned and pageable host to device copies and an on card device to device copy, the last giving `vram_gbs`. Peer to peer bandwidth is not measured (it would need both cards), so `peer_gbs` stays unmeasured and a plan that moves bytes over the peer link reports `Unmeasured`.

Current numbers on this desktop: pinned host to device 57.8 GB/s, pageable 26.7 GB/s, on card copy 1,469 GB/s (read plus write), NVMe `~/models-nvme` 12.2 GB/s at queue depth 4 (p50 5.9 ms, 740 GB free), `/mnt/data` 6.8 GB/s (635 GB free), `/core` 0.45 GB/s (p50 158 ms, 2.5 TB free).

## Chunking

A dataset is cut at its access unit (an expert, a layer, a row, a token cell). The chunk count is capped only to bound planner time (`MAX_CHUNKS`, 16384): a chunk then holds `ceil(units / cap)` units. `placement_moves_by_at_most_one_access_unit_when_the_chunk_cap_changes` shows caps 32, 64 and 256 move each dataset by at most two access units against the finest cut.

## Stages, row cache and reserves

`PlanParams.stages` is a list of `{card, start, end}` (the ranges of `Placement::ranges`, `crates/specrt/src/placement.rs`, which `Pipeline::load_ranges`, `crates/specrt/src/pipeline.rs`, hands to `Runtime::load_stage`). The embedding goes on the first stage's card and the head on the last. Each card has an optional `budget` (`[runtime.offload] vram_budget`) that caps what the plan puts on it, on top of the free memory minus the reserve.

| Input | Source in the engine |
|---|---|
| card reserve 3 GiB | `EXPERT_CACHE_HEADROOM`, `crates/specrt/src/offload.rs` |
| KV per stage | `pages * kv_block_bytes` passed as `kv_reserve` to `build_expert_cache`, `crates/specrt/src/runtime.rs`; the plan sums `kv_bytes_per_token_at` (`crates/specrt/src/state.rs`) over the stage's attention layers at the planned context |
| host pinned per stage | `with_stage_host_budget`, `crates/specrt/src/pipeline.rs`, divides `host_budget` by the stage count |
| Engram row cache | `runtime.offload.row_cache_mb` per hosted table, read in `host_tables`, `crates/specrt/src/runtime.rs`; the plan reserves it from the HostPinned tier and says the hit ratio is unmeasured |
| prefill activations | the `PrefillBuffers` allocations in `Runtime::load_inner` (`chunk * hidden`, qkv, gate_up, planes) with `chunk = prefill_limit + row_capacity(slots)` (`runtime/step.rs`), see `prefill_activation_bytes` |
| expert slot sizing | `expert_cache_slots`, `crates/specrt/src/offload.rs`: budget minus resident minus staging minus KV minus headroom, divided by the entry size |

## Planned against the V4.1 Flash two card runs (#1858, #1864)

`crates/specrt/tests/cpu/storage_v41_flash.rs` builds the anatomy from the cached config and the safetensors headers (no weights read), two stages (layers 0 to 20 on card 0, 20 to 40 on card 1), a 78 GB budget per card and context 2048.

| | Engine runs | Plan |
|---|---|---|
| expert entry | 18,800,640 B | 18,800,640 B |
| expert slots in VRAM, stage 0 | 3,279 | 3,466 (+187, 5.7 percent) |
| expert slots in VRAM, stage 1 | 3,359 | 3,500 (+141, 4.2 percent) |
| VRAM used per card | GPU0 78.2 GB, GPU1 75.0 GB | 74.8 GB each (78 GB budget minus 3 GiB) |
| non expert bytes on the card | 13.06 GB and 12.16 GB (`device_in_use` at cache build) | 9.58 GB and 8.94 GB |
| KV reserve | 62.4 MB and 48.8 MB | 58.5 MB and 48.8 MB |
| Engram tables | NVMe, 512 MB row cache per table | NVMe, 2 tables x 512 MB row cache reserved in host pinned |
| host pinned for experts | 12 GB per stage | 24 GB less the row caches, shared by both stages |

The plan is not made to match. The engine measures `device_in_use` from the card's free memory (`baseline_free - free`, `crates/specrt/src/runtime.rs`), so it also counts the CUDA context, loaded kernel modules and decode buffers. The profile records a per card `tiny_fixture_overhead_bytes` (`hostbench --profile --fixture <dir>` loads a tiny fixture through the engine and subtracts weights, KV and prefill activations from `device_bytes`: 37.8 MB on this desktop). It is the overhead of the tiny fixture, not of a real model, and `real_model_overhead_bytes` stays `None` until a real model load measures it; once set it replaces the fixture figure. The test `v41_flash_two_card_plan_against_the_1858_and_1864_runs` asserts the planned slots are at least the engine's, and that the extra slots times the entry size stay under the recorded engine bytes (resident plus KV from the `stage_budget.rs` replay, which is `baseline_free - free` at cache build) minus the bytes the plan models: 3.54 GB on stage 0 and 3.27 GB on stage 1, against 3.52 GB and 3.23 GB of extra slots.

Stage 1 slots: the #1858 replay in `stage_budget.rs` records resident 12,159,681,664 and the rule gives 3,328. The #1864 run logged 3,359 with resident 11,513,298,944 (`expert cache sized` in the #1954 run log) and the #1865 run logged 3,357 with resident 11,599,347,712. Resident differs between runs of the same stage because it is measured from `mem_get_info` after load, so each run is pinned to what its own recorded inputs give (`storage_sizing.rs` names the source of every input).

## Engine reads the shared sizing rule

`storage::expert_slots` (`crates/specrt/src/storage/sizing.rs`) is the one function that sizes the expert cache: `offload::expert_cache_slots` calls it, and the planner places the same count when given the same inputs. `crates/specrt/tests/cpu/storage_sizing.rs` pins six recorded inputs (the #1858 replay, the #1865 run and the #1954 run) to the slots each logged.

## Visible plan (#2137)

`storage::PlanReport` (`crates/specrt/src/storage/report.rs`) is the serialisable table: per dataset and tier the resident and total bytes, the partial plan with its miss policy, decode bytes per token, and the decode and prefill bound (`ceiling, not a prediction`, or `unmeasured` when the profile lacks a link).

| Where | What |
|---|---|
| `inference-bench launch <model> --plan` | prints the table after the load numbers; `--json` or `--output json` prints the same data as `storage`. Works with no GPU: the machine is built from `--assume-free-mib` or `nvidia-smi`, and a box with no card plans in host RAM |
| `GET /v1/models` | `storage_plan` on each loaded model (absent when the engine has none) |
| `GET /metrics` | `inference_storage_planned_resident_bytes`, `_measured_resident_bytes`, `_hit_ratio`, `_moved_bytes_total` and `_plan_delta_bytes`, labelled `dataset` and `tier`. Measured values exist for the expert cache, the KV pool and the Engram row cache only |
| app tier panel | `crates/ui/src/tiers.rs`: a table at 560 px and wider, one card per dataset below that |

`storage::plan_vs_measured` diffs planned and measured resident bytes. The Engram row carries its source: `runtime.offload.table_dir` when set (still a path override), otherwise the checkpoint folder.

The layer split in `OffloadPlan` (`assign_layers`) takes how many layers go to VRAM and host from the plan rows. `crates/specrt/tests/cpu/storage_offload_plan.rs` pins that tiny fixture and V4.1 stage layers place exactly as before, that uneven layers differ from the old greedy fit by at most two large layers (the plan uses the mean layer size), and that for V4.1 the plan gives 3,468 and 3,502 expert slots (3,466 and 3,500 with the profile's fixture overhead) against the engine's 3,279 and 3,328 from the same recorded inputs. The gap is the CUDA context, kernel modules and buffers the engine measures from free memory and the plan does not model; the plan is not tuned to match.

## One planner (#2687)

`storage::plan` is the only rule that decides which tier holds which bytes. `storage::machine_plan` (`crates/specrt/src/storage/machine.rs`) turns a spec, the checkpoint structure, the cards, the stage ranges and a `TierSource` (available RAM, NVMe folder and free space, the stored profile) into the demands, the tiers and the plan, and derives `[runtime.offload] vram_budget, host_budget, nvme_path` from the rows.

`specrt::solve::solve` keeps only the search over stages, tensor parallel, slots and context. Given `PlacementRequest.tiers` it first tries the cards alone; when an MoE does not fit (or the cards give a shortfall) it asks `machine_plan` for each single card and pipeline candidate (`crates/specrt/src/solve/tiered.rs`), feeds the plan's off card bytes and streamed seconds to `placement::evaluate_spilled`, and keeps the candidate with the fewest bytes off the cards. `Solved.storage` is the plan report, `Solved.options` carries the derived offload options, `Solved.reasons` says how many experts sit in VRAM, host RAM and NVMe. If a dataset fits on no tier the error names the bytes and the tier (the NVMe tier is full, or no NVMe folder is in the profile). With no measured NVMe bandwidth the decode bound is `unmeasured`.

The load page (`ui/src/load.rs`), `launch --plan` (`cli/src/launch.rs`), `inference-bench plan` and the server's `for_options` all call `solve`, so they print the same rows. `offload::assign_layers` takes its per tier layer counts from `layer_split` (a `storage::plan` call) and no longer re fits each layer; `placement::fit_stage` no longer has its own host offload branch. `storage_solver.rs` pins the four machines for V4.1 Flash 1017 and fails when `offload_bytes`, `needed > available` style fits or per layer `vram_left -=` loops reappear outside the plan.

Host RAM share: `TierSource::local` takes `MemAvailable` from `/proc/meminfo` as the host tier and `machine_plan` reserves the loader staging budget (`[runtime.loader] host_budget_mb`) from it, so there is no separate share constant. `popular_models.rs` sizes its offload text through `storage::size_split` (the same `plan`), not its own rule.

The engine takes its numbers from the derived options: `OPT_VRAM_BUDGET` is the plan's weights, shared experts, embedding, head and expert KV on the card plus the layer staging ring and the expert cache headroom; `OPT_HOST_BUDGET` is the plan's pinned bytes plus the host staging ring. `storage_engine_split.rs` feeds those options to `plan_layers` and `expert_cache_slots` and checks the layer counts and slots equal the plan rows; `offload.rs::the_planner_derived_offload_options_stream_bit_identically` loads the tiny fixture on GPU1 with them and compares logits with the resident run.

Every remaining comparison against card or budget bytes (grep of `free_bytes`, `memory_bytes`, `vram_budget`, `host_budget` in `solve.rs`, `solve/tiered.rs`, `placement.rs`, `offload.rs`):

| Where | What it does | Why it stays |
|---|---|---|
| `placement.rs` `fit_stage` `needed > available` | VRAM only screen of a stage with no spill given | the stage search calls it thousands of times with no tiers; a spilled stage skips it and takes the plan's numbers |
| `placement.rs` `plan` error text capacity sum | words in the refusal | message only |
| `solve.rs` `within` | the user's `Target.memory` cap on the cards | a user limit, not a fit rule |
| `solve.rs` device ordering by `memory_bytes` | picks the smallest card first for low memory | ordering, not a fit |
| `solve/tiered.rs` `memory_bytes` | the cards' free bytes handed to `machine_plan`, and the proportional stage cut | inputs to the plan, not a decision |
| `offload.rs` `assign_layers` `settings.vram_budget >= fixed` | refuses a budget below the resident tensors | a validity check on a typed budget; the split itself is `layer_split` |
| `offload.rs` `check_swap_fits` | host budget against parked sessions | session parking, not weight placement |
| `offload.rs` `Level::new(...)` | the capacity of the LRU page store | runtime cache size, not placement |
| `stage.rs` `need + reserve <= free` | a remote stage's reserve | remote nodes have no tier profile yet |
| `core/fit.rs` `total <= free` | the download estimate | runs before any machine profile is read |

Still separate and not tiered: the VRAM only screening in `placement::fit_stage` (the inner loop of the stage search), the memory target in `solve::within`, the remote stage reserve in `stage.rs`, and the download size estimate in `core/fit.rs`.

## Residency selects the kernel (#2138)

`kir::residency::Residency` (`Vram`, `PeerVram`, `HostPinned`, `Nvme`, `Streamed`) is a field of `kir::gemm::Request` and part of the selection key: the memo key and the measured pick key include it, and the pick key text is unchanged for `Vram`. `Residency::load_path(sequential)` gives the load shape: `Direct` (pointer plus cp.async as today), `StagingRing` (sequential host or streamed reads), `ZeroCopy` (random host reads) or `RowGather` (nvme, through the row cache).

Plumbing: `Tier::residency()` maps a plan tier to a residency (pageable RAM and network have none), `StoragePlan::residency_of(dataset)` gives the residency holding most of a dataset's resident bytes, and `specrt::gemm::select_resident` passes it to `kir::gemm::select`.

Only `Vram` has kernels. `kir::gemm::select` refuses any other residency with an `Unsupported` error naming the residency, so a plan row cannot silently run the VRAM kernel against host memory. `vram_residency_selects_the_same_kernel_source_and_others_are_refused_until_built` (`crates/specrt/tests/cpu/gemm_select.rs`) checks for every linear, token count and weight kind of the 27B, 4B and 0.6B specs that `Vram` returns an equal choice and equal emitted source to `select`. The golden `gemm-select-sm120.txt`, `linear_unchanged` and `no_arch_names` stay green.

HostPinned was measured and stays refused (#2138 slice b): the same GEMV kernel reading mapped pinned host memory is 9 to 12 percent slower than the double buffered staging ring on GPU1, outputs bit identical, A/A spread under 0.8 percent ([../perf/host-pinned-gemv.md](../perf/host-pinned-gemv.md), `crates/specrt/tests/host_pinned_gemv.rs`). Host resident weights keep the staging ring. The KV split pass and the expert pointer table (slice c) wait on a second residency that clears the bar.

Tests: `crates/specrt/tests/cpu/storage_plan.rs` (fake machines and models) and the unit tests in `crates/specrt/src/storage/`.
