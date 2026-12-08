# Storage plan

Every memory consumer of a model is a `Dataset`, every place bytes can live is a `Tier`, and `specrt::storage::plan` is a pure function that places each dataset across the tiers of one machine. Slices 1 to 3 of #2111 are built: the dataset list, the tiers with the stored machine profile, and the plan with partial loads and ceilings. The engine does not read the plan yet.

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

`Tier` is `Vram(card)`, `PeerVram(card)`, `HostPinned`, `HostPageable`, `Nvme` or `Network`. Capacity is measured: free VRAM per card minus the reserve, available RAM minus the RAM reserve, free space of the NVMe path. A unified memory machine is one pool. A machine with no card places everything in pageable RAM.

Bandwidth comes only from the stored profile (`MachineProfile`, `hostbench.json` in the data dir), written by `hostbench --profile` from the pinned and pageable copies of 16 MiB and larger and the NVMe O_DIRECT reads of 16 MiB and larger, and merged with earlier runs. When a tier that carries traffic has no measured number the bound is `Unmeasured` and no speed is given.

## Placement rule

Each dataset is cut into chunks at its access unit (see Chunking). Chunks are sorted by decode bytes moved per resident byte, highest first, and each goes to the fastest legal tier with room, tiers ordered VRAM, peer VRAM, pinned RAM, pageable RAM, NVMe. Scratch datasets and the embedding sort first. A demand that names a card (a pipeline stage owns a layer range, its weights, shared experts, KV, state and scratch live on that stage's card) is only offered that card's VRAM, plus the host tiers. Whatever fits nowhere is reported as unplaced.

## Reading the plan

`StoragePlan.rows` is dataset, tier, units, resident bytes, total bytes, fraction and bytes moved per decode and prefill token. `partial` states each dataset that is not wholly in VRAM, for example `experts: 10240 of 10240 experts (8191 in vram0, 2049 in host pinned); not resident in vram: stream`. The bound is the slowest link: bytes per token on a tier divided by its measured bandwidth, flagged `ceiling, not a prediction`. There is no compute term.

## Machine profile on this desktop

`~/.local/share/inference-bench/hostbench.json`, written by `hostbench --profile`: pinned host to device 57.8 GB/s and pageable 25.8 GB/s (GPU1, 1, 18.9 and 64 MB copies), NVMe O_DIRECT 18.9 MB reads at `~/models-nvme` 12.1 GB/s at queue depth 4 (p50 5.9 ms), `/mnt/data` 6.9 GB/s, `/core` 0.39 GB/s (p50 143 ms). Only the `nvme_path` disk is the NVMe tier; `disks` lists every path measured, and `--not-nvme-tier` keeps a disk such as `/core` out of the tier. VRAM and peer bandwidth are not measured by hostbench, so a plan that moves bytes over those links reports `Unmeasured`.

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
| expert slots in VRAM, stage 0 | 3,279 | 3,468 (+189, 5.8 percent) |
| expert slots in VRAM, stage 1 | 3,359 | 3,502 (+143, 4.3 percent) |
| VRAM used per card | GPU0 78.2 GB, GPU1 75.0 GB | 74.8 GB each (78 GB budget minus 3 GiB) |
| non expert bytes on the card | 13.06 GB and 12.16 GB (`device_in_use` at cache build) | 9.58 GB and 8.94 GB |
| KV reserve | 62.4 MB and 48.8 MB | 58.5 MB and 48.8 MB |
| Engram tables | NVMe, 512 MB row cache per table | NVMe, 2 tables x 512 MB row cache reserved in host pinned |
| host pinned for experts | 12 GB per stage | 24 GB less the row caches, shared by both stages |

The plan is not within rounding of the engine and is not made to match. The whole gap is the non expert bytes: 13.06 GB against 9.58 GB is 3.48 GB, which is 185 slots of 18.8 MB, and 12.16 against 8.94 is 3.22 GB, 171 slots. The engine measures `device_in_use` from the card's free memory (`baseline_free - free`, `crates/specrt/src/runtime.rs`), so it also counts the CUDA context, the loaded kernel modules, the decode buffers and the other allocations the plan does not model. The plan counts weights, shared experts, embedding or head, scratch and activations only. Two further differences are not modelled: the engine splits the 24 GB host budget per stage while the plan pools it, and the stage cut and context come from the run configuration, which the plan takes as given.

Tests: `crates/specrt/tests/cpu/storage_plan.rs` (fake machines and models) and the unit tests in `crates/specrt/src/storage/`.
