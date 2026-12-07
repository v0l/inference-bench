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

Each dataset is cut into at most 64 chunks (hot set datasets sorted by the stored hotlist skew). Chunks are sorted by decode bytes moved per resident byte, highest first, and each goes to the fastest legal tier with room, tiers ordered VRAM, peer VRAM, pinned RAM, pageable RAM, NVMe. Scratch datasets sort first. Whatever fits nowhere is reported as unplaced.

## Reading the plan

`StoragePlan.rows` is dataset, tier, units, resident bytes, total bytes, fraction and bytes moved per decode and prefill token. `partial` states each dataset that is not wholly in VRAM, for example `experts: 10240 of 10240 experts (8191 in vram0, 2049 in host pinned); not resident in vram: stream`. The bound is the slowest link: bytes per token on a tier divided by its measured bandwidth, flagged `ceiling, not a prediction`. There is no compute term.

## Machine profile on this desktop

`~/.local/share/inference-bench/hostbench.json`, written by `hostbench --profile`: pinned host to device 57.8 GB/s and pageable 25.8 GB/s (GPU1, 1, 18.9 and 64 MB copies), NVMe O_DIRECT 18.9 MB reads at `~/models-nvme` 12.1 GB/s at queue depth 4 (p50 5.9 ms), `/mnt/data` 6.9 GB/s, `/core` 0.39 GB/s (p50 143 ms). Only the `nvme_path` disk is the NVMe tier; `disks` lists every path measured, and `--not-nvme-tier` keeps a disk such as `/core` out of the tier. VRAM and peer bandwidth are not measured by hostbench, so a plan that moves bytes over those links reports `Unmeasured`.

## Chunking

A dataset is cut at its access unit (an expert, a layer, a row, a token cell). The chunk count is capped only to bound planner time (`MAX_CHUNKS`, 4096): a chunk then holds `ceil(units / cap)` units. `placement_moves_by_at_most_one_access_unit_when_the_chunk_cap_changes` shows caps 32, 64 and 256 move each dataset by at most two access units against the finest cut.

## Planned against the V4.1 Flash two card runs (#1858, #1864)

`crates/specrt/tests/cpu/storage_v41_flash.rs` builds the anatomy from the cached config and the safetensors headers (no weights read) and two 78 GB cards.

| | Engine runs | Plan |
|---|---|---|
| expert entry | 18,800,640 B | 18,800,640 B |
| expert slots in VRAM | 3,279 + 3,359 = 6,638 | 7,093 (3,116 + 3,977) |
| VRAM used per card | GPU0 78.2 GB, GPU1 75.0 GB | 74.8 GB each (78 GB budget minus 3 GiB headroom) |
| non expert weights per card | 13.1 GB and 12.2 GB (resident, stage 0 and 1) | 11.8 GB weights, 2.8 GB shared experts, 1.3 GB head, all on card 0 |
| Engram tables | NVMe, 512 MB row cache per table | NVMe, no row cache |
| host pinned | 24 GB for experts, split per stage | 24 GB for experts |

Where they differ: the plan fills each card with experts after the weights, so it keeps 7,093 slots where the engine kept 6,638, because the engine also reserves a KV pool and scratch (`kv_reserve`, 62 and 49 MB here) and takes the stage weights from each stage's own card (stage 1 holds its weights on card 1, the plan puts them all on card 0). The plan cannot yet represent the row cache (a pinned host budget for the Engram table, `runtime.offload.row_cache_mb`) or per stage budgets. Slice 4 adds a `RowCache` demand and a per card weight placement by layer range before the engine reads the plan.

Tests: `crates/specrt/tests/cpu/storage_plan.rs` (fake machines and models) and the unit tests in `crates/specrt/src/storage/`.
