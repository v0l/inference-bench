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

Tests: `crates/specrt/tests/cpu/storage_plan.rs` (fake machines and models) and the unit tests in `crates/specrt/src/storage/`.
