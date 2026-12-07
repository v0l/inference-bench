# gdn_verify and the linear attention projections on the 27B, batch 8 MTP round

One launch of each kernel at the 27B NVFP4 shape (48 linear layers, 48 value heads, key dim 128, hidden 5120, 8 sequences of 3 rows, 24 rows), desktop GPU1 (RTX PRO 6000 Max-Q, 188 SMs). Measured with `ncu --set full --clock-control none` (needs `sudo` here, `RmProfilingAdminOnly=1`) through the test binaries `gdn_speed` (`SPECRT_GDN_STATE=f32 SPECRT_GDN_SEQS=8`), `gemm_select_speed` (`SPECRT_SWEEP_LINEARS=lin_in,lin_out SPECRT_SWEEP_TOKENS=24`) and `lin_ba_rows` (`lin_ba_rows_speed_on_a_27b_in_proj_ba`, `SPECRT_BA_TOKENS=24`). Byte floor time uses the measured read probe of this card, 1671 GB/s.

| Kernel | ncu us | Min bytes | Floor us | Of floor | DRAM % of peak | Limit |
|---|---|---|---|---|---|---|
| `gdn_verify` read only (no pending replay), grid (48, 8) x 512 | 31.3 | 25.2 MB state read | 15.1 | 2.1x | 50 | barrier 13.4 and long scoreboard 14.3 cycles per issue, lg throttle 7.0, 65 % warps active, 2 blocks per SM (63 registers) |
| `gdn_verify` replay and store, same grid | 38.7 | 25.2 MB read + 25.2 MB written | 30.2 | 1.28x | n/a | same as above |
| `lin_in_f8` (16384 x 5120 fp8), grid 256 x 128 | 60.2 | 83.9 MB weights | 50.2 | 1.20x | 82 | long scoreboard 12.7, barrier 5.4, 11 % warps active, 96 registers, 3 blocks per SM by shared memory |
| `lin_in_f8s32` (the sweep's best at 24 rows) | 62.8 (event timed) | 83.9 MB | 50.2 | 1.25x | n/a | n/a |
| `lin_out_f8s32` (5120 x 6144 fp8), grid (40, 5) x 128 | 24.2 | 31.5 MB weights | 18.9 | 1.28x | 77 | 36.6 % memory busy, long scoreboard |
| `lin_ba_rows` (96 x 5120 bf16), grid 96 x 256 | 37.6 cold, 19.5 with the weight warm in L2 | 0.98 MB weights | 0.6 | latency bound | 2.3 | 96 blocks on 188 SMs (0.13 waves), 16 % warps active, long scoreboard 24.3 cycles per issue |

In the server the per call times are larger than the isolated ones (gdn_verify 48 us, lin_in 66 us, lin_ba 36 us), because the weights are not in L2 and the kernels run next to the others.

## Reading

- `lin_in_f8` and `lin_out_f8s32` run at 77 to 82 percent of DRAM peak, 1.2x and 1.28x of the byte floor. They are not within 10 percent, but a fp8 GEMV tile at 8 rows rarely gets past 85 percent; the best of the swept candidates is within 2 percent of what `select` picks (ratio 1.012 and 1.023). Nothing in the kernel table is a free win here.
- `gdn_verify` as it runs in the round (replay and store of the state) is at 1.28x of its read plus write floor. Read only it is at 2.1x, so the kernel does not stream the state at full rate: barriers inside the row loop and long scoreboard stalls. Round saving if it reached the floor: 48 x (38.7 - 30.2) = 0.4 ms of a 36 ms round, 1.1 percent.
- `lin_ba_rows` is latency bound, not byte bound: a 1 MB weight read takes 19.5 us warm because 96 blocks of 8 warps leave most SMs idle.

## What was tried (one change, A/A spread 0.1 us)

`BA_ROWS_THREADS` in `crates/kir/src/gemv.rs`, 24 rows, event timed over 48 rotating weight copies, three runs each (min over 10 passes):

| Threads | 8 rows us | 24 rows us |
|---|---|---|
| 256 (current) | 9.6, 9.6, 9.6 | 19.6, 19.5, 19.6 |
| 320 | 9.0, 9.0, 9.0 | 16.3, 16.3, 16.3 |
| 640 | 8.2, 8.1, 8.2 | 13.4, 13.4, 13.4 |

640 threads is 31 percent faster per launch at 24 rows and passes `lin_ba_rows_matches_the_tile_path_on_a_random_27b_in_proj_ba`, but it saves 48 x 6.1 us = 0.29 ms per round, 0.8 percent of a 36 ms round. That is under the 5 percent bar and it changes the emitted text of `lin_ba_rows`, which the `linear_unchanged` golden (`tests/golden/master_linear_27b.txt`) pins, so it was reverted and not kept.

## Verdict

Negative. Summing the gap to the byte floor of every kernel in the table (gdn_verify 0.4 ms, lin_in 0.5 ms, lin_out 0.3 ms, lin_ba 0.3 ms) gives about 1.5 ms of a 36 ms round, 4 percent, with the floors not reachable in practice. No single kernel clears the 5 percent round bar, so no change was kept. The largest remaining lever is `gdn_verify` read rate (barriers and scoreboard stalls in its row loop), worth at most 1 percent of the round.

## The vLLM comparison

Not run and unverified: the figures in the issue (`gdn` path at 5.5 ms less per round) have no kept trace, and a per row comparison needs a vLLM run of about 40 GB on GPU1 with an nsys trace kept under `docs/generated/perf/`. This page does not claim a gap to vLLM either way.
