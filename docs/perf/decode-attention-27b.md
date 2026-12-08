# batch_decode_attention on the 27B at 13k context

One `batch_decode_attention` launch, 27B-shaped layer (hd256, 24 heads, 4 KV heads, f16 KV), 8 sequences of 13000 keys, qlen 3, grid (4, 8, 64) of 256 threads. Measured with `ncu --set full` on desktop GPU1 (RTX PRO 6000 Max-Q, 188 SMs) through `crates/specrt/tests/decode_attention.rs` (`batch_decode_attention_speed_on_a_27b_shaped_layer`, `SPECRT_DECODE_MAX_CTX=16384 SPECRT_DECODE_SEQS=8 SPECRT_DECODE_CTX=13000 SPECRT_DECODE_QLEN=3`). ncu needs admin rights for GPU counters here (`RmProfilingAdminOnly=1`), so it runs under `sudo`.

| Metric | Value |
|---|---|
| Duration | 292 us |
| DRAM throughput | 89.75 % of peak (1.53 TB/s) |
| L2 hit rate | 10.9 % (a streaming read) |
| L1 hit rate | 9.8 % |
| SM throughput (issue slots busy) | 30.3 % |
| Tensor pipe | 25.5 % |
| Achieved occupancy | 32.3 % (15.5 warps per SM), limited by 128 registers and 40 KB shared memory per block, 2 blocks per SM |
| Active / eligible warps per scheduler | 3.86 / 0.56 |
| Stall, L1TEX scoreboard | 4.6 of 11.9 cycles per issued instruction (38.6 %) |
| Waves | 5.45 (2048 blocks, 376 resident); the last wave is 45 % full |
| Register spills | 0 |

Reading: the f16 kernel is DRAM bound at about 90 percent of peak. Eligible warps are low because the warps wait on cp.async data, which is what a bandwidth bound kernel looks like. More bytes in flight or a different grid can gain at most the remaining 10 percent. The tail (0.45 of a wave of 5.45) costs about 4 percent at most.

## Sweeps on the one kernel (A/A control 0.307, 0.308, 0.309 ms, spread 1 percent, bar 5 percent = 0.015 ms)

| Change | min ms |
|---|---|
| keys per tile 16 / 32, stages 2 to 4 | 0.303 to 0.313 |
| chunk 256 / 512 / 1024 | 0.308 / 0.315 / 0.351 |
| resident wave 96 / 188 / 376 / 752 | 0.303 to 0.307 |

Nothing beats the spread. The harness panics for keys 32 with 3 stages and keys 64 with 2 stages at `set_attribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`: the requested tile (98 KB and 131 KB plus the reduce buffer) is over the 99 KB per block opt-in limit of sm_120.

## fp8 KV (kv_dtype = "fp8", kv_f16_layers = 0), nsys of the server, 8 rows per round

| | f16 KV | fp8 KV |
|---|---|---|
| attention per round (19 calls) | 5.40 ms | 5.41 ms |
| per call | 284 us | 296 us |
| combine per round | 0.50 ms | 0.33 ms |
| round span | 35.96 ms | 35.55 ms |

fp8 reads half the bytes and takes the same time, so the fp8 path is not DRAM bound: it runs at about 0.72 TB/s of fp8 bytes. It converts e4m3 to f16 per fragment and reads V through scalar `byte_at` loads in `DEC_V_FRAG` (`crates/kir/src/cuda/attention/decode.rs`). That is the only lever the data shows: a DRAM bound fp8 kernel would take about 150 us per call, 2.7 ms less per round.

## fp8 KV on the standalone harness (issue 2108)

`SPECRT_DECODE_KV=fp8` in `decode_attention.rs` runs the same launch with `kv_dtype = fp8`, `kv_f16_layers = 0` (1 byte per element plus a 4 byte scale per row; the speed test fills the pool in that layout and prints an output digest). `ncu --set full --clock-control none`, 8 sequences of 13000 keys, qlen 3, GPU1.

| Metric | f16 | fp8 |
|---|---|---|
| Duration (ncu) | 292.7 us | 227.7 us |
| Harness min (3 runs) | 0.312, 0.313, 0.312 ms | 0.253, 0.251, 0.253 ms |
| DRAM throughput, % of peak | 89.8 | 60.0 |
| Issue slots busy | 32.4 % | 50.3 % (47.8 % active) |
| Instructions executed | 126.6 M | 155.4 M |
| Registers, occupancy | 127, 2 blocks per SM, 32 % | same |
| Top stalls per issued instruction | long scoreboard 4.5 | wait 1.7, mio throttle 1.2, not selected 0.95, math pipe throttle 0.74 |
| Shared load bank conflicts | n/a | 66 k of 18.4 M wavefronts (0.4 %) |

Reading: on the harness fp8 is already 19 percent faster than f16, but at 60 percent of DRAM peak. It is issue bound, not memory bound: 23 percent more instructions than f16 and 1.5 times the issue slot use, stalls spread over fixed latency, shared memory pipe and convert pipe throttle. Bank conflicts are not the problem.

One change tried: V fragment as four 16 bit pair loads and `__byte_perm` instead of eight byte loads (the packed cvt was already used). A/A control 0.253, 0.251, 0.253 ms; with the change 0.255, 0.253, 0.253 ms; same digest. No gain, reverted. Keys per tile 16 / 32 and stages 2 to 4 on fp8: 0.245 to 0.294 ms, 16 keys with 2 stages (the default) is best.

Not done: a change that cuts the instruction count (cp.async V into a transposed ldmatrix layout) or the 127 register limit that holds occupancy at 2 blocks.

### Server trace rerun and harness matching

`nsys1673.sh` on this branch (27B NVFP4, MTP k=2, `--max-num-seqs 8`, 8 requests of 12k to 14k context, GPU1), `kv_dtype = "fp8"` with `kv_f16_layers = 0` (the server log confirms `fp8 KV: 0 of 16 attention layers keep f16 KV`). Grid (4, 8, 64) for the full 8 sequence rounds, 19 calls per round.

| Run | rounds | median per call | p25 to p75 |
|---|---|---|---|
| fp8 run 1 | 103 | 303.7 us | 301.5 to 305.2 |
| fp8 run 2 (A/A) | 103 | 314.6 us | 312.7 to 315.9 |
| f16 | 95 | 325.4 us | 315.9 to 332.1 |

The A/A spread of the server is 3.6 percent. fp8 is 3 to 7 percent faster than f16 in the server, so the earlier 296 against 284 us (fp8 slower) is not reproduced: it was a different config or a loaded run. Harness against server: f16 0.31 against 0.325 ms, fp8 0.251 against 0.304 to 0.315 ms. fp8 loses about 20 percent going into the server and f16 about 4 percent.

Harness axes matched one at a time, fp8 and f16 each: a 20 GB pool with scattered pages 0.250 / 0.311 ms (no change from the compact pool); 3000 timed launches back to back 0.251 / 0.309 ms minimum (median 0.295 / 0.365, the card clocks down on f16 first); lengths 14000 down to 12000 across the 8 sequences 0.250 / 0.313 ms; down to 8000 0.221 / 0.268 ms. None of the page table, the sequence mix or the launch count moves fp8 toward the server figure. The remaining 20 percent of the fp8 server call is not explained by the launch shape; it is likely the card clock or memory contention while the server runs other kernels around the attention (nsys per kernel time under CUDA graphs), and needs a server side counter run (ncu on the server launch) to place.

The harness now fails on an all zero or non finite output. The 8 key, 4 stage tile that read 0.164 ms produced all zeros for f16 as well as fp8: the launch failed (its shared memory request does not match the generated kernel), so it computed nothing and the time was meaningless. The earlier reading was wrong and the default tile stands.

## The issue's vLLM comparison

`vllm1673-long.sh` runs vLLM with `--kv-cache-dtype fp8`, MTP k=2 (3 rows), 8 sequences, 13000 token prompts, so its `kernel_mha` reads fp8 KV: 8 x 13000 x 4 x 256 x 2 bytes = 213 MB per call. 16 calls in 0.95 ms is 59 us per call, 3.6 TB/s, over twice this card's 1.7 TB/s peak. That cannot be a full pass over 13k keys. Either the profiled steps had shorter sequences (the profile window starts after a warm run and the 40 token outputs end quickly) or `kernel_mha` is only part of vLLM's attention. The trace is not kept in the repo or in /tmp, so this is not resolved here. The fair comparison per byte is our fp8 path (296 us for 213 MB, 0.72 TB/s) against a DRAM bound floor of about 140 us per call, not against 59 us. The f16 path is already at 90 percent of DRAM peak.

## Why fp8 is slower in the server than on the harness (issue 2129)

Same 27B config, `kv_dtype = "fp8"`, `kv_f16_layers = 0`, `nsys1673.sh` plus `ncu --clock-control none --set full -k regex:batch_decode_attention --launch-skip 1500 --launch-count 1` on one full 8 sequence launch, GPU1, clocks sampled with `nvidia-smi -lms 200`.

| | harness fp8 | server fp8 | server f16 |
|---|---|---|---|
| Grid, block, registers, shared per block | (4,8,64) x 256, 127, 24.8 KB | identical | 128 regs, same grid |
| Achieved occupancy | 32 % | 31.9 % | 32.0 % |
| ncu duration | 227.7 us | 246.6 us | 243.2 us |
| SM clock during the ncu launch | n/a | 1.93 GHz | 1.78 GHz |
| DRAM throughput | 60.0 % | 47.4 % | 84.7 % |
| Issue slots busy | 50.3 % | 46.8 % | 41.6 % |
| Executed instructions | 155.4 M | 167.4 M | 135.8 M |
| nsys median per call (1581 launches) | 248 us (min) | 294.4 us (p25 to p75 293.2 to 295.6) | 320.0 us (317.2 to 323.0) |
| SM clock, busy samples: median, min, max | 2272 flat, 79 W | 1627, 1432, 2355 MHz, 300 W | 1545, 1447, 2355 MHz |

Cause: the SM clock. The harness holds 2272 MHz at about 79 W. During the server run the card sits at its 300 W power limit and the SM clock is 1.4 to 1.7 GHz for most samples. The kernel is the same in both (grid, registers, shared memory, occupancy, no spills); ncu duration of the server launch is 246.6 us at 1.93 GHz against 227.7 us at 2.27 GHz on the harness. The 7 percent more instructions in the server launch come from its real length mix.

Harness with the SM clock locked (`nvidia-smi -lgc`), 8 x 13000, qlen 3:

| SM clock MHz | fp8 ms | f16 ms |
|---|---|---|
| 1600 | 0.312 | 0.377 |
| 1900 | 0.262 | 0.341 |
| 2272 | 0.252 | 0.312 |

fp8 at 1.6 to 1.9 GHz gives 0.26 to 0.31 ms, which brackets the server 0.294 ms. fp8 is issue bound so it follows the clock; f16 loses about as much in relative terms. Locking the clock at 2272 MHz for a whole server run did not help (the busy samples still read 1.4 to 1.6 GHz, the power limit wins) and the locked run was slower (fp8 310.8 us, f16 345.0 us), so a lock is not a fix.

Conclusion: no kernel or launch difference exists; the gap is the measurement setup, an idle card clock on the harness against a power limited clock in the server. Compare fp8 with f16 inside the server only: 294.4 against 320.0 us, 8 percent faster, server A/A spread 3.6 percent. The 1.1 ms per round at harness speed is not available. No code change.
