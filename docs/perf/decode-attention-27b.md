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

## The issue's vLLM comparison

`vllm1673-long.sh` runs vLLM with `--kv-cache-dtype fp8`, MTP k=2 (3 rows), 8 sequences, 13000 token prompts, so its `kernel_mha` reads fp8 KV: 8 x 13000 x 4 x 256 x 2 bytes = 213 MB per call. 16 calls in 0.95 ms is 59 us per call, 3.6 TB/s, over twice this card's 1.7 TB/s peak. That cannot be a full pass over 13k keys. Either the profiled steps had shorter sequences (the profile window starts after a warm run and the 40 token outputs end quickly) or `kernel_mha` is only part of vLLM's attention. The trace is not kept in the repo or in /tmp, so this is not resolved here. The fair comparison per byte is our fp8 path (296 us for 213 MB, 0.72 TB/s) against a DRAM bound floor of about 140 us per call, not against 59 us. The f16 path is already at 90 percent of DRAM peak.
