# HostPinned GEMV against the staging ring

Negative result (#2138 slice b): reading GEMV weights straight from mapped pinned host memory is 9 to 12 percent slower than the staging ring, so `Residency::HostPinned` keeps its `Unsupported` refusal in `kir::gemm::select` and no kernel selection changed.

## What was compared

Same GEMV kernel both ways (the shared `down_proj_f4` and `qkv_proj` emissions, byte identical to the `Vram` selection), same launch geometry, only the weight pointer differs.

| Path | Weight source |
|---|---|
| staged (A) | per call: async copy of the matrix from pinned host memory into one of two device slots on a copy stream, an event hands the slot to the compute stream, the GEMV reads device memory. Double buffered, the copy of call i+1 overlaps the GEMV of call i. |
| mapped (B) | the GEMV reads the pinned allocation through its `cuMemHostGetDevicePointer` address. No copy. |

Pinned host buffers are allocated with `CU_MEMHOSTALLOC_DEVICEMAP`, 21 to 32 distinct matrices (about 1.5 GB) rotate so no run is served from cache. A chain is 32 calls timed with events on the compute stream, 21 paired rounds, order alternating each round, per chain time in microseconds, the ratio of each pair is the unit. Outputs of both paths are compared word for word (float bits) on 4 matrices per shape: identical, and not all zero.

Harness: `crates/specrt/tests/host_pinned_gemv.rs`, run as `SPECRT_HOST_PINNED_OUT=<file> ~/.agents/bin/gpu-run 1 --min-free 2000 -- <gpu test binary> host_pinned_gemv:: --ignored --nocapture`. GPU1, RTX PRO 6000 Max-Q, 188 SMs, user app on GPU0 untouched.

## Results

Ratio is the second path over the first, below 1 means the second is faster. Spread is (max - min) over median of the 21 paired ratios.

| Shape | Control | Median ratio | Spread | p10 to p90 |
|---|---|---|---|---|
| down nvfp4 n=5120 k=17408, 50.1 MB | A/A staged, staged | 1.0000 | 0.0020 | 0.0012 |
| | A/A mapped, mapped | 0.9998 | 0.0072 | 0.0040 |
| | A/B mapped over staged | 1.1203 | 0.0032 | 0.0019 |
| qkv fp8 n=14336 k=5120, 75.8 MB | A/A staged, staged | 1.0000 | 0.0012 | 0.0007 |
| | A/A mapped, mapped | 0.9999 | 0.0065 | 0.0020 |
| | A/B mapped over staged | 1.0908 | 0.0009 | 0.0007 |

| Shape | staged | mapped |
|---|---|---|
| down nvfp4 | 870.6 us, 57.6 GB/s | 975.3 us, 51.4 GB/s |
| qkv fp8 | 1313.5 us, 57.7 GB/s | 1432.8 us, 52.9 GB/s |

The bar is the larger of the A/A spread (at most 0.0072) and 5 percent, so 5 percent. Mapped is 12.0 and 9.1 percent slower, far outside the noise, so it does not clear the bar in the useful direction. Both paths sit near the PCIe ceiling of this host (about 58 GB/s for the staged copy), which is the real limit for any host resident weight: the copy engine is already saturated by the double buffered ring and the SM side reads add latency instead of hiding it.

## Consequence

The HostPinned load path stays `Residency::load_path` metadata. The staging ring remains the host resident path. Slice (c) (KV split pass, expert pointer table) is not started: it builds on this second residency, which did not clear the bar.
