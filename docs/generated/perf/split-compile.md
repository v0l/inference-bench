# NVRTC split compile: determinism and cold compile time

Measured with `split_compile_study` in `crates/specrt/tests/kernel_static.rs` (`SPLIT_STUDY_OUT=<dir> cargo test --release -p inference-bench-specrt --test suite -- kernel_static:: --ignored split_compile_study`), sm_120a, NVRTC 13.2, 48 core desktop CPU, CPU only, three builds per cell. Register and stack figures from `cuobjdump -res-usage`.

| module | jobs | wall s (3 runs) | distinct cubins in 3 builds | `flash_mma` regs/stack B | `batch_decode_attention` regs/stack B |
| --- | --- | --- | --- | --- | --- |
| 27b-nvfp4 | 1 | 21.9, 20.7, 21.7 | 1 | 255 / 32 | 128 / 0 |
| 27b-nvfp4 | 8 | 8.7, 9.0, 9.0 | 3 | 255 / 32, 32, 32 | 164, 125, 125 / 0 |
| 122b-nvfp4 (256 experts) | 1 | 14.4, 14.4, 14.1 | 1 | 255 / 32 | 128 / 0 |
| 122b-nvfp4 (256 experts) | 8 | 5.6, 5.7, 5.6 | 3 | 255 / 40, 192, 192 | 120 / 0 |
| 122b-e128 | 1 | 14.4, 14.3, 14.2 | 1 | 255 / 32 | 128 / 0 |
| 122b-e128 | 8 | 5.7, 5.8, 5.8 | 3 | 255 / 40, 40, 40 | 128, 120, 128 / 0, 0, 16 |
| 4b-bf16 | 1 | 8.6, 8.5, 8.7 | 1 | 255 / 32 | 128 / 0 |
| 4b-bf16 | 8 | 3.4, 3.5, 3.5 | 3 | 255 / 40, 40, 192 | 158, 119, 119 / 0 |

Every module at 8 jobs gave three different binaries from the same source; at 1 job the three were byte identical, and `flash_mma` and `batch_decode_attention` have the same spill in every module. The 192 B `flash_mma` is 17 to 22% slower (#1158).

Decision: the default is 1 job. It costs 5 to 13 s more on a cold cache (27B: 21.7 s against 9.0 s, 122B: 14.3 s against 5.7 s) and nothing on a warm one, since the cubin is cached by source, arch and versions. `[runtime] compile_jobs` still raises it.

## Byte identity at 1 job

Two builds of the 27B module at 1 job, with another module compiling on a second thread, were not always byte identical: `--test jit` failed 4 of 20 runs (a process-wide mutex around NVRTC did not help: 4 of 16 runs failed with it, so it is not shared state between concurrent programs). In a captured pair the cubins differ in size (6051248 against 6051392 B), the per-kernel register, stack and shared counts from `cuobjdump -res-usage` are identical, and the SASS differs in code (register numbering and instruction order, first in `qkv_f8s8`, about 1500 diff lines). So NVRTC 13.2 is not strictly deterministic at 1 job either, but unlike 8 jobs it has not changed the register or stack figures of any kernel in any of the builds measured. The jit test therefore compares `cuobjdump -res-usage` of the two builds, not the bytes; with that comparison `--test jit` passed 20 of 20 runs.
