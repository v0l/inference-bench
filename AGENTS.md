# AGENTS.md

A Rust LLM server and desktop app on its own engine, `specrt`. Crates: `specrt` (engine), `kir`, `core`, `server`, `cli`, `ui`.

## Build

```bash
export CARGO_TARGET_DIR=/mnt/data/cargo-target/inference-bench-<issue>
export CARGO_BUILD_JOBS=4
cargo build --release
cargo test -p inference-bench-specrt
```

- Use a per-issue target dir. The default one is shared and parallel sessions overwrite each other's binaries.
- Run cargo under `systemd-run --user --wait --collect -P -q -p MemoryMax=10G -E CARGO_TARGET_DIR=/mnt/data/cargo-target/inference-bench-<issue> -E CARGO_BUILD_JOBS=3 --working-directory=$PWD nice -n 19 cargo ...`. The `-E` flags are required: systemd-run does not pass the shell's exported variables, so without them the build lands in the shared target dir. Anything that loads weights uses `MemoryMax=16G -p MemorySwapMax=0`. The same applies to the GPU: inside `gpu-run 1 -- systemd-run ...`, pass `-E CUDA_VISIBLE_DEVICES=1 -E CUDA_DEVICE_ORDER=PCI_BUS_ID` or the job lands on GPU0, the user's card.
- A GPU check named in your brief is not optional because the user's app is serving. If GPU1 shows at least 2000 MiB free, run it as `~/.agents/bin/gpu-run 1 --min-free 2000 -- <cmd>` (compile with `--no-run` first, lock only around the binary). Skip it only when GPU1 has less free than that, and then report the free figure you read.
- Put every GPU run under the per-GPU lock: `~/.agents/bin/gpu-run 1 -- <cmd>` (see the GPUs section). Scripts under `crates/specrt/scripts` expect to be started that way and exit with a hint when `CUDA_VISIBLE_DEVICES` is unset.
- Everything configurable lives in the model spec TOML or the server config. Env vars are deprecated dev overrides.
- A `.kir` file is to kir what a `.cu` file is to nvcc: it holds the compute code (loops, loads and stores, shared memory, sync, reductions, tiling), and the compiler in `crates/kir` and `crates/kirlang` turns it into kernels for each target. New compute goes in a `.kir` file. Do not add kernel bodies as Rust strings, `.cu`, `.wgsl` or `.metal` files, or a new `family` whose body lives in Rust; when kirlang cannot say something, extend kirlang and kir generically. The Rust bodies that exist today are being moved out (#4723).
- No code comments. Commit subjects are short, no trailers.

## Docs

`docs/README.md` indexes every doc with the code it describes: `design/` (how each area works now), `models/`, `guides/` (testing, perf pass, server, specs update), `generated/` (written or read by scripts and tests), `img/`.

- Update the area doc in the same change as the code; docs describe the current code only. For how a doc or a default got here, use `git log -p -- docs/<file>` and the issue.
- No dated logs, run output or measurement diaries in docs: results go in the issue and the commit message; a doc keeps one current measured table with its date and commit.
- No new doc without an index line in `docs/README.md`; `crates/kir/tests/docs_links.rs` fails on an unindexed file, a broken link or a named path that does not exist.

## Testing

Read `docs/guides/testing.md`. It has the tiers, every test file, the exact commands, reference data and speed measurement rules.

- Before a branch is reported done, run `scripts/ci-local.sh` (the CI commands: clippy with `-D warnings`, then the nextest CPU suite, no GPU) and paste its summary line. A red CI is fixed in the code or the test, never retried.
- Integration tests link once per crate: a new file in `crates/<crate>/tests/` gets a `mod` line in `tests/suite.rs`, or in `tests/gpu.rs` when every test in it needs a GPU or a real model. Run one file as `cargo test -p inference-bench-specrt --test suite cpu::spec::`.
- Keep the gate small. Test one behaviour once. A matrix over every spec goes through `specs::specs_where`, which runs a covering set in the gate and everything in `scripts/ci-sweep.sh`. Shared helpers live in `tests/common/`, never copied. Timings, dumps, screenshots and real models are `#[ignore]`. `scripts/test-budget.sh` fails the gate over 40 s for one test or 900 s of test time in total; make the test cheaper, do not raise the budget.

## Perf passes

The standard per-architecture speed loop is `docs/guides/perf-pass.md` (`crates/specrt/scripts/perfpass.sh <family>`); results land in `docs/generated/perf/scoreboard.md`.

## GPUs

The desktop has two GPUs. GPU0 belongs to the user's running app (inference-bench-ui on :8001). Never touch it, never stop or restart the app, never start work on GPU0. `running_seqs` on :8001 says nothing about GPU1.

GPU1 is free for workers. Always use it through the per-GPU lock: `~/.agents/bin/gpu-run 1 -- <cmd>`. Never use `gpu-run any` (it can pick GPU0) and never set `CUDA_VISIBLE_DEVICES=0`.

Compile first (`cargo test --no-run` or a build). Take the lock only around the GPU binary, never while compiling. Several workers share GPU1, so keep windows short and release the lock the moment the run is done.

Run the cheapest tier that can fail because of your change: CPU, then tiny fixtures on GPU, then a synthetic 27B-shaped layer, then the real model. The real 27B NVFP4 weights fit one 95 GB card, so the real27b, serving, mtp and kv_dtype suites and loadtests run on GPU1. Running them and pasting the `test result:` lines is your job. Only a run that needs both GPUs (tp2, two-GPU placement) is left to the supervisor: give the exact command in your report.

Never stop or restart `local-llm.service` or touch anything on the Spark without the user.

## Merging

Work on your issue branch and commit there. Do not push or merge. Merges happen through the supervisor.
