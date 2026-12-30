# Changelog

All notable changes to Inference Bench are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-30

### Added
- Qwen4-35B-A3B is served, one slot by default.
- DeepSeek V4.1: vision input, a DSpark block drafter for speculative decoding, int4 Engram tables, and experts offloaded to NVMe across two cards. DeepSeek-V4.1-Flash-1017 decodes at 7.4 tok/s on two cards ([scoreboard](docs/generated/perf/scoreboard.md)).
- `.basalt` model packs load and show in the library, including EXL3 trellis experts.
- MLX affine quantized checkpoints load.
- Logs: the app and `serve --log-file` write rotating JSON lines, `inference-bench log` shows, tails, exports and sets the level, and `log_keep_days` sets how long they are kept.
- `inference-bench-client`, a small crate for apps that need transcription or speech from a local server.
- Releases are published to the apt repository and the AUR.
- A stall watchdog and a scheduler debug endpoint.
- The storage plan is visible: `inference-bench launch <model> --plan` prints the dataset table (tier, resident of total, partial plan and miss policy, bytes per token, ceiling or unmeasured) and `--json` prints the same data. `/v1/models` carries `storage_plan` per loaded model, `/metrics` exports `inference_storage_*` per dataset and tier, and the app tier panel shows the table (cards on a phone). The Engram row says where the table lives.

### Changed
- Model specs, graphs and kernels are `.kir` files. A TOML spec of your own still loads in this release only: convert it with `inference-bench kirlang convert --write FILE.toml`.
- Without a placement setting, the planner uses every card.
- Offload planning is stage aware: the expert cache is sized from free VRAM and retries smaller, and KV, host pages and the row cache are budgeted per stage.
- Speech reads initialisms letter by letter, has a lexicon, and runs its CPU kernels on several threads.
- A request for a Kokoro voice model is refused with a 400, as the engine has none.
- The server logs one line per request and repeats of a failed load are kept quiet.
- `OffloadPlan` splits layers by the storage plan rows.

### Fixed
- DeepSeek V4.1 offload loads on two cards.
- Long contexts: the top k attention search is split over blocks, short contexts score at least top k keys, and the planned context stays within what the kernels can address.
- The Logs pane wraps at phone width.
- A duplex speech slot is freed before a new start is refused.

## [0.3.0] - 2026-12-02

### Added
- DeepSeek V4.1 family: its checkpoint format, fp8 32x32 and MXFP4 expert loading, Engram tables kept on the host, a tiny fixture and goldens.
- Fused speculative step, on by default (`runtime.fuse_speculate`), and a prebuilt set of CUBINs so a load does not need NVRTC unless a kernel is missing.
- Appliance images: a boot disk with A/B slots and a trial boot, a data disk found by label, xfs, netboot, qcow2 and USB images, a GPU image with the NVIDIA modules and prebuilt kernels, a driver host profile, and soft RoCE and RDMA bring-up in init. QEMU checks cover each of these and run in CI.
- kir: a Metal target (MSL), a HIP target design, a plan for every major platform, and a new `kirlang` crate with `inference-bench kirlang check` and `emit`.
- Delta-net prefill and row kernels, the SiLU sweep and the NVFP4 TMA GEMM are built by kir from descriptions, with new epilogues and a split last partial wave.
- YaRN rope extension is solved at server load, with a proof script.
- Windows wgpu probe reports host memory and one adapter per GPU, and wgpu is built into the Windows CLI and UI.

### Changed
- Prefill makes one call per step beside decoders, with a long prompt burst limit.
- The reciprocal SiLU is bit identical to the divide.
- The loadtest reports step gaps, time weighted ITL and fresh share.

### Fixed
- Think blocks the model opens itself are parsed, and the block is split when thinking is off.
- The load dialog memory line and process name fallbacks.
- The appliance mounts the boot partition again: the initramfs now carries `nls_iso8859_1`, which the FAT driver needs.
- The GPU payload check accepts a kernel that has `drm` built in.
- Workspace clippy errors are fixed and clippy is gated in CI.

## [0.2.1] - 2026-11-25

v0.2.0 was not published: the release did not build on aarch64 Linux, macOS or Windows. This release carries the same changes as 0.2.0 plus these fixes.

### Fixed
- aarch64 Linux: `cpubench` has a portable read loop where AVX-512 is not available.
- macOS: direct reads use `F_NOCACHE` instead of `O_DIRECT`, stale page files are found without `/proc`, and the wgpu backend refuses prelude, DiT, block residual and latent norm ops by name instead of failing to compile.
- Windows: the NVMe page file tier reads with positioned reads, direct reads fall back to buffered reads with a log line, and the RDMA link checks its peer with a portable peek.
- The hub chat template test pins the date it renders, so it no longer fails on the day after its fixture was made.
- CI builds aarch64 Linux, macOS and Windows on every pull request and master push.

## [0.2.0] - 2026-11-25

### Added
- New models: Gemma 4 (dense, 26B-A4B mixture of experts, E2B and E4B), Gemma 3n, Kimi Linear, Llama 4 (with its tiled vision tower), Qwen3 VL (with deepstack), Qwen3.8 Flash Next (four stream residual, n-gram embeddings and its multi token prediction layer), GLM-5.3 Flash (served from its mixed precision quant map, across two cards), GLM-4.5-Air, and GGUF i-quants IQ1 to IQ4.
- Image generation: `POST /v1/images/generations` with progress, a queue, previews and cancellation, an image load page and a Generate page, and FLUX.2 klein as the first model. `/v1/models` carries each model's type.
- A load page replaces the load dialog, with the common options first. The planner and the dialog use the same two GiB reserve per card, and a model too big for one card is shown as needing offload, with the cards, host memory and NVMe it needs.
- Offload: an NVMe expert tier, scored refill of the expert cache (now the default), pointer table kernels, KV swap and snapshots on the disk pool, and a read counter.
- The compiler: kernels are built only through kir, passes run from a typed plan (norm GEMVs from the prologue slot, store epilogues), a cost model with a dry run, a pass contract checked after every pass, and a Metal plan.
- Per request table: prefill rate is measured by the engine and shown only when 256 uncached tokens were prefilled; new queue and first token columns and a host busy flag.
- `/v1/capabilities`, a `doctor` command, a `warmup` command with a CUBIN cache, and a long prompt prefill that no longer stalls decode (default burst 16384 tokens, four long prompts in flight).
- A 5 percent bar for every speed change, a paired A/B tool, and one scoreboard.

### Changed
- Scored expert refill is the default offload policy.
- Chat templates render `generation` blocks, `break`, `strftime_now` and `| string` on maps as the Python templates do.
- Spec format 20.
## [0.1.1] - 2026-11-17

### Added
- Windows: when nvrtc is missing, the app downloads the two CUDA compiler DLLs from NVIDIA (checked against pinned checksums) the first time a model loads, with a progress bar.
- The Hardware tab has an in use switch for every GPU and every paired machine. Switched-off GPUs are left out of fit checks and loads.
- The load dialog shows the load plan per GPU, and Load stays available when the planner thinks a model will not fit.
- A Mac running the app can share its Metal GPU in a cluster.

### Changed
- The top and bottom bars sum VRAM and average utilisation over every GPU.
- Discover keeps Hugging Face's order, checks repos as they arrive, connects over IPv4 and fetches GGUF headers in one pass; a 25 repo search takes about 10 s instead of 33 s.
- Fit checks in Discover and the load dialog use the same multi-GPU planner.
- The Low memory profile changes ten options instead of four.
- The Models page header is one compact toolbar; library cards no longer show spec lines.
- Model folders save and rescan when changed.
- The load dialog scrolls on small windows, and long status lines are shortened.

### Fixed
- Pairing, the wire handshake and API key generation read `/dev/urandom` and failed on Windows.
- A missing nvrtc now gives one short message instead of a long library search list.

## [0.1.0] - 2026-11-17

### Added
- `inference-bench launch` (`--plan`, `--yes --no-tui`, `--status`, `--stop`, `--access local|lan`, `--output json`) and `inference-bench connect [app] [--check|--write]` for Claude Code, Codex, OpenCode, pi and agentbench. See docs/guides/server.md.
- Sharing the GPU: `lazy_load`, `min_free_vram_mib` (503 with `Retry-After`), `before_load`, `POST /load` and `POST /unload`, idle unload in app mode, `unloaded` in `/health` and `/v1/models`.
- vLLM named Prometheus series (`vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, TTFT and inter-token histograms, spec decode counters) beside ours.
- Spec files update themselves from GitHub: the app and `inference-bench-server` check at start and every 24 hours (ETag, size caps, parse check, atomic swap), keep the last 3 generations, and work offline from the cache or the snapshot built into every release. `inference-bench specs status|update|rollback`, a "check specs now" button, spec provenance on the Models page, spec update settings with a tag pin, `/admin/specs` and two metrics. See docs/guides/specs-update.md.
- `min_engine` in spec files: a spec for a newer engine is listed as needing a newer inference-bench instead of failing.
- Models and the server accept a spec name such as `qwen3-0.6b` where a spec path was needed.
- `run`, `matrix`, `logit-diff` and `results` commands, with results saved as JSON.
- OpenAI-compatible, `transformers` and specrt backends.
- The `inference-bench-ui` window with a matrix view, run history and charts.
- `crates/specrt`, the spec-driven CUDA runtime moved in from bench-suite.
- An LM Studio style window: a model library, a chat page on the shared egui_bench chat module, bench and server tabs, settings and logs.
- `inference-bench-server`, a headless OpenAI-compatible server with metrics, logging and a Dockerfile.
- Tensor-core prefill, split-K decode attention and batched paged decode attention in specrt, with measurements against llama.cpp and vLLM in `docs/generated/perf/scoreboard.md`.

### Changed
- Models run on the native engine in process, on a dedicated thread with cancel and panic containment; the `inference-bench-specrt` worker binary is gone. Other engines are benchmark targets only (`bench --target openai:URL`), and the transformers backend is removed. Old settings and server configs with backend entries still load.
