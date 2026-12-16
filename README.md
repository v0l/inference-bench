<img src="assets/icon.svg" width="64" alt="">

# inference-bench

A local LLM server and desktop app, in the style of LM Studio, on its own CUDA engine, `specrt`:
a searchable model library with downloads, chat, and an OpenAI-compatible server. A new model is a
TOML spec, and specs update themselves from GitHub.

Part of the [bench suite](https://github.com/v0l/bench-suite), a launcher that installs, updates
and starts it alongside the other bench tools.

## Engine

Every model the app loads, chats with or serves runs on the native engine in `crates/specrt`, where
a new model is a TOML file. It runs on a dedicated thread inside the process: a cancelled reply stops
at the next decode chunk, and a CUDA error, an out of memory or a panic in the engine comes back as an
error on that request instead of taking the app down.

Comparing our speed with llama.cpp or vLLM on the same model and hardware is dev tooling, not an app
feature: it lives in the `inference-bench bench`, `batch` and `matrix` commands below and has no
screen. The app never talks to another engine.

The name `specrt` is kept on purpose, even though it is the only engine the app runs. It names the spec-driven design and appears in saved results, so renaming would break result history for no visible gain. Revisit only if the engine stops being spec-driven; the plan then is crate `inference-bench-engine` and `specrt` accepted as an alias in stored results.

## Command line (dev tooling)

```
inference-bench run --model Qwen/Qwen3-0.6B --prompt-file p.txt
inference-bench bench --target openai:http://localhost:8080 --label llama.cpp --model qwen3 --prompt-len 512
inference-bench batch --model Qwen/Qwen3-0.6B --sizes 1,4,16
inference-bench matrix matrix.toml
inference-bench logit-diff --model crates/specrt/specs/qwen3-0.6b.kir --reference out/qwen3-0.6b.ref.json
```

`run` always uses the native engine. `bench`, `batch` and `matrix` take a target: `native` (the
default) or `openai:URL`. A matrix file lists targets as `kind = "native"` or `kind = "openai"`.
`logit-diff` compares our prompt logits with a reference written by
`crates/specrt/scripts/reference.py`.

Results are saved as JSON in the data directory (`INFERENCE_BENCH_DIR` to move it).

## Window

`inference-bench-ui` follows the LM Studio flow: pick a model, load it with per-load options, then
chat with it or serve it. A rail of five pages; every slow call (disk scan, Hugging Face, model load,
generation, GPU poll) runs off the UI thread. The design is in
`docs/design/app.md`; every doc is listed in `docs/README.md`.

- Models: everything found in the Hugging Face cache, GGUF folders and the spec files, with size,
  architecture, quant, context length and whether the engine runs it. A search field filters the list
  by name, architecture, quant or format as you type, and "discover" searches Hugging Face and
  downloads with resume. Each spec says where it came from (your folder, updated from GitHub, or
  built in). Details show what the model is and what loading it costs: layers, parameters, memory
  against context, every spec field.
- Load dialog: opened from a model card, the details page or the model bar. A context length slider
  runs from 512 to the model's own maximum, with weights, kv cache and state against the GPU's free
  memory, red when it does not fit. The choice is remembered per model.
- Chat: a model bar with the loaded model, its context, a searchable picker, unload and VRAM. Streaming
  markdown replies, system prompt, temperature, top-p, seed and max tokens, a context bar, saved
  conversations, regenerate, stop and copy, image and video attachments for vision models. TTFT,
  prefill and decode tok/s sit under each reply and in the status bar.
- Server: the same model bar, an OpenAI-compatible server (`/v1/models`, `/v1/chat/completions`,
  `/v1/completions`) for the loaded model with port, API key and LAN toggle, a request table and the
  app logs. Multi-host placement from `server.toml` in the data folder is shown read only.
- Settings: model folders, Hugging Face token and spec updates (`settings.json`, mode 0600).

## Logs

The app and `serve --log-file` write JSON lines to `~/.local/state/inference-bench/logs/inference-bench_rCURRENT.log`
(`INFERENCE_BENCH_LOG_DIR` moves it) and plain text to stderr. Each start writes one `started` line with the version,
git revision, GPUs, driver, host RAM, paths and the environment that changes behaviour. A model load is one
`load` span with a `load_id`: a line per step (planning, kernels, weights with bytes, KV cache) with its seconds,
then `load ready`, or one `load failed` ERROR with the step and the full cause. The failure the app shows ends with
that load id and the log path. Prompts, completions and API keys never appear above DEBUG.

```bash
inference-bench log path              # the log directory and files
inference-bench log tail -n 100 --level warn
inference-bench log export logs.txt   # every file, oldest first
inference-bench log level debug       # saved in level.toml; a running app or server picks it up
```

`--log-level`, then `INFERENCE_BENCH_LOG`, then `RUST_LOG`, then the saved level set the filter (default `info`).
The saved level is `level.toml` in the log directory, flexi_logger's own spec file format: `log level` writes it and a
running app or server picks it up through flexi_logger's file watcher (an inotify watch, no polling). A file and
not a command to the running process because the app and `serve` have no control channel of their own, and one
file also covers the next start. When `--log-level` or either variable is set, the file is not watched.
The file part is `flexi_logger` under `tracing` (MIT or Apache 2.0, Linux, macOS and Windows), chosen over the
`tracing-appender` it replaces because it rotates by size and keeps a set number of files, buffers writes off the
caller, and watches a level file for run time changes. Sizes come from the measured log of the app serving all
day (30 Nov to 16 Dec 2026, recorded in `crates/core/log-volume.toml`): the peak day was 16.1 MB and the worst
minute 150 KB, so a file holds 16 MiB (a peak day) and the write buffer 4 KiB (a second of the worst minute).
`log_keep_days` in `settings.json` sets how many rotated files are kept; its default, 16, is the history that log
covered.

## Spec updates

Model specs (`crates/specrt/specs/*.toml`) update themselves from this repository on GitHub, so a
model added here after you installed shows up and runs without reinstalling. Every build carries a
snapshot of the specs, so a first run offline works too. `inference-bench specs status`, `specs
update` and `specs rollback` manage them from the command line. How it works, the settings and what
goes over the network: `docs/guides/specs-update.md`.

![models](docs/img/app/models.png)
![load dialog](docs/img/app/load-dialog.png)
![chat](docs/img/app/chat.png)
![server](docs/img/app/server.png)

## Layout

- `crates/core`: the in-process native engine thread, the `Target` trait and the OpenAI-compatible target used by the dev bench commands, `RunResult`, matrix runner, logit diff, settings, library, result store.
- `crates/cli`: the `inference-bench` command.
- `crates/ui`: the `inference-bench-ui` window.
- `crates/server`: the OpenAI-compatible server for the native engine. See `docs/guides/server.md`.
- `crates/specrt`: the native CUDA runtime and its `specrt::Engine` API. See `docs/design/engine.md`.

Speed against llama.cpp and vLLM per architecture is in `docs/generated/perf/scoreboard.md`.
