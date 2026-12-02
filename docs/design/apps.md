# Speech for the bench suite apps

Apps that need transcription or speech talk to a local `inference-bench serve` through `crates/client` (`inference-bench-client`). They do not link specrt and they do not use candle.

## Decision

The client plus a managed server, not a speech only specrt link.

| | Client plus server | Link specrt with speech families |
|---|---|---|
| App binary | the client is a blocking HTTP crate with no engine | carries the whole engine (the `inference-bench` CLI is 59.6 MB on Linux and 58.0 MB on Windows, a speech only build was not made) |
| GPU libraries | in the tool, one copy for every app | in every app |
| Updates | the launcher updates the tool once | every app rebuilds |
| Cost | one process, 30.1 MB resident before a model loads, 230 MB resident with one speech model running (whisper base on the desktop host CPU), 417 MB resident with Whisper base, turbo and Phonon loaded | in process |
| Start | the managed server answers /health 0.27 s after spawn on the desktop, before any model is loaded; the first speech request loads its model (29 s for a 2.2 s Phonon sentence, 42 s for 4 s of whisper base on the desktop host CPU, warm requests after that 47 s and 41 s) | in process, model load at first use too |
| Idle CPU path | without a GPU the engine runs every speech plan on the host CPU (speech.md), 12 to 20 times real time | in process, same |

The bench suite launcher already installs `inference-bench` as a tool, so every app shares one engine and one model cache.

## Client API

`Client::new(base)`, `with_key`, `health`, `wait_ready(timeout)`, `models`, `voices`, `status` (the device: `GPU` or `CPU`, and where reading and speaking run), `transcribe(wav, &TranscribeOptions)`, `transcribe_file`, `speak(text, &SpeakOptions)` (WAV bytes), `speak_to_file`, `speak_stream` (`PcmStream`, PCM16 with `sample_rate`, `next_frame`). `Managed::start(&ManagedOptions)` finds the tool (`INFERENCE_BENCH_BIN`, then PATH, `~/.local/bin`, `~/.cargo/bin`, `%LOCALAPPDATA%\Programs\inference-bench`), spawns `inference-bench serve` on a free port, waits on `/health`, and stops it on drop. A missing tool gives an install message, a tool that dies reports its log. Tests: `crates/client/tests/fake.rs` (fake server) and `tests/real.rs` (the real server on the host engine).

## Packaging

| Platform | Build the launcher fetches | Notes |
|---|---|---|
| Windows with NVIDIA | the CUDA build | libcuda comes from the driver, nvrtc is needed for the JIT kernels |
| Windows without NVIDIA | the wgpu build (`cargo xwin build`, 58.0 MB, runs on the Radeon laptop) | Speech runs on the host CPU today (see speech.md): working but not real time |
| macOS | the wgpu build now, Metal later | same CPU speech path |
| Linux | the CUDA build, or wgpu on AMD and Intel | same |

An app MSI carries only the app and the client. It does not bundle the tool or GPU libraries: the launcher installs `inference-bench`, and the app shows the client's install message when the tool is missing.

## Use case fit

Decided: client plus managed server. The capture set, the model choice and the Phonon against Kokoro comparison are in speech.md (Radio captures): large-v3-turbo by default when a GPU is present, base.en for CPU only machines that must stay near real time, Phonon in place of Kokoro. On the laptop host CPU even whisper-small takes 235 s for a 3.4 s clip, so a machine with no GPU is not served until #1743, #1744 or the CPU decision #1746 land.
