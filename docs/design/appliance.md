# Appliance image

The appliance is option A of [bare-metal.md](bare-metal.md): a Linux kernel and an initramfs that runs `inference-bench-server` with nothing else. Slice 1 (#1526) is built: the image builder, the PID 1 init and a QEMU check with no GPU. The GPU payload, a trimmed kernel and A/B slots are later slices.

## Image builder

`crates/appliance` (binary `appliance`) reads a manifest TOML and writes a zstd compressed newc cpio and a Unified Kernel Image.

```bash
appliance build crates/appliance/qemu/tiny-whisper.toml --var kernel=/boot/vmlinuz-$(uname -r) --var release=$(uname -r) ...
```

| Manifest table | What it does |
|---|---|
| `[kernel]` | `image` (`host` is `/boot/vmlinuz-<release>`), `release` (`host` is the running kernel), `modules` by name, `modules_dir` (default `/lib/modules/<release>`), `cmdline` baked into the UKI |
| `[init]` | `path` of the `appliance-init` binary, copied to `/init`; `[init.settings]` is written to `/etc/inference-bench/appliance.toml` with the module list added |
| `[[files]]` | `src` (file or folder), `dest` in the image, `mode`, `libs` (default true) |
| `[output]` | `initramfs`, `uki`, `stub` (the systemd-boot `linuxx64.efi.stub`), `zstd_level`, `os_release` |

`{{name}}` in the manifest is filled from `--var name=value`; a missing one is an error.

- Shared libraries: every ELF in `[[files]]` and the init has its `DT_NEEDED` list resolved with the loader's order: `DT_RPATH` (when there is no `DT_RUNPATH`), `DT_RUNPATH`, the `/etc/ld.so.conf` directories, then the multiarch and default directories, skipping files for another machine. Libraries land in `/usr/lib/<multiarch>` and the interpreter at its own path (`resolve.rs`).
- Modules: the named modules plus their `modules.dep` closure, dependencies first; a softdep (`softdep ext4 pre: crypto-crc32c`) pulls in every module behind that alias in `modules.alias`; built-in modules are skipped (`modules.rs`). The list goes into the init settings in load order.
- The UKI is the stub with `.osrel`, `.cmdline`, `.initrd` and `.linux` appended as PE sections after its last one (`pe.rs`), the same layout `ukify` writes.

## Init

`crates/appliance-init` (binary `appliance-init`) is PID 1. It logs every step to the console with the time since kernel start.

1. Mounts `/proc`, `/sys`, `/dev` (devtmpfs), `/dev/pts`, `/dev/shm`, `/run`, `/tmp`.
2. Reads `/etc/inference-bench/appliance.toml` (`settings.rs`) and `/proc/cmdline`.
3. Loads the modules with `finit_module` (compressed ones through the kernel's decompressor).
4. Network: `ip=off`, a static `ip=<addr>::<gw>:<mask>:<host>:<dev>:off:<dns>`, or DHCP (the default) with its own DHCP client (`dhcp.rs`); writes `/etc/resolv.conf` from the lease.
5. Mounts the data disk from `[data]` if it shows up within `wait_secs`.
6. Builds the server config from, in order: `server_config` in the image, `<data mount>/<config>` on the data disk, the file named by `ib.config=`, then every other `ib.<key>=<value>` on the command line (dotted keys reach tables, `ib.specs.auto_update=false`; values parse as TOML or stay strings). Tables merge, other values replace. The result is written to `run_config` and passed as `--config`.
7. Starts the server with an empty environment except `HOME` and `PATH`, all signals unblocked, and restarts it on exit with a doubling backoff from `restart_min_secs` to `restart_max_secs`, reset after a run of `healthy_after_secs`. It logs `serving on port <p> at <t> s after kernel start` when `/v1/models` first answers.
8. SIGTERM, SIGINT, the ACPI power button (SIGPWR from an evdev watcher) stop the server with SIGTERM, wait `stop_grace_secs`, then power off. SIGUSR1 restarts the server.

## QEMU check

`crates/appliance/scripts/qemu-tiny-whisper.sh` builds the server, init and builder, packs the tiny Whisper fixture with `qemu/server.toml`, boots the UKI under OVMF with KVM, a data disk holding `qemu/data-server.toml` (an API key) and user networking with the port forwarded, then checks `/v1/models` needs the key, transcribes `reference/audio.full.bin` with `response_format=verbose_json`, compares the tokens with the fixture's `greedy`, powers off through ACPI and checks the console log. It is the `appliance` job in `.github/workflows/ci.yml`.

Measured on the desktop (Debian 6.12.115 stock kernel, 2 vCPUs, 30 Nov 2026): initramfs 18.5 MB (62 MB unpacked), UKI 30.8 MB, `/v1/models` answers 0.29 to 0.48 s after kernel start.
