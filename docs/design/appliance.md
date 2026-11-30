# Appliance image

The appliance is option A of [bare-metal.md](bare-metal.md): a Linux kernel and an initramfs that runs `inference-bench-server` with nothing else. Built: the image builder, the PID 1 init and QEMU checks with no GPU (slice 1, #1526), the data partition and A/B image slots with a health good-mark (slice 2, #1527). The GPU payload and a trimmed kernel are later slices.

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
- The UKI is the stub with `.osrel`, `.cmdline`, `.initrd` and `.linux` appended as PE sections after its last one (`pe.rs`), the same layout `ukify` writes. `[output] os_release` should carry `IMAGE_ID` and `IMAGE_VERSION`: they name the boot slot.

## Boot disk and slots

```bash
appliance boot-disk boot.img --size-mb 256 --label ib-boot
appliance install boot.img v1/inference-bench.efi --loader /usr/lib/systemd/boot/efi/systemd-bootx64.efi
appliance install boot.img v2/inference-bench.efi --tries 1
appliance slots boot.img
```

`boot-disk` writes a GPT disk (`gpt.rs` in the init crate, CRC checked both ways) with one FAT32 EFI system partition (`esp.rs`, through `fatfs`). `install` reads `IMAGE_ID` and `IMAGE_VERSION` (or `ID` and `VERSION_ID`) from the UKI's `.osrel` and writes `EFI/Linux/<id>-<version>.efi`, or `<id>-<version>+<tries>.efi` with `--tries`. It keeps the newest good slot (a file with no counter) and removes every other slot, so the disk holds at most the good slot and the new one. A trial must be newer than the good slot, or the loader would not pick it, and `install` refuses it. `--loader` also writes `EFI/BOOT/BOOTX64.EFI` and a `loader/loader.conf` with `timeout 0`.

systemd-boot does the counting ([Automatic Boot Assessment](https://systemd.io/AUTOMATIC_BOOT_ASSESSMENT/)): it sorts entries with tries left before ones at `+0`, then by version, newest first, and before it starts a counted entry it renames it (`+1` to `+0-1`) and sets `LoaderBootCountPath`. A trial at `+0-1` that is never marked good sorts after the good slot, so the next boot falls back. FAT timestamps must be valid (`esp.rs` sets them from the clock): OVMF's FAT driver refuses the rename on an entry dated 0.

## Data partition

`[data]` in the init settings finds the data disk by filesystem `label` (default `ib-data`; ext4, xfs and FAT superblocks are read in `disks.rs`), or by `device`. `fstype = "auto"` takes the probed type. ext4 is checked with `e2fsck -p` first (the binary is in the image); exit codes above 2 leave the disk unmounted. Once mounted, the init creates `models`, `sessions`, `duplex` and `.cache/specrt` and puts a first config layer under the image's:

| Server key | Path on the data disk |
|---|---|
| `models_dir` | `models` (every `*.toml` spec there is a model) |
| `[specs] data_dir` | the mount itself, so spec updates land in `specs/` |
| `[sessions] dir` | `sessions` |
| `[duplex] snapshot_dir` | `duplex` |
| `[runtime] cache_dir` | `.cache/specrt`, added only when the merged config has a `[runtime]` table, since that table replaces the model spec's own |

The JIT cache also lands there without a `[runtime]` table: the server's `HOME` is `/var/lib/inference-bench`, so the default `~/.cache/specrt` is on the data disk. Without a data disk `/var/lib/inference-bench` is a tmpfs. The root is remounted read only once the config is written.

## Health good-mark

With `[slots]` in the init settings the init mounts `efivarfs` and reads `LoaderBootCountPath`. A good slot is logged and nothing else happens. On a trial it polls `health_path` (`/health`) until `status` is `ok` and every model with `preload = true` is in `loaded_models` (none when `lazy_load`), then mounts the ESP (the partition named by `LoaderDevicePartUUID`, else `esp_label`) and renames the entry to its name without the counter. If that does not happen within `trial_secs` and `reboot_on_failure` is on, it stops the server and reboots, and the loader falls back.

## Init

`crates/appliance-init` (binary `appliance-init`) is PID 1. It logs every step to the console with the time since kernel start.

1. Mounts `/proc`, `/sys`, `/dev` (devtmpfs), `/dev/pts`, `/dev/shm`, `/run`, `/tmp`.
2. Reads `/etc/inference-bench/appliance.toml` (`settings.rs`) and `/proc/cmdline`.
3. Loads the modules with `finit_module` (compressed ones through the kernel's decompressor).
4. Network: `ip=off`, a static `ip=<addr>::<gw>:<mask>:<host>:<dev>:off:<dns>`, or DHCP (the default) with its own DHCP client (`dhcp.rs`); writes `/etc/resolv.conf` from the lease.
5. Mounts the data disk from `[data]` if it shows up within `wait_secs` (see Data partition).
6. Builds the server config from, in order: the data disk paths, `server_config` in the image, `<data mount>/<config>` on the data disk, the file named by `ib.config=`, then every other `ib.<key>=<value>` on the command line (dotted keys reach tables, `ib.specs.auto_update=false`; values parse as TOML or stay strings). Tables merge, other values replace. The result is written to `run_config` and passed as `--config`.
7. Starts the server with an empty environment except `HOME` and `PATH`, all signals unblocked, and restarts it on exit with a doubling backoff from `restart_min_secs` to `restart_max_secs`, reset after a run of `healthy_after_secs`. It logs `serving on port <p> at <t> s after kernel start` when `/v1/models` first answers.
8. SIGTERM, SIGINT, the ACPI power button (SIGPWR from an evdev watcher) stop the server with SIGTERM, wait `stop_grace_secs`, then power off. SIGUSR1 restarts the server.

## QEMU checks

`crates/appliance/scripts/qemu-tiny-whisper.sh` builds the server, init and builder, packs the tiny Whisper fixture with `qemu/server.toml`, boots the UKI under OVMF with KVM, a data disk labelled `ib-data` holding `qemu/data-server.toml` (an API key) and user networking with the port forwarded, then checks `/v1/models` needs the key, transcribes `reference/audio.full.bin` with `response_format=verbose_json`, compares the tokens with the fixture's `greedy`, powers off through ACPI and checks the console log. It is the `appliance` job in `.github/workflows/ci.yml`. `qemu-xfs.sh` does the same on an xfs data disk.

`qemu-slots.sh` builds images 1, 2 and 3 (image 2 starts the server with an argument it refuses, so it exits at start), writes a boot disk with systemd-boot and image 1, and a data disk with `qemu/data-slots.toml`, a model under `models/` and specs pointed at a `busybox httpd` serving the GitHub API paths for one spec. It boots six times: image 1 fetches the spec update and transcribes; image 1 again with the spec server gone still lists the spec from the update and serves the model; image 2 on trial reboots after its 15 s trial; the next boot is image 1 again; image 3 on trial is marked good; image 3 boots as the good slot.

Measured on the desktop (Debian 6.12.115 stock kernel, 2 vCPUs, 30 Nov 2026): initramfs 18.5 MB (62 MB unpacked), UKI 30.8 MB, `/v1/models` answers 0.29 to 0.48 s after kernel start.
