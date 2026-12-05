# Appliance image

The appliance is option A of [bare-metal.md](bare-metal.md): a Linux kernel and an initramfs that runs `inference-bench-server` with nothing else. Slice 1 (#1526) built the image builder, the PID 1 init and a QEMU check with no GPU. Slice 2 (#1527) added the data partition, a read-only root and A/B image slots with a health good-mark. Slice 4 (#1529) boots the same UKI four ways: iPXE chainload, UEFI HTTP boot, a qcow2 or raw disk for libvirt hosts, and a USB stick, with the host config fetched from the boot server over TLS with a pinned key. Slice 3 (#1528) added the GPU payload: open kernel modules built for the image's kernel, GSP firmware, driver user space and NVRTC, with their licences. Slice 6 (#1532) added the driver host profile, where the server itself is PID 1. Slice 5 (#1531) added RDMA cluster mode: the verbs stack and soft RoCE, checked between two QEMU guests. A trimmed kernel is a later slice.

## Image builder

`crates/appliance` (binary `appliance`) reads a manifest TOML and writes a zstd compressed newc cpio and a Unified Kernel Image.

```bash
appliance build crates/appliance/qemu/tiny-whisper.toml --var kernel=/boot/vmlinuz-$(uname -r) --var release=$(uname -r) ...
```

| Manifest table | What it does |
|---|---|
| `[kernel]` | `image` (`host` is `/boot/vmlinuz-<release>`), `release` (`host` is the running kernel), `modules` by name, `extra_modules` (paths to out-of-tree `.ko` files), `modules_dir` (default `/lib/modules/<release>`), `cmdline` baked into the UKI |
| `[init]` | `path` of the `appliance-init` binary, copied to `/init`; `[init.settings]` is written to `/etc/inference-bench/appliance.toml` with the module list added |
| `[[files]]` | `src` (file or folder), `dest` in the image, `mode`, `libs` (default true) |
| `[output]` | `initramfs`, `uki`, `stub` (the systemd-boot `linuxx64.efi.stub`), `zstd_level`, `os_release` |

`{{name}}` in the manifest is filled from `--var name=value`; a missing one is an error.

- Shared libraries: every ELF in `[[files]]` and the init has its `DT_NEEDED` list resolved with the loader's order: `DT_RPATH` (when there is no `DT_RUNPATH`), `DT_RUNPATH`, the `/etc/ld.so.conf` directories, then the multiarch and default directories, skipping files for another machine. Libraries land in `/usr/lib/<multiarch>` and the interpreter at its own path (`resolve.rs`).
- Modules: the named modules plus their `modules.dep` closure, dependencies first; a softdep (`softdep ext4 pre: crypto-crc32c`) pulls in every module behind that alias in `modules.alias`; built-in modules are skipped (`modules.rs`). An `extra_modules` file is read from its own `.modinfo` section: its `vermagic` must name the image's kernel release or the build stops, its `depends` and `softdep pre:` modules come from the kernel's tree (or an earlier extra module) and load first, and it lands at `/lib/modules/<release>/extra/<name>.ko`. The list goes into the init settings in load order.
- Folders: a symlink inside a `[[files]]` folder that names a file beside it (`libcuda.so.1 -> libcuda.so.595.112.07`) stays a symlink in the image; any other symlink is copied as the file it points at.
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
| `models_dir` | `models` (every `*.kir` or `*.toml` spec there is a model) |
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
4. When `nvidia` is among them: reads each GPU's minor from `/proc/driver/nvidia/gpus/<bus>/information`, makes `/dev/nvidiactl`, `/dev/nvidia<minor>`, `/dev/nvidia-uvm` and `/dev/nvidia-uvm-tools` from the majors in `/proc/devices` (no udev and no `nvidia-modprobe` in the image), then opens every GPU at once and holds it open for the life of init (`nvidia.rs`). The first open runs the driver's adapter init, which boots the GSP; it is logged per card as `gpu <bus> <model> (minor N) up in <ms> ms (GSP boot)`, then `<n> of <m> GPUs up`. Holding it keeps the GSP up between server restarts, as `nvidia-persistenced` would.
5. Network: `ip=off`, a static `ip=<addr>::<gw>:<mask>:<host>:<dev>:off:<dns>`, or DHCP (the default) with its own DHCP client (`dhcp.rs`); writes `/etc/resolv.conf` from the lease. With `[rdma]` in the settings it then brings up cluster mode (see RDMA cluster mode).
6. Mounts the data disk from `[data]` if it shows up within `wait_secs` (see Data partition).
7. Builds the server config from, in order: the data disk paths, `server_config` in the image, `<data mount>/<config>` on the data disk, the file named by `ib.config=`, then every other `ib.<key>=<value>` on the command line (dotted keys reach tables, `ib.specs.auto_update=false`; values parse as TOML or stay strings). Tables merge, other values replace. The result is written to `run_config` and passed as `--config`. When `ib.config=` is an `http://` or `https://` URL, `{mac}` in it becomes the boot NIC's address (`52-54-00-12-34-56`), the file is fetched after the network is up (`fetch.rs`), retried for `config_fetch_secs`, and saved to `fetched_config`. HTTPS is accepted only when the server's public key matches a pin from `ib.config_pin=` or `config_pins` in the settings, in curl's `sha256//<base64 of the SPKI sha256>` form, several separated by `;`; no CA store is used and an `https` URL with no pin is refused. If the fetch fails the server is not started. With `kernels` in the settings it then seeds the prebuilt kernel set into the JIT cache (see GPU payload).
8. Starts the server with an empty environment except `HOME` and `PATH`, all signals unblocked, and restarts it on exit with a doubling backoff from `restart_min_secs` to `restart_max_secs`, reset after a run of `healthy_after_secs`. It logs `serving on port <p> at <t> s after kernel start` when `/v1/models` first answers.
9. SIGTERM, SIGINT, the ACPI power button (SIGPWR from an evdev watcher) stop the server with SIGTERM, wait `stop_grace_secs`, then power off. SIGUSR1 restarts the server.

## GPU payload

`crates/appliance/gpu/pins.sh` pins the driver, the module source and NVRTC: driver 595.112.07 (`.run` sha256), `open-gpu-kernel-modules` tag 595.112.07 (commit `2e8dd6c0`, tarball sha256) and NVRTC 13.2.86 from the CUDA redistributable archive (sha256). `crates/appliance/scripts/gpu-payload.sh <out>` makes the payload for the kernel in `IB_KERNEL_RELEASE` (default the running one), downloading into `IB_GPU_CACHE` (default `~/.cache/inference-bench/appliance-gpu`) and checking each sha256:

| Payload path | From | How |
|---|---|---|
| `modules/nvidia.ko`, `modules/nvidia-uvm.ko` | the module tarball | `make modules KERNEL_UNAME=<release>` with drm, modeset and peermem left out, debug info stripped, `vermagic` checked against the release |
| `firmware/nvidia/<driver>/gsp_ga10x.bin`, `gsp_tu10x.bin` | the `.run` | `--extract-only`, nothing installed, copied unmodified |
| `lib/libcuda`, `libnvidia-ptxjitcompiler`, `libnvidia-gpucomp`, `libnvidia-nvvm`, `libnvidia-tileiras`, `libnvidia-ml` | the `.run` | copied unmodified, checked byte for byte, with their soname links |
| `lib/libnvrtc`, `libnvrtc-builtins` | the NVRTC archive | copied unmodified, with their soname links |
| `licenses/NVIDIA-DRIVER-LICENSE`, `CUDA-EULA`, `open-gpu-kernel-modules-COPYING`, `SOURCE` | the `.run`, the NVRTC archive, the tarball | `SOURCE` names the module tag, commit and URL and each download with its sha256 |
| `SHA256SUMS`, `payload.env` | | every payload file's sha256; the driver, NVRTC and kernel release |

Passing `SYSSRC` to the module build breaks its header checks on Debian's split header packages (`stdarg.h` not found), so the script names the kernel by `KERNEL_UNAME` and lets the module Makefile find `/lib/modules/<release>/build` and `source`.

`crates/appliance/gpu/appliance.toml` is the GPU image: the slice 1 image plus the two modules as `extra_modules` (which pull in `drm` and `ecdh_generic` from the kernel), the libraries under `/usr/lib/x86_64-linux-gnu`, the firmware under `/lib/firmware/nvidia`, the licence texts and `SHA256SUMS` under `/usr/share/licenses/nvidia`, and the tiny Whisper and tiny Qwen3.5 fixtures. The kernel loads the GSP firmware itself from `/lib/firmware` (`CONFIG_FW_LOADER`, no helper). The NVIDIA files reach the image unmodified; only the initramfs as a whole is compressed, which section 2.4 of [bare-metal.md](bare-metal.md) allows.

Measured on the desktop (Debian 6.12.115 stock kernel, 1 Dec 2026, with the RDMA stack):

| | Bytes |
|---|---|
| payload unpacked | 649 MB |
| GPU image unpacked | 728 MB |
| initramfs, zstd 12 | 260.1 MB |
| UKI | 272.3 MB |

The module build takes 23 to 29 s on 24 cores. In QEMU with no GPU the GPU image answers `/v1/models` 2.0 to 2.7 s after kernel start, against 0.5 to 1.2 s for the slice 1 image: the kernel unpacks the bigger initramfs before init starts.

The GPU image also carries the prebuilt kernel set of slice 7 (see Prebuilt kernels). The scripts build it with `inference-bench prebuild --config crates/appliance/gpu/server.toml` against the payload's own NVRTC, for the GPUs in `IB_PREBUILD_GPUS` (default `rtx-pro-6000`), and the manifest puts it at `/usr/share/inference-bench/kernels`. The init setting `kernels` names that folder: after the config is built the init copies every `*.cubin` in it that is missing into the server's JIT cache (`[runtime] cache_dir`, else `~/.cache/specrt` under the server's home, so the data disk), logs `prebuilt kernels: N copied (B bytes), M already in <dir>` and leaves cubins already there alone (`kernels.rs`). Copying keeps the cache on the data disk, where NVRTC writes on a miss, instead of pointing `cache_dir` at the read-only image. `tiny-whisper` is skipped by `prebuild` (speech models are not in its module list), so only the tiny Qwen3.5 decoder is covered: one cubin, the image grows by 169 KB.

`crates/appliance/scripts/qemu-gpu-payload.sh` checks it with no GPU: the image's NVIDIA files match the payload, every payload library resolves inside the unpacked image alone, the image's kernel set equals the prebuild output, `nvidia.ko` loads as far as `No NVIDIA GPU found` after `drm`, init reports no GPU and seeds the kernel set into the JIT cache on the data disk, and the server dlopens the image's `libcuda`, gets `CUDA_ERROR_NO_DEVICE` and transcribes the fixture on the CPU. It also checks the RDMA modules load and that `libibverbs` and both providers resolve inside the image. It is the `appliance-gpu` CI job, which also builds the payload against the runner's `-generic` kernel.

`crates/appliance/scripts/vfio-gpu-boot.sh --window-granted <pci address>` is the real GPU check, run under `~/.agents/bin/gpu-run 1 --` in a window the owner grants. `--dry-run <pci address>` needs no lock, changes nothing and exits 0: it prints the card, its IOMMU group and current drivers, then every `sudo` command the bind and the give back would run. Both modes refuse GPU0; the real run also refuses a card other than the locked one, a card with compute processes and an IOMMU group with other devices. It first serves the 27B NVFP4 spec (`qwen3.8-27b-nvfp4.toml`) on the host from the Hugging Face cache and records load time, prefill (three distinct 4000 word prompts, prompt tokens over TTFT) and decode (`/v1/bench`, 256 tokens, p50). It then copies the weights to an ext4 data disk image once, hands the card and its audio function to `vfio-pci`, boots the GPU image in QEMU with the card passed through, and records the GSP boot line from the console, the tiny Whisper transcription on the GPU (`/v1/audio/status` `reading_on` is `GPU`), a tiny Qwen3.5 completion, `/metrics` GPU memory, the 27B load (cold and with a warm JIT cache) and the same prefill and decode numbers. On exit it gives the card back to `nvidia` and turns persistence mode on again.

## RDMA cluster mode

Pipeline stages on separate boxes talk over `[placement.remote] transport = "rdma"` or `"auto"` ([distributed.md](distributed.md)): specrt dlopens `libibverbs.so.1` (`crates/specrt/src/rdma.rs`), keeps the authenticated TCP connection for control and sends frames as RDMA writes. With `gpu_direct` it registers device memory as dma-buf with `ibv_reg_dmabuf_mr`.

`crates/appliance/kernel/rdma.config` is the kernel config the image needs: dma-buf built in, `ib_core`, `ib_uverbs` (user verbs), `rdma_rxe` (soft RoCE over any NIC) and `mlx5_core` with `mlx5_ib` (ConnectX). Debian's stock kernel has all of them as modules; `qemu-rdma.sh` refuses a kernel whose config disagrees. The GPU image (`gpu/appliance.toml`) loads them after the disk and NIC modules, together with `crc32_generic`: `rdma_rxe` allocates the `crc32` hash when a link is added, and with no `modprobe` in the image the kernel cannot load it on demand (the add fails with `ENOENT`). It carries `libibverbs.so.1`, the `librxe` and `libmlx5` providers under `/usr/lib/x86_64-linux-gnu/libibverbs` and their `/etc/libibverbs.d/*.driver` entries, taken from the build host's `libibverbs1` and `ibverbs-providers` (`--var libdir`, `--var driver_dir`); `libnl-3` and `libnl-route-3` come in as their dependencies.

`nvidia-peermem` is not in the image. It registers with `ib_register_peer_memory_client`, a symbol only MLNX_OFED's `ib_core` exports; against a stock kernel the module builds but `init` returns `EINVAL`. specrt's GPU direct path uses dma-buf instead, which needs only `CONFIG_DMA_SHARED_BUFFER` and the open `nvidia.ko`.

`[rdma]` in the init settings:

| Key | Default | What it does |
|---|---|---|
| `soft_roce` | `[]` | netdevs to put soft RoCE on, named `rxe0`, `rxe1`, ... in order, through the RDMA netlink `NEWLINK` request that `rdma link add` sends (`rdma.rs`) |
| `addresses` | `[]` | `<netdev>=<ipv4>/<prefix>` static addresses for RoCE NICs that are not the boot NIC; `rdma.addr=<netdev>=<ipv4>/<prefix>` on the command line adds more |
| `wait_secs` | 5 | how long to wait for each netdev and for the named soft RoCE ports to turn `ACTIVE` with an IPv4 GID |
| `memlock_bytes` | unlimited | `RLIMIT_MEMLOCK` set on init and inherited by the server; each rdma stage connection pins 2 MiB |

Init then logs every RDMA port from `/sys/class/infiniband` (`rdma: rxe0/1 ACTIVE Ethernet on eth0 gids [10.100.60.1]`) and `rdma: <n> of <m> ports active with an IPv4 GID`. A ConnectX port shows up from `mlx5_ib` alone; it needs only its address. The step runs in `boot::prepare`, so the driver host profile brings RDMA up the same way: `qemu/driver-host.toml` puts soft RoCE on its NIC and `qemu-driver-host.sh` checks the port comes up `ACTIVE` with the guest's IPv4 GID.

`crates/appliance/scripts/qemu-rdma.sh` checks it with no RDMA hardware. `qemu/rdma.toml` is a small image: the RDMA modules, the verbs libraries, the tiny Qwen3.5 fixture and `rdmacheck` (`crates/specrt/src/bin/rdmacheck.rs`) as the supervised program in place of the server, configured by `qemu/rdmacheck.toml` and `ib.linkcheck.*` command line keys. Two guests boot from it on one ethernet segment (a QEMU socket netdev, so no host bridge, tap or root), each with `rdma.addr=eth0=10.100.60.<n>/24` and soft RoCE on `eth0`. One serves the fixture's embed stage (layers 0..1, the embedding rows) and head stage (layers 1..3, final norm and greedy argmax over `lm_head`) as `wire.rs` stages with `transport = "rdma"` (`specrt::linkcheck`). The other connects a `Chain` over rdma and checks: 16 greedy tokens from a 12 token prompt equal the fixture reference and the same chain over TCP, every `tests/rdma.rs` frame size (0 B to 5 MiB) round trips equal over rdma and TCP, `auto` picks rdma, and a wrong key is refused before the queue pair is set up. The script also checks that `libibverbs` and both providers resolve inside the image alone.

Measured on the desktop (Debian 6.12.115 stock kernel, 2 vCPUs per guest, 1 Dec 2026): initramfs 14.1 MB (29.8 MB unpacked), soft RoCE active 0.47 to 0.9 s after kernel start, 28 to 31 s from QEMU start to the result, most of it the 10 s connect wait and the latency loop. Soft RoCE between two guests is a correctness check, not a speed path: a ping round trip took 44 ms over rdma against 37 us over TCP on the same link. Speed numbers come from RoCE hardware.

The real check is in a window the owner grants: two boxes with ConnectX NICs on a lossless (PFC) link, both booting the GPU image with `rdma.addr=<netdev>=<ip>/<prefix>`, one stage per box with `[placement.remote] transport = "rdma"` and `gpu_direct = true`, then `tests/rdma.rs` and `rdma_dmabuf.rs` (`SPECRT_RDMA_TEST_IP`) and a 27B pipeline split across the two.

## Driver host profile

Option C of [bare-metal.md](bare-metal.md): the server is PID 1. `inference-bench-server` built with `--features driver-host` links `inference_bench_appliance_init::boot` and, when it starts as pid 1, runs the same boot steps as the init (`boot::prepare`: mounts, modules, GPU nodes and the held GPU open, network, data disk, layered config, prebuilt kernels, read-only root, slot trial), then serves in the same process (`crates/server/src/driver_host.rs`). There is no other process: no supervisor, no engine child (`engine_process = true` is turned off and logged), no shell. A manifest makes it by naming the server binary as `[init] path` and `server = "/init"` in `[init.settings]`.

- **Isolated decode CPU.** The init reads `/sys/devices/system/cpu/isolated` and, when the kernel isolated any CPU (`isolcpus=nohz,domain,managed_irq,<cpus> nohz_full=<cpus> rcu_nocbs=<cpus> irqaffinity=0` on the command line), writes the first one as `decode_cpu` into the run config unless the config already names one (`isolate.rs`), and logs `decode thread on cpu N (isolated [..], nohz_full [..])`. The serving thread pins itself there (see [scheduler.md](scheduler.md)). The plain appliance and a Debian host take `decode_cpu` from the config the same way.
- **Crash policy.** A server that returns an error or panics logs `driver host crashed: <why>; rebooting in 3 s` to the console and reboots; the firmware and the A/B slots take over from there. The kernel's `panic=-1` reboots on a kernel panic and on PID 1 exiting. SIGTERM, SIGINT and the power button stop the server and power off as in the init; SIGUSR1 is ignored, there is no child to restart.
- **Proof.** Two seconds after start pid 1 lists the user processes from `/proc` (`user processes: 1 (1 /init)`).

`qemu/driver-host.toml` is the slice 1 image in this shape (`isolcpus=1` on 2 vCPUs) and `gpu/driver-host.toml` the GPU payload image with no fixtures, for the jitter bench. Measured with `qemu-driver-host.sh` on the desktop (1 Dec 2026, Debian 6.12.115 kernel, with soft RoCE): initramfs 20.3 MB, UKI 32.6 MB, `rxe0` active 0.58 s and `/v1/models` answering 0.65 s after kernel start, the crash boot reboots 3.0 s after the error.

### Jitter

`crates/appliance/scripts/jitter.sh` measures what the profile is for: step time and ITL tails of one decoding sequence, the Qwen3.5-4B NVFP4 spec, MTP off, 4 x 512 tokens per arm, 3 alternating rounds with an A/A control, the median over rounds of each arm's p99 over Debian's. The rule (#1532): keep the driver host profile only if step and ITL p99 both improve by 5% or more.

Debian, RTX PRO 6000 Max-Q on GPU1, Threadripper 9960X, driver 595.112.07, the user's desktop session and GPU0 app running, 1 Dec 2026, commit `d1ecc6f2`:

| Arm | step p50 ms | step p99 ms | step p999 ms | ITL p99 ms | p99 ratio step / ITL |
|---|---|---|---|---|---|
| Debian | 4.20 to 4.35 | 4.26 to 4.39 | 6.5 to 6.9 | 4.37 to 4.59 | 1 |
| Debian, A/A | 4.24 to 4.36 | 4.30 to 4.42 | 6.5 to 6.9 | 4.35 to 4.49 | 1.008 / 0.995 |
| Debian, `decode_cpu = 47` | 4.28 to 4.36 | 4.34 to 4.42 | 6.5 to 6.8 | 4.34 to 4.54 | 1.006 / 0.995 |

On Debian the step p99 is 1.5% above the p50 and the ITL p99 3.7% above it, so no host profile can take 5% off p99 without making the median step faster, which is GPU time. Pinning the decode thread on Debian moved nothing past the A/A spread. The tail that is there sits at p999 (6.5 to 6.9 ms, about 2 steps in 2,048), which the 5% rule does not count. The driver host arm (`--window-granted`) needs GPU1 passed through by VFIO in an owner window; until it runs, the plain appliance stays the default and the profile stays a build flag.

## Boot paths

One UKI, four ways in. The `appliance` tool has the commands for each (`cli.rs`):

| Command | What it writes |
|---|---|
| `appliance netboot <uki> --out <dir> --base-url <url> [--arg k=v ...]` | `inference-bench.efi` and `boot.ipxe` in `<dir>`. The script runs `dhcp` if needed and `chain`s the UKI with the UKI's own `.cmdline` plus the `--arg` words, each replacing a baked word with the same key (`netboot.rs`). iPXE passes that line to the stub, which uses it in place of `.cmdline` |
| `appliance serve --root <dir> [--bind a:p] [--tls-cert c --tls-key k]` | a static HTTP or HTTPS server for the boot files and the per host configs; GET and HEAD only, nothing outside the root |
| `appliance cert --name <host or ip> --out <dir>` | a self-signed `cert.pem` and `key.pem` for the boot server, and prints the `sha256//` pin to put in `ib.config_pin=` |
| `appliance pin <cert.pem>` | the pin of an existing certificate, for a boot server with a real certificate |
| `appliance disk <uki> --out <file>.qcow2` or `.raw` | a GPT disk whose only partition is a FAT32 EFI system partition with the UKI at `EFI/BOOT/BOOTX64.EFI` (`BOOTAA64.EFI` for an arm64 UKI), sized to the UKI with at least 64 MiB; qcow2 (version 3, 64 KiB clusters, zero clusters left out) or raw, written natively (`disk.rs`). The raw file is the USB stick image (`dd` it to the stick) |

- **iPXE:** the DHCP server hands out `ipxe.efi` (or `undionly.kpxe` on legacy BIOS) and, once iPXE asks, the `boot.ipxe` URL. Firmware that already runs iPXE can chain `boot.ipxe` directly.
- **UEFI HTTP boot:** the DHCP server answers the `HTTPClient` vendor class with the UKI URL as the boot file; the firmware downloads the UKI and runs it with the baked `.cmdline`, so the per host keys must be in the image or the data disk, or use iPXE.
- **libvirt hosts:** import the qcow2 as the VM's boot disk with UEFI firmware (`<os firmware='efi'>`), a second virtio disk as the data disk, and the GPU by VFIO passthrough. The guest needs the GPU payload of slice 3 for that.
- **Per host config:** one TOML per host on the HTTPS boot server, named after the MAC with `ib.config=https://<server>/hosts/{mac}.toml`. It layers over the image config and the data disk, so it carries keys such as `api_keys`, `models` and `bind`.

## Prebuilt kernels

An image that serves CUDA models carries a kernel set so the box needs no NVRTC for the GPUs it covers ([engine.md](engine.md#prebuilt-cubins)). Build it from the image's server config with the image tree as `--root`, and put the output folder at the config's `[runtime] cache_dir` with a `[[files]]` entry:

```bash
inference-bench prebuild --config server.toml --root <image tree> --gpu all --out <dir>
```

`crates/appliance/scripts/prebuild-kernels.sh` is the CI check (`prebuilt-kernels` job): it fetches the NVRTC 13.0.88 redist archive by pinned sha256 (or uses `IB_NVRTC_LIB`), builds the CLI, prebuilds `qemu/prebuild-server.toml` (the tiny Qwen3.5 fixture, serving with 4 seqs) for every GPU in the table on a runner with no GPU, and checks one ELF cubin per GPU. About 9 MB for the eight GPUs.

## QEMU checks

`crates/appliance/scripts/qemu-tiny-whisper.sh` builds the server, init and builder, packs the tiny Whisper fixture with `qemu/server.toml`, boots the UKI under OVMF with KVM, a data disk labelled `ib-data` holding `qemu/data-server.toml` (an API key) and user networking with the port forwarded, then checks `/v1/models` needs the key, transcribes `reference/audio.full.bin` with `response_format=verbose_json`, compares the tokens with the fixture's `greedy`, powers off through ACPI and checks the console log. It is the `appliance` job in `.github/workflows/ci.yml`. `qemu-xfs.sh` does the same on an xfs data disk.

`qemu-slots.sh` builds images 1, 2 and 3 (image 2 starts the server with an argument it refuses, so it exits at start), writes a boot disk with systemd-boot and image 1, and a data disk with `qemu/data-slots.toml`, a model under `models/` and specs pointed at a `busybox httpd` serving the GitHub API paths for one spec. It boots six times: image 1 fetches the spec update and transcribes; image 1 again with the spec server gone still lists the spec from the update and serves the model; image 2 on trial reboots after its 15 s trial; the next boot is image 1 again; image 3 on trial is marked good; image 3 boots as the good slot.

Measured on the desktop (Debian 6.12.115 stock kernel, 2 vCPUs, 30 Nov 2026): initramfs 19.3 MB (64 MB unpacked), UKI 31.6 MB, `/v1/models` answers 0.8 to 1.2 s after kernel start, of which up to 0.4 s is the e2fsck and xfs module load for the data disk.

`crates/appliance/scripts/qemu-netboot.sh` checks the boot paths with no GPU, KVM and user networking. It builds the same image, makes a boot server certificate, writes `boot.ipxe` with `ib.config=https://10.0.2.2:<port>/hosts/{mac}.toml` and the pin, serves the UKI over HTTP and the host TOML over HTTPS with `appliance serve`, writes the qcow2 and raw disks and checks them with `qemu-img check` and `qemu-img compare`, then boots:

| Check | How | Proves |
|---|---|---|
| `pxe` | QEMU's built in TFTP hands out iPXE, whose `autoexec.ipxe` chains `boot.ipxe` from the HTTP server | iPXE chainload, the command line from the script, the host config fetched over pinned TLS with `{mac}` filled (its API key is required) |
| `http` | OVMF's own HTTP boot from the DHCP boot file URL, PXE turned off through `fw_cfg` | UEFI HTTP boot of the UKI with its baked command line |
| `qcow2` | the qcow2 on virtio, the data disk beside it | the libvirt style disk boots and the data disk config applies |
| `usb` | the raw disk as a USB stick on xHCI | the USB image boots |

Each waits for `/v1/models` through a forwarded port. `IB_NETBOOT_ONLY="pxe qcow2"` runs a subset; `IB_IPXE_EFI` names the iPXE binary (else `/usr/lib/ipxe/ipxe.efi`, else `apt-get download ipxe`). Measured on the desktop (30 Nov 2026, same kernel): qcow2 file 32.8 MB for a 69 MB disk; `/v1/models` at 0.61 s (qcow2) and 0.84 s (USB) after kernel start, 3.7 s for PXE and 3.9 s for HTTP boot, of which 3 s is the manifest's `wait_secs` for a data disk those guests do not have. From QEMU start: 2.3 s from disk, 9.0 s HTTP boot, 12.6 s PXE, mostly OVMF and the 31 MB download through user networking.
