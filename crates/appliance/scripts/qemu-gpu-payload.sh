#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
source "$repo/crates/appliance/gpu/pins.sh"
port=${IB_QEMU_PORT:-18081}
boot_timeout=${IB_QEMU_TIMEOUT:-180}
payload=${IB_GPU_PAYLOAD:-$work/payload}
tool zstd zstd >/dev/null
tool cpio cpio >/dev/null

build_binaries
if [ ! -f "$payload/payload.env" ]; then
    "$repo/crates/appliance/scripts/gpu-payload.sh" "$payload" | tee "$work/payload.txt"
fi
grep -qx "release=$release" "$payload/payload.env" || die "the payload in $payload was built for another kernel: $(cat "$payload/payload.env")"
appliance=$target/release/appliance
prebuild_kernels "$payload/lib" "$work/kernels"

echo "== image"
(cd "$repo" && "$appliance" build crates/appliance/gpu/appliance.toml \
    --var kernel="$kernel" \
    --var release="$release" \
    --var init="$target/release/appliance-init" \
    --var e2fsck="$e2fsck" \
    --var server="$target/release/inference-bench-server" \
    --var config="$repo/crates/appliance/gpu/server.toml" \
    --var payload="$payload" \
    --var kernels="$work/kernels" \
    --var whisper="$fixture" \
    --var qwen="$repo/crates/specrt/tests/fixtures/tiny-qwen3.5" \
    --var tokenizer="$repo/crates/appliance/gpu/tiny-tokenizer.json" \
    --var libdir="${IB_VERBS_LIBDIR:-/usr/lib/x86_64-linux-gnu}" --var driver_dir="${IB_VERBS_DRIVERS:-/etc/libibverbs.d}" \
    --var stub="$stub" \
    --var data_wait_secs=3 \
    --var version=1 \
    --var out="$work/out") | tee "$work/build.txt"
drm_builtin=false
grep -q '/drm\.ko' "/lib/modules/$release/modules.builtin" 2>/dev/null && drm_builtin=true
if ! $drm_builtin; then
    grep -q "^module kernel/drivers/gpu/drm/drm.ko" "$work/build.txt" || die "the image has no drm.ko and the kernel does not build it in"
fi
for m in extra/nvidia.ko extra/nvidia_uvm.ko \
    kernel/drivers/infiniband/core/ib_uverbs.ko kernel/drivers/infiniband/sw/rxe/rdma_rxe.ko kernel/drivers/infiniband/hw/mlx5/mlx5_ib.ko \
    kernel/drivers/net/ethernet/mellanox/mlx5/core/mlx5_core.ko; do
    grep -q "^module $m" "$work/build.txt" || die "the image has no $m"
done

echo "== the payload resolves inside the image alone"
mkdir "$work/root"
zstd -dc "$work/out/initramfs.cpio.zst" | (cd "$work/root" && cpio -id --quiet --no-absolute-filenames --nonmatching 'dev/*')
lib=$work/root/usr/lib/x86_64-linux-gnu
for f in "${driver_libs[@]}" "libnvrtc.so.$nvrtc_version" "libnvrtc-builtins.so.$nvrtc_version"; do
    cmp -s "$payload/lib/$f" "$lib/$f" || die "$f in the image differs from the payload"
done
for f in "${gsp_firmware[@]}"; do
    cmp -s "$payload/firmware/nvidia/$driver_version/$f" "$work/root/lib/firmware/nvidia/$driver_version/$f" || die "$f in the image differs from the .run"
done
for f in NVIDIA-DRIVER-LICENSE CUDA-EULA open-gpu-kernel-modules-COPYING SOURCE SHA256SUMS; do
    [ -s "$work/root/usr/share/licenses/nvidia/$f" ] || die "the image has no /usr/share/licenses/nvidia/$f"
done
grep -q "$modules_tag (commit $modules_commit)" "$work/root/usr/share/licenses/nvidia/SOURCE" || die "SOURCE does not name the module tag"
[ "$(readlink "$lib/libcuda.so.1")" = "libcuda.so.$driver_version" ] || die "libcuda.so.1 is not a link to the driver library"
for f in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4 libnvidia-ml.so.1 \
    "libnvidia-gpucomp.so.$driver_version" "libnvidia-tileiras.so.$driver_version" libnvrtc.so libnvrtc-builtins.so.${nvrtc_version%.*}; do
    out=$(env -i "$work/root/lib64/ld-linux-x86-64.so.2" --library-path "$lib" --list "$lib/$f" 2>&1) || die "$f does not load: $out"
    echo "$out" | grep "=> " | grep -v "=> $work/root/" && die "$f resolves a library from outside the image"
done
echo "every payload library resolves inside the image"
for f in libibverbs.so.1 libibverbs/librxe-rdmav34.so libibverbs/libmlx5-rdmav34.so; do
    out=$(env -i "$work/root/lib64/ld-linux-x86-64.so.2" --library-path "$lib" --list "$lib/$f" 2>&1) || die "$f does not load: $out"
    echo "$out" | grep "=> " | grep -v "=> $work/root/" && die "$f resolves a library from outside the image"
done
for p in rxe mlx5; do
    [ "$(cat "$work/root/etc/libibverbs.d/$p.driver")" = "driver $p" ] || die "the image has no $p provider entry"
done
echo "libibverbs, librxe and libmlx5 resolve inside the image"
cubins=$(find "$work/kernels" -name '*.cubin' | wc -l)
[ "$cubins" -ge 1 ] || die "prebuild wrote no cubins"
diff -rq "$work/kernels" "$work/root/usr/share/inference-bench/kernels" >/dev/null || die "the image's kernel set differs from the prebuild output"
echo "prebuilt cubins in the image: $cubins"

mkdir -p "$work/data"
cp "$repo/crates/appliance/qemu/data-server.toml" "$work/data/server.toml"
key=$(sed -n 's/^api_keys = \["\(.*\)"\]/\1/p' "$work/data/server.toml")
truncate -s 64M "$work/data.img"
"$mkfs_ext4" -q -F -L ib-data -d "$work/data" "$work/data.img" || die "mkfs.ext4 failed"
"$appliance" disk "$work/out/inference-bench.efi" --out "$work/boot.raw" >/dev/null
cp "$ovmf_vars" "$work/vars.fd"

echo "== boot with no GPU"
"$qemu" -enable-kvm -cpu host -smp 2 -m 4096 -machine q35 \
    -display none -vga none -serial "file:$work/console.log" -monitor "unix:$work/mon,server,nowait" \
    -drive "if=pflash,format=raw,readonly=on,file=$ovmf_code" \
    -drive "if=pflash,format=raw,file=$work/vars.fd" \
    -drive "file=$work/data.img,format=raw,if=virtio" \
    -drive "file=$work/boot.raw,format=raw,if=virtio" \
    -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$port-:8080" -device virtio-net-pci,netdev=n0 \
    -no-reboot &
qemu_pid=$!
wait_models "$port" "$key" "$boot_timeout" 1
$drm_builtin || grep -aq "appliance-init .* module drm loaded" "$work/console.log" || die "drm was not loaded before nvidia"
grep -aq "appliance-init .* module /lib/modules/$release/extra/nvidia.ko: No such device" "$work/console.log" ||
    die "nvidia.ko did not load as far as finding no GPU: $(grep -a 'nvidia' "$work/console.log" | head -5)"
grep -aq "appliance-init .* nvidia: no GPU" "$work/console.log" || die "init did not report that no GPU came up"
for m in ib_uverbs rdma_rxe mlx5_ib; do
    grep -aq "appliance-init .* module $m loaded" "$work/console.log" || die "$m was not loaded"
done
grep -aq "appliance-init .* rdma: 0 of 0 ports active" "$work/console.log" || die "init did not report the RDMA ports: $(grep -a 'rdma' "$work/console.log")"
grep -aq "appliance-init .* prebuilt kernels: $cubins copied ([0-9]* bytes), 0 already in /var/lib/inference-bench/.cache/specrt" "$work/console.log" ||
    die "init did not seed the prebuilt kernels into the JIT cache on the data disk: $(grep -a 'prebuilt' "$work/console.log")"

echo "== transcribe (libcuda loads, no device, CPU fallback)"
transcribe_check "$port" "$key"
grep -aq "no CUDA device for speech, transcribing on the CPU.*CUDA_ERROR_NO_DEVICE" "$work/console.log" ||
    die "the server did not load libcuda from the image: $(grep -a 'speech' "$work/console.log" | head -3)"

echo "== power off"
power_off
serving=$(serving_seconds "$work/console.log" "$boot_timeout") || die "init did not log when the server started answering"
echo "== result"
grep "^initramfs_bytes\|^uki_bytes\|^unpacked_bytes" "$work/build.txt"
echo "kernel_start_to_serving_s $serving"
echo PASS
