#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/../gpu/pins.sh"
out=${1:?usage: gpu-payload.sh <out dir>}
release=${IB_KERNEL_RELEASE:-$(uname -r)}
cache=${IB_GPU_CACHE:-$HOME/.cache/inference-bench/appliance-gpu}
jobs=${IB_GPU_JOBS:-$(nproc)}

die() {
    echo "FAIL: $*" >&2
    exit 1
}

[ -d "/lib/modules/$release/build" ] || die "no kernel build tree at /lib/modules/$release/build (package linux-headers-$release)"
for t in curl sha256sum tar make strip; do command -v "$t" >/dev/null || die "$t is missing"; done
modinfo=$(command -v modinfo || echo /sbin/modinfo)
[ -x "$modinfo" ] || die "modinfo is missing (package kmod)"

fetch() {
    local url=$1 sum=$2 file=$cache/${3:-$(basename "$1")}
    mkdir -p "$cache"
    if [ ! -f "$file" ] || ! echo "$sum  $file" | sha256sum -c --quiet - 2>/dev/null; then
        echo "== download $url" >&2
        curl -sSfL --retry 3 -o "$file.partial" "$url"
        mv "$file.partial" "$file"
    fi
    echo "$sum  $file" | sha256sum -c --quiet - || die "$file does not match the pinned sha256"
    echo "$file"
}

run=$(fetch "$driver_run_url" "$driver_run_sha256")
src=$(fetch "$modules_url" "$modules_sha256" "open-gpu-kernel-modules-$modules_tag.tar.gz")
nvrtc=$(fetch "$nvrtc_url" "$nvrtc_sha256")

work=$(mktemp -d /tmp/ib-gpu-payload.XXXX)
trap 'rm -rf "$work"' EXIT
rm -rf "$out"
mkdir -p "$out/modules" "$out/lib" "$out/firmware/nvidia/$driver_version" "$out/licenses"

echo "== extract the driver .run (no kernel modules, nothing installed)"
sh "$run" --extract-only --target "$work/run" >/dev/null
for l in "${driver_libs[@]}"; do
    cp "$work/run/$l" "$out/lib/$l"
done
for f in "${gsp_firmware[@]}"; do
    cp "$work/run/firmware/$f" "$out/firmware/nvidia/$driver_version/$f"
done
cp "$work/run/LICENSE" "$out/licenses/NVIDIA-DRIVER-LICENSE"

echo "== NVRTC $nvrtc_version"
tar xJf "$nvrtc" -C "$work"
nv=$work/cuda_nvrtc-linux-x86_64-$nvrtc_version-archive
cp "$nv/lib/libnvrtc.so.$nvrtc_version" "$nv/lib/libnvrtc-builtins.so.$nvrtc_version" "$out/lib/"
cp "$nv/LICENSE" "$out/licenses/CUDA-EULA"

echo "== open-gpu-kernel-modules $modules_tag for $release"
mkdir "$work/src"
tar xzf "$src" -C "$work/src" --strip-components=1
started=$(date +%s)
make -s -C "$work/src" modules -j"$jobs" KERNEL_UNAME="$release" NV_EXCLUDE_KERNEL_MODULES="nvidia-drm nvidia-modeset nvidia-peermem" \
    >"$work/make.log" 2>&1 || { tail -30 "$work/make.log" >&2; die "module build failed"; }
echo "modules_build_s $(($(date +%s) - started))"
cp "$work/src/COPYING" "$out/licenses/open-gpu-kernel-modules-COPYING"
for m in "${kernel_modules[@]}"; do
    ko=$work/src/kernel-open/$m.ko
    magic=$("$modinfo" -F vermagic "$ko" | awk '{print $1}')
    [ "$magic" = "$release" ] || die "$m.ko vermagic $magic, wanted $release"
    strip --strip-debug -o "$out/modules/$m.ko" "$ko"
done

ln -s "libcuda.so.$driver_version" "$out/lib/libcuda.so.1"
ln -s libcuda.so.1 "$out/lib/libcuda.so"
ln -s "libnvidia-ptxjitcompiler.so.$driver_version" "$out/lib/libnvidia-ptxjitcompiler.so.1"
ln -s "libnvidia-nvvm.so.$driver_version" "$out/lib/libnvidia-nvvm.so.4"
ln -s "libnvidia-ml.so.$driver_version" "$out/lib/libnvidia-ml.so.1"
ln -s "libnvrtc.so.$nvrtc_version" "$out/lib/libnvrtc.so.13"
ln -s libnvrtc.so.13 "$out/lib/libnvrtc.so"
ln -s "libnvrtc-builtins.so.$nvrtc_version" "$out/lib/libnvrtc-builtins.so.${nvrtc_version%.*}"

cat >"$out/licenses/SOURCE" <<EOF
NVIDIA kernel modules nvidia.ko and nvidia-uvm.ko in this image are built from
open-gpu-kernel-modules tag $modules_tag (commit $modules_commit),
$modules_url
for Linux $release, dual licensed MIT/GPLv2 (open-gpu-kernel-modules-COPYING).

GSP firmware and driver libraries come unmodified from
$driver_run_url
(sha256 $driver_run_sha256) under the NVIDIA driver licence (NVIDIA-DRIVER-LICENSE).

libnvrtc and libnvrtc-builtins come unmodified from
$nvrtc_url
(sha256 $nvrtc_sha256) under the CUDA EULA (CUDA-EULA), Attachment A.
EOF

cat >"$out/payload.env" <<EOF
driver=$driver_version
nvrtc=$nvrtc_version
release=$release
EOF

(cd "$out" && find . -type f ! -name SHA256SUMS -printf '%P\n' | sort | xargs sha256sum >SHA256SUMS)
for l in "${driver_libs[@]}"; do
    a=$(sha256sum <"$work/run/$l") b=$(sha256sum <"$out/lib/$l")
    [ "$a" = "$b" ] || die "$l differs from the .run"
done
du -sb "$out" | awk '{print "payload_bytes", $1}'
echo "payload in $out"
