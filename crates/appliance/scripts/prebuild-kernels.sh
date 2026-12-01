#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
target=${CARGO_TARGET_DIR:-$repo/target}
nvrtc_version=13.0.88
nvrtc_sha256=00038aac08e1dba6f1933237dbfb217ac6452ae24fab970edcac808f103ca64b
work=$(mktemp -d /tmp/ib-prebuild.XXXX)
trap '[ -n "${KEEP:-}" ] || rm -rf "$work"' EXIT

die() {
    echo "FAIL: $*" >&2
    exit 1
}

nvrtc_lib=${IB_NVRTC_LIB:-}
if [ -z "$nvrtc_lib" ]; then
    archive=cuda_nvrtc-linux-x86_64-$nvrtc_version-archive
    curl -fsSL -o "$work/nvrtc.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/linux-x86_64/$archive.tar.xz"
    echo "$nvrtc_sha256  $work/nvrtc.tar.xz" | sha256sum -c --quiet || die "NVRTC archive checksum"
    tar -xJf "$work/nvrtc.tar.xz" -C "$work" "$archive/lib"
    nvrtc_lib=$work/$archive/lib
fi

echo "== build"
(cd "$repo" && cargo build --release -p inference-bench-cli)

root=$work/root
mkdir -p "$root/models/tiny-qwen3.5"
cp "$repo/crates/specrt/tests/fixtures/tiny-qwen3.5/"* "$root/models/tiny-qwen3.5/"
out=$work/kernels

echo "== prebuild"
LD_LIBRARY_PATH=$nvrtc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} HOME=$work/home \
    "$target/release/inference-bench" prebuild --config "$repo/crates/appliance/qemu/prebuild-server.toml" \
    --root "$root" --gpu all --out "$out" | tee "$work/prebuild.txt"

grep -q skipped "$work/prebuild.txt" && die "a model or GPU was skipped"
for gpu in a100 rtx-4090 l4 l40s h100-sxm h100-pcie rtx-5090 rtx-pro-6000; do
    grep -q "^tiny-qwen3.5 $gpu " "$work/prebuild.txt" || die "no cubin for $gpu"
done
count=$(find "$out" -name '*.cubin' | wc -l)
[ "$count" -ge 8 ] || die "$count cubins, want at least 8"
for f in "$out"/*.cubin; do
    [ "$(head -c 4 "$f" | od -An -tx1 | tr -d ' ')" = 7f454c46 ] || die "$f is not an ELF cubin"
done
echo "cubins $count, $(du -sh "$out" | cut -f1)"
echo PASS
