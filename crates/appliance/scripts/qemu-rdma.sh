#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/qemu-lib.sh"
boot_timeout=${IB_QEMU_TIMEOUT:-180}
l2_port=${IB_QEMU_L2_PORT:-18190}
libdir=${IB_VERBS_LIBDIR:-/usr/lib/x86_64-linux-gnu}
driver_dir=${IB_VERBS_DRIVERS:-/etc/libibverbs.d}
tool zstd zstd >/dev/null
tool cpio cpio >/dev/null
[ -f "$libdir/libibverbs.so.1" ] || die "no $libdir/libibverbs.so.1 (package libibverbs1)"
for p in rxe mlx5; do
    [ -e "$libdir/libibverbs/lib$p-rdmav34.so" ] || die "no $libdir/libibverbs/lib$p-rdmav34.so (package ibverbs-providers)"
    [ -f "$driver_dir/$p.driver" ] || die "no $driver_dir/$p.driver (package ibverbs-providers)"
done
for opt in $(grep -o '^CONFIG_[A-Z0-9_]*' "$repo/crates/appliance/kernel/rdma.config"); do
    want=$(grep "^$opt=" "$repo/crates/appliance/kernel/rdma.config" | cut -d= -f2)
    have=$(grep -h "^$opt=" "/boot/config-$release" "/lib/modules/$release/build/.config" 2>/dev/null | head -1 | cut -d= -f2) || true
    if [ -n "$have" ] && [ "$have" != "$want" ] && ! { [ "$want" = m ] && [ "$have" = y ]; }; then
        die "the kernel $release has $opt=$have, the RDMA image needs $want (crates/appliance/kernel/rdma.config)"
    fi
done

echo "== build"
(cd "$repo" && cargo build --release -p inference-bench-specrt --bin rdmacheck && cargo build --release -p inference-bench-appliance-init -p inference-bench-appliance)
(cd "$repo" && "$target/release/appliance" build crates/appliance/qemu/rdma.toml \
    --var kernel="$kernel" \
    --var release="$release" \
    --var init="$target/release/appliance-init" \
    --var rdmacheck="$target/release/rdmacheck" \
    --var config="$repo/crates/appliance/qemu/rdmacheck.toml" \
    --var libdir="$libdir" \
    --var driver_dir="$driver_dir" \
    --var qwen="$repo/crates/specrt/tests/fixtures/tiny-qwen3.5" \
    --var stub="$stub" \
    --var version=1 \
    --var out="$work/out") | tee "$work/build.txt"
for m in core/ib_core core/ib_uverbs sw/rxe/rdma_rxe hw/mlx5/mlx5_ib; do
    grep -q "^module kernel/drivers/infiniband/$m\.ko" "$work/build.txt" || die "the image has no $m"
done
grep -q "^module kernel/drivers/net/ethernet/mellanox/mlx5/core/mlx5_core\.ko" "$work/build.txt" || die "the image has no mlx5_core"

echo "== verbs and providers resolve inside the image alone"
mkdir "$work/root"
zstd -dc "$work/out/initramfs.cpio.zst" | (cd "$work/root" && cpio -id --quiet --no-absolute-filenames --nonmatching 'dev/*')
lib=$work/root/usr/lib/x86_64-linux-gnu
for f in libibverbs.so.1 libibverbs/librxe-rdmav34.so libibverbs/libmlx5-rdmav34.so; do
    out=$(env -i "$work/root/lib64/ld-linux-x86-64.so.2" --library-path "$lib" --list "$lib/$f" 2>&1) || die "$f does not load: $out"
    echo "$out" | grep "=> " | grep -v "=> $work/root/" && die "$f resolves a library from outside the image"
done
for p in rxe mlx5; do
    [ "$(cat "$work/root/etc/libibverbs.d/$p.driver")" = "driver $p" ] || die "the image has no $p provider entry"
done
echo "libibverbs, librxe and libmlx5 resolve inside the image"

guest() {
    local name=$1 net=$2 mac=$3 addr=$4 role=$5
    "$qemu" -enable-kvm -cpu host -smp 2 -m 1024 -machine q35 \
        -display none -vga none -serial "file:$work/$name.log" -monitor "unix:$work/$name.mon,server,nowait" \
        -kernel "$kernel" -initrd "$work/out/initramfs.cpio.zst" \
        -append "console=ttyS0 quiet loglevel=4 panic=-1 ip=off rdma.addr=eth0=$addr/24 ib.linkcheck.role=$role ib.linkcheck.peer=10.100.60.1" \
        -netdev "socket,id=r0,$net" -device "virtio-net-pci,netdev=r0,mac=$mac" \
        -no-reboot &
}
pids=()
stop_guests() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
cleanup_hooks+=(stop_guests)

wait_line() {
    local file=$1 pattern=$2 timeout=$3
    for _ in $(seq $((timeout * 10))); do
        grep -aq -- "$pattern" "$file" 2>/dev/null && return 0
        for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || die "a guest exited early"; done
        sleep 0.1
    done
    return 1
}

echo "== boot two guests on one ethernet segment"
start=$(date +%s.%N)
guest stage "listen=127.0.0.1:$l2_port" 52:54:00:00:60:01 10.100.60.1 serve
pids+=($!)
for _ in $(seq 100); do
    [ -S "$work/stage.mon" ] && break
    sleep 0.05
done
guest driver "connect=127.0.0.1:$l2_port" 52:54:00:00:60:02 10.100.60.2 drive
pids+=($!)

wait_line "$work/driver.log" "rdmacheck: \(PASS\|FAIL\)" "$boot_timeout" || { tail -30 "$work/stage.log" >&2; tail -40 "$work/driver.log" >&2; die "no rdmacheck result within $boot_timeout s"; }
done_at=$(date +%s.%N)
if grep -aq "rdmacheck: FAIL" "$work/driver.log"; then
    tail -30 "$work/stage.log" >&2
    tail -40 "$work/driver.log" >&2
    die "$(grep -a 'rdmacheck: FAIL' "$work/driver.log")"
fi

for g in stage driver; do
    log=$work/$g.log
    grep -aq "appliance-init .* module ib_uverbs loaded" "$log" || die "$g did not load ib_uverbs"
    grep -aq "appliance-init .* module rdma_rxe loaded" "$log" || die "$g did not load rdma_rxe"
    grep -aq "appliance-init .* module mlx5_ib loaded" "$log" || die "$g did not load mlx5_ib"
    grep -aq "appliance-init .* rdma: soft RoCE rxe0 on eth0" "$log" || die "$g made no soft RoCE link"
    grep -aq "appliance-init .* rdma: rxe0/1 ACTIVE Ethernet on eth0 gids \[10.100.60." "$log" || die "$g rxe0 is not active with its IPv4 GID: $(grep -a 'rdma' "$log")"
done
grep -aq "rdmacheck: serving embed on 0.0.0.0:7101 and head on 0.0.0.0:7102 (Rdma)" "$work/stage.log" || die "the stage guest did not serve"
grep -aq "stage link is rdma.*rxe0" "$work/driver.log" || die "the driver never logged an rdma stage link on rxe0"
grep -a "rdmacheck: " "$work/driver.log" | sed 's/^.*rdmacheck: /  /'

echo "== power off"
for g in stage driver; do
    echo system_powerdown | socat - "unix-connect:$work/$g.mon" >/dev/null
done
for p in "${pids[@]}"; do
    for _ in $(seq 300); do kill -0 "$p" 2>/dev/null || break; sleep 0.1; done
    kill -0 "$p" 2>/dev/null && die "a guest did not power off within 30 s"
done
pids=()
for g in stage driver; do
    grep -aq "appliance-init .* power off" "$work/$g.log" || die "$g did not power off through init"
done

echo "== result"
grep "^initramfs_bytes\|^uki_bytes\|^unpacked_bytes" "$work/build.txt"
for g in stage driver; do
    at=$(grep -ao 'appliance-init \[ *[0-9.]*\] rdma: [0-9]* of [0-9]* ports active' "$work/$g.log" | head -1 | sed 's/^appliance-init \[ *\([0-9.]*\)\].*/\1/')
    echo "${g}_kernel_start_to_rdma_active_s $at"
done
awk -v a="$start" -v b="$done_at" 'BEGIN { printf "host_qemu_start_to_pass_s %.3f\n", b - a }'
echo PASS
