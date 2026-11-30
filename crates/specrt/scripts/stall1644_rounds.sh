#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rounds=${ROUNDS:-1}
arms=${ARMS:?name=serve args separated by ;}
for r in $(seq "$rounds"); do
    IFS=';' read -ra list <<<"$arms"
    for arm in "${list[@]}"; do
        name=${arm%%=*}
        args=${arm#*=}
        b=${BIN:?inference-bench binary}
        [ "$name" != "${name#branch}" ] && b=${BRANCH_BIN:-$b}
        [ "$name" != "${name#split}" ] && extra='fuse_speculate = false' || extra=''
        ~/.agents/bin/gpu-run 1 --min-free 40000 -- systemd-run --user --unit=ib-${UNIT_PREFIX:-1644}-$name-r$r --wait --collect -P -q -p MemoryMax=16G -p MemorySwapMax=0 \
            -E RUNTIME_EXTRA="$extra" \
            -E CUDA_VISIBLE_DEVICES=1 -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E HOME="$HOME" -E PATH="$PATH" -E BIN="$b" -E TAG="$name-r$r" \
            -E OUT="${OUT:-/tmp/ib1644}" -E SERVE_ARGS="$args" -E RUST_LOG="${RUST_LOG:-info,specrt::serve=debug}" \
            --working-directory="$PWD" "$here/stall1644.sh"
    done
done
