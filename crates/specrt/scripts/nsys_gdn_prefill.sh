#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
crate=$(cd "$here/.." && pwd)
bin=${BIN:?BIN names the bench binary}
name=${NAME:?NAME names the run}
out=${OUT:-/tmp/nsys_gdn_prefill}
spec=${SPEC:-$crate/tests/fixtures/qwen3.8-27b-nvfp4.toml}
tokens=${TOKENS:-4096}
mkdir -p "$out"
~/.agents/bin/gpu-run 1 --min-free 40000 -- systemd-run --user --wait --collect -P -q -p MemoryMax=24G -p MemorySwapMax=0 \
    -E CUDA_VISIBLE_DEVICES=1 -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E HOME="$HOME" -E PATH="$PATH" --working-directory="$crate" \
    nsys profile -t cuda --cuda-graph-trace=node -o "$out/$name" --force-overwrite true \
    "$bin" --runs 3 "$spec" "$tokens" 2 >"$out/$name.log" 2>&1
nsys export -t sqlite -o "$out/$name.sqlite" --force-overwrite true "$out/$name.nsys-rep" >/dev/null 2>&1
python3 "$here/gdn_prefill_time.py" "$out/$name.sqlite" $((tokens / 2)) 2
