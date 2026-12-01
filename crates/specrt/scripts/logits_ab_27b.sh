#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
crate=$(cd "$here/.." && pwd)
old=${OLD:?OLD names the bin dir built before the change}
new=${NEW:?NEW names the bin dir built after it}
spec=${SPEC:-$here/../tests/fixtures/qwen3.8-27b-nvfp4.toml}
lens=${LENS:-17,1100,4096}
dev=${CUDA_VISIBLE_DEVICES:?run under gpu-run}
run() { systemd-run --user --wait --collect -P -q -p MemoryMax=24G -p MemorySwapMax=0 -E CUDA_VISIBLE_DEVICES="$dev" -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E HOME="$HOME" --working-directory="$crate" "$@"; }
a=$(run "$old/logitdump" "$spec" "$lens" 1 2>&1 | grep -E "len=|rror")
b=$(run "$new/logitdump" "$spec" "$lens" 1 2>&1 | grep -E "len=|rror")
echo "old:"; echo "$a"
echo "new:"; echo "$b"
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "same"; else echo "DIFF"; fi
