#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fixtures=$here/../tests/fixtures
old=${OLD:?OLD names the logitdump built before the change}
new=${NEW:?NEW names the logitdump built after it}
for m in tiny-qwen3.5 tiny-qwen3.5-27b tiny-qwen3.5-nvfp4 tiny-qwen3.5-moe; do
    a=$("$old" "$fixtures/$m" 17,300,900 4 2>/dev/null)
    b=$("$new" "$fixtures/$m" 17,300,900 4 2>/dev/null)
    if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "same $m"; else echo "DIFF $m"; echo "old: $a"; echo "new: $b"; fi
done
