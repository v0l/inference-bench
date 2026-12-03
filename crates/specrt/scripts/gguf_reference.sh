#!/usr/bin/env bash
set -euo pipefail
# usage: gguf_reference.sh LLAMA_CPP_CHECKOUT model.gguf out_prefix n_gpu_layers n_gen tok0 tok1 ...
L=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
bin=$(mktemp -d)/gguf_reference
cc -O2 "$here/gguf_reference.c" -I"$L/include" -I"$L/ggml/include" -L"$L/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin" -o "$bin"
echo "llama.cpp $(git -C "$L" rev-parse --short HEAD)"
"$bin" "$@"
