#!/usr/bin/env bash
set -u
bin=$(readlink -f "${1:?server binary}")
here=$(cd "$(dirname "$0")" && pwd)
model=$(readlink -f "$here/../../specrt/tests/fixtures/speech/tiny-whisper")
port=${PORT:-18925}

hide=()
for lib in $(/sbin/ldconfig -p | awk '/lib(cuda|nvidia-ml)\.so/ {print $NF}') /usr/bin/nvidia-smi; do
    [ -e "$lib" ] && hide+=(--ro-bind /dev/null "$(readlink -f "$lib")")
done

inner=$(mktemp)
trap 'rm -f "$inner"' EXIT
cat >"$inner" <<'EOS'
set -u
bin=$1; model=$2; port=$3
export HOME=/tmp/home; mkdir -p "$HOME"
cat >/tmp/server.toml <<EOF
bind = "127.0.0.1:$port"
[specs]
auto_update = false
data_dir = "/tmp/specs"
[[models]]
id = "tiny-whisper"
model = "$model"
EOF
echo "non-empty libcuda files visible: $(find -L /usr/lib /lib -name 'libcuda.so*' -size +0 2>/dev/null | wc -l)"
"$bin" --config /tmp/server.toml >/tmp/server.log 2>&1 &
pid=$!
for _ in $(seq 100); do curl -s -o /dev/null "http://127.0.0.1:$port/health" && break; sleep 0.2; done
wav=/tmp/audio.wav
{
    printf 'RIFF\x24\xfa\x00\x00WAVEfmt \x10\x00\x00\x00\x03\x00\x01\x00\x80\x3e\x00\x00\x00\xfa\x00\x00\x04\x00\x20\x00data\x00\xfa\x00\x00'
    cat "$model/reference/audio.full.bin"
} >$wav
fail=0
code=$(curl -s -o /tmp/metrics.out -w '%{http_code}' "http://127.0.0.1:$port/metrics")
echo "GET /metrics -> ${code:-none}"
[ "$code" = 200 ] || fail=1
code=$(curl -s -o /tmp/tx.out -w '%{http_code}' -F file=@$wav -F model=whisper-1 -F language=en -F response_format=verbose_json "http://127.0.0.1:$port/v1/audio/transcriptions")
echo "POST /v1/audio/transcriptions -> ${code:-none}"
mcode=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/metrics")
echo "GET /metrics with the model loaded -> ${mcode:-none}"
[ "$mcode" = 200 ] || fail=1
if [ "$code" = 200 ]; then
    want=$(jq -c .greedy "$model/reference.json" | tr -d '[]')
    got=$(jq -c '[.segments[].tokens[]]' /tmp/tx.out | tr -d '[]')
    case "$got" in "$want"*) echo "tokens match the fixture greedy: $want" ;; *) echo "tokens differ: got $got want $want"; fail=1 ;; esac
else
    fail=1
fi
echo "device: $(curl -s "http://127.0.0.1:$port/v1/audio/status" | jq -r .device 2>/dev/null)"
kill -0 $pid 2>/dev/null && echo "server alive" || { echo "server died"; fail=1; }
kill $pid 2>/dev/null; wait $pid 2>/dev/null
grep -i "panic" /tmp/server.log | head -3
exit $fail
EOS

bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp "${hide[@]}" \
    --bind "$inner" /tmp/inner.sh --die-with-parent \
    bash /tmp/inner.sh "$bin" "$model" "$port"
