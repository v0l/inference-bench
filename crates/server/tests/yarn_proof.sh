#!/usr/bin/env bash
set -u
BIN=${1:?server binary}
FACTOR=${2:-2}
PORT=${3:-18670}
FIXTURE=$(cd "$(dirname "$0")/../../specrt/tests/fixtures/tiny-qwen3.5" && pwd)
DIR=$(mktemp -d /tmp/ib-1670.XXXX)
MODEL=$DIR/tiny
mkdir -p "$MODEL"
ln -s "$FIXTURE/model.safetensors" "$MODEL/model.safetensors"
cp "$FIXTURE/config.json" "$MODEL/config.json"
cat > "$MODEL/tokenizer.json" <<'EOF'
{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2},"unk_token":"[UNK]"}}
EOF
RT=""
[ "$FACTOR" != "0" ] && RT="[runtime]
rope_extension = { type = \"yarn\", factor = $FACTOR }"
cat > "$DIR/server.toml" <<EOF
bind = "127.0.0.1:$PORT"
max_num_seqs = 1
max_model_len = 8192
$RT
[[placement.devices]]
name = "box/gpu0"
host = "box"
ordinal = 0
memory_gib = 90
bandwidth_gbs = 1800
tflops = 500
reserve_gib = 1
[[models]]
id = "tiny"
model = "$MODEL"
EOF
UNIT=ib-1670-serve
systemd-run --user --unit=$UNIT -p MemoryMax=16G -p MemorySwapMax=0 -E CUDA_VISIBLE_DEVICES=1 -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E RUST_LOG=info "$BIN" -c "$DIR/server.toml" >/dev/null 2>&1
for i in $(seq 1 60); do curl -sf "http://127.0.0.1:$PORT/props" >/dev/null 2>&1 && break; sleep 1; done
words() { python3 -c "print(' '.join(['a']*$1))"; }
ask() {
  local n=$1
  echo "--- completions with a $n word prompt (max_tokens 4)"
  curl -s -w '\nHTTP %{http_code}\n' "http://127.0.0.1:$PORT/v1/completions" -H 'content-type: application/json' -d "{\"model\":\"tiny\",\"prompt\":\"$(words $n)\",\"max_tokens\":4}" | cut -c1-400
}
echo "--- GET /props"
curl -s "http://127.0.0.1:$PORT/props" | python3 -c "import sys,json; d=json.load(sys.stdin); print('n_ctx', d['default_generation_settings']['n_ctx'])" || journalctl --user -u $UNIT --no-pager | tail -8
ask 6000
ask 9000
journalctl --user -u $UNIT --no-pager 2>/dev/null | grep -iE "solved placement|error|above the" | cut -c1-300 | head -5
systemctl --user stop $UNIT
sleep 1
curl -sf "http://127.0.0.1:$PORT/props" >/dev/null 2>&1 && echo "PORT STILL OPEN" || echo "port $PORT free"
rm -rf "$DIR"
