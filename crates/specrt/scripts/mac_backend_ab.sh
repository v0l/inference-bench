#!/usr/bin/env bash
set -euo pipefail

if [ "$(uname)" != "Darwin" ]; then
  here=$(cd "$(dirname "$0")/../../.." && pwd)
  rsync -az --delete --exclude target --exclude .git "$here/" "${MAC:-mac}:git/ib-bench/"
  ssh "${MAC:-mac}" "bash ~/git/ib-bench/crates/specrt/scripts/mac_backend_ab.sh $*"
  exit
fi

source "$HOME/.cargo/env"
ROUNDS=${ROUNDS:-3}
RUNS=${RUNS:-5}
MODELS=${MODELS-"Qwen3-0.6B-BF16 Qwen3-0.6B-Q4_K_M Llama-3.2-1B-Instruct-Q4_K_M Qwen2.5-7B-Instruct-Q4_K_M"}
LENS=${LENS:-128,1024}
OUT=${OUT:-$HOME/bench-out/backend-ab-$(date +%Y%m%d-%H%M)}
SRC=${SRC:-$HOME/git/ib-bench}
mkdir -p "$OUT"

(cd "$SRC" && cargo build --release -p inference-bench-specrt --features wgpu,metal --bin bench)
BENCH=$SRC/target/release/bench

note() {
  echo "uptime: $(uptime)"
  if pgrep -f gcad-sim-worker >/dev/null; then
    echo "gcad-sim-worker: daemon up, children $(pgrep -P "$(pgrep -f gcad-sim-worker | head -1)" | wc -l | tr -d ' ')"
  else
    echo "gcad-sim-worker: not running"
  fi
}

phase() {
  local name=$1 a=$2 b=$3
  for round in $(seq 1 "$ROUNDS"); do
    note > "$OUT/$name.round$round.load.txt"
    for m in $MODELS; do
      if [ $((round % 2)) -eq 1 ]; then order="A B"; else order="B A"; fi
      for label in $order; do
        flag=$a
        [ "$label" = B ] && flag=$b
        "$BENCH" --$flag --runs "$RUNS" "$HOME/models/$m.gguf" "$LENS" 128 > "$OUT/$name.round$round.$m.$label.txt" 2>&1
      done
    done
  done
}

phase control wgpu wgpu
phase metal wgpu metal

python3 - "$OUT" <<'PY'
import sys, glob, re, os, statistics
out = sys.argv[1]
METRIC = 2 if os.environ.get("METRIC") == "prefill" else 3
cells = {}
for f in glob.glob(out + "/*.txt"):
    base = os.path.basename(f)
    if ".load." in base:
        continue
    phase, rnd, rest = base.split(".", 2)
    model, side, _ = rest.rsplit(".", 2)
    for m in re.finditer(r"prompt=(\d+) prefill=([\d.]+) tok/s decode=([\d.]+) tok/s", open(f).read()):
        cells.setdefault((phase, model, int(m[1]), side), []).append(float(m[METRIC]))
print(f"{'model':34} {'prompt':>6} {'ctl A':>8} {'ctl B':>8} {'ctl B/A':>8} {'ctl spread':>10} {'wgpu':>8} {'metal':>8} {'m/w':>7}")
for model in sorted({k[1] for k in cells}):
    for p in sorted({k[2] for k in cells if k[1] == model}):
        ca = cells.get(("control", model, p, "A"), [])
        cb = cells.get(("control", model, p, "B"), [])
        wa = cells.get(("metal", model, p, "A"), [])
        mb = cells.get(("metal", model, p, "B"), [])
        if not (ca and cb and wa and mb):
            continue
        ratios = [b / a for a, b in zip(ca, cb)]
        spread = max(ratios) - min(ratios)
        print(f"{model:34} {p:6d} {statistics.median(ca):8.1f} {statistics.median(cb):8.1f} {statistics.median(ratios):8.3f} {spread:10.3f} {statistics.median(wa):8.1f} {statistics.median(mb):8.1f} {statistics.median(mb)/statistics.median(wa):7.3f}")
        print("   metal ratios per round", " ".join(f"{b/a:.3f}" for a, b in zip(wa, mb)))
PY
echo "raw output in $OUT"
