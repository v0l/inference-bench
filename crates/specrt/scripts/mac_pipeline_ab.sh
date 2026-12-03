#!/usr/bin/env bash
set -euo pipefail

if [ "$(uname)" != "Darwin" ]; then
  here=$(cd "$(dirname "$0")/../../.." && pwd)
  rsync -az --delete --exclude target --exclude .git "$here/" "${MAC:-mac}:git/ib-1380/"
  ssh "${MAC:-mac}" "bash ~/git/ib-1380/crates/specrt/scripts/mac_pipeline_ab.sh $*"
  exit
fi

source "$HOME/.cargo/env"
ROUNDS=${ROUNDS:-3}
RUNS=${RUNS:-5}
MODELS=${MODELS-"Qwen3-0.6B-BF16 Qwen3-0.6B-Q4_K_M Llama-3.2-1B-Instruct-Q4_K_M Qwen2.5-7B-Instruct-Q4_K_M"}
LENS=${LENS:-128,1024}
OUT=${OUT:-$HOME/bench-out/pipeline-ab-$(date +%Y%m%d-%H%M)}
SKIP_BUILD=${SKIP_BUILD:-}
SRC=$HOME/git/ib-1380
mkdir -p "$OUT"

(cd "$SRC" && CARGO_TARGET_DIR=$HOME/git/ib-bench/target cargo build --release -p inference-bench-specrt --features wgpu,metal --bin bench)
BENCH=$HOME/git/ib-bench/target/release/bench

note() {
  echo "uptime: $(uptime)"
  if pgrep -f gcad-sim-worker >/dev/null; then
    echo "gcad-sim-worker: daemon up, children $(pgrep -P "$(pgrep -f gcad-sim-worker | head -1)" | wc -l | tr -d ' ')"
  else
    echo "gcad-sim-worker: not running"
  fi
}

args_for() {
  case $1 in
    base) echo "--set metal_icb=false --set pipeline_depth=0" ;;
    r1) echo "--set metal_icb=false --set pipeline_depth=2" ;;
    r2) echo "--set metal_icb=true --set pipeline_depth=0" ;;
  esac
}

load_ok() {
  local l
  l=$(uptime | sed 's/.*averages: //; s/,//g')
  set -- $l
  awk -v a="$1" -v c="$3" -v cap="${LOAD_CAP:-6.5}" 'BEGIN { exit !(a < c && a <= cap) }' && [ "$(pgrep -f simruntime | wc -l | tr -d ' ')" -eq 0 ]
}

cell() {
  local file=$1 arm=$2 model=$3 try tmp="$1.tmp"
  for try in 1 2 3; do
    until load_ok; do sleep 30; done
    local start
    start=$(uptime | sed 's/.*averages: //')
    "$BENCH" --metal $(args_for "$arm") --runs "$RUNS" "$HOME/models/$model.gguf" "$LENS" 128 > "$tmp" 2>&1
    if load_ok; then
      echo "load at start: $start; at end: $(uptime | sed 's/.*averages: //')" >> "$tmp"
      mv "$tmp" "$file"
      return 0
    fi
    echo "cell $file voided on try $try" >> "$OUT/voided.txt"
  done
  return 0
}

phase() {
  local name=$1 a=$2 b=$3
  touch "$OUT/gated"
  for round in $(seq 1 "$ROUNDS"); do
    note > "$OUT/$name.round$round.load.txt"
    for m in $MODELS; do
      if [ $((round % 2)) -eq 1 ]; then order="A B"; else order="B A"; fi
      for label in $order; do
        arm=$a
        [ "$label" = B ] && arm=$b
        cell "$OUT/$name.round$round.$m.$label.txt" "$arm" "$m"
      done
    done
  done
}

PHASES=${PHASES:-"control r1 r2"}
for p in $PHASES; do
  case $p in
    control) phase control base base ;;
    r1) phase r1 base r1 ;;
    r2) phase r2 r1 r2 ;;
  esac
done

python3 - "$OUT" <<'PY'
import sys, glob, re, os, statistics
out = sys.argv[1]
cells = {}
for f in glob.glob(out + "/*.txt"):
    base = os.path.basename(f)
    if ".load." in base:
        continue
    phase, rnd, rest = base.split(".", 2)
    model, side, _ = rest.rsplit(".", 2)
    for m in re.finditer(r"prompt=(\d+) prefill=([\d.]+) tok/s decode=([\d.]+) tok/s .*encode=(\d+) us", open(f).read()):
        cells.setdefault((phase, model, int(m[1]), side), []).append((float(m[3]), float(m[4])))
print(f"{'phase':8} {'model':34} {'ctx':>5} {'A tok/s':>8} {'B tok/s':>8} {'B/A':>6} {'spread':>7} {'A enc us':>9} {'B enc us':>9}")
for phase in ("control", "r1", "r2"):
    for model in sorted({k[1] for k in cells}):
        for p in sorted({k[2] for k in cells if k[1] == model}):
            a = cells.get((phase, model, p, "A"), [])
            b = cells.get((phase, model, p, "B"), [])
            if not (a and b):
                continue
            ratios = [y[0] / x[0] for x, y in zip(a, b)]
            print(f"{phase:8} {model:34} {p:5d} {statistics.median(x[0] for x in a):8.1f} {statistics.median(x[0] for x in b):8.1f} {statistics.median(ratios):6.3f} {max(ratios)-min(ratios):7.3f} {statistics.median(x[1] for x in a):9.0f} {statistics.median(x[1] for x in b):9.0f}")
            print("   ratios per round", " ".join(f"{r:.3f}" for r in ratios))
PY
echo "raw output in $OUT"
