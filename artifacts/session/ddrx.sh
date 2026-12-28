set -eu
python scripts/monitor.py "$DR_ROOT/results/telemetry_ddr.csv" &
m=$!
trap 'kill "$m" 2>/dev/null || true' EXIT
worker() {
 for spec in "$@"; do
  model=${spec%:*}
  mode=${spec#*:}
  python -m dr2 xai "$model" --mode "$mode" --cohort ddr >"/workspace/ddr-$model-$mode.log" 2>&1 || echo "Failed $spec"
 done
}
worker retfound:probe dino:last effnet:probe &
a=$!
worker e2:probe dino:probe retfound:last effnet:last &
b=$!
wait $a; wait $b
echo DDR_DONE
