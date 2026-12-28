set -eu
python scripts/monitor.py "$DR_ROOT/results/telemetry_tune.csv" &
m=$!
trap 'kill "$m" 2>/dev/null || true' EXIT
for model in retfound dino effnet; do
  until [ -f "$DR_ROOT/runs/$model-probe-42/ready.json" ]; do test "$(date +%s)" -lt "$DR_DEADLINE"; sleep 3; done
  python -m dr2 train "$model" --mode last --epochs 3 --batch 32 --workers 6
done
