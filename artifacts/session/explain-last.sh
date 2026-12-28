set -eu
python scripts/monitor.py "$DR_ROOT/results/telemetry_last_xai.csv" &
m=$!
trap 'kill "$m" 2>/dev/null || true' EXIT
for name in retfound dino effnet; do
  while [ ! -f "$DR_ROOT/runs/$name-last-42/ready.json" ]; do sleep 2; done
  python -m dr2 xai "$name" --mode last --cohort idrid_masks
done
echo XAI_DONE
