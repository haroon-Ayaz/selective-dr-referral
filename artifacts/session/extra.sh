set -eu
for name in retfound dino effnet; do
  while [ ! -f "$DR_ROOT/runs/$name-last-42/ready.json" ]; do sleep 2; done
  python -m scripts.compact "$name-last-42"
done
echo DELTAS_DONE
