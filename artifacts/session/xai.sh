set -eu
for m in retfound dino effnet; do
  until [ -f "/workspace/dr2/runs/$m-probe-42/ready.json" ]; do if [ "$(date +%s)" -gt "$DR_DEADLINE" ]; then exit 124; fi; sleep 3; done
  MODELS=$m bash scripts/pod.sh xai
done
