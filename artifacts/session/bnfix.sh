set -eu
cd /workspace/dr-paper-2
export RUNPOD_POD_ID=${RUNPOD_POD_ID:-<pod-id>} DR_ROOT=/workspace/dr2 DR_DEADLINE=1798495200 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p /workspace/dr2/diverged
[ -d /workspace/dr2/runs/effnet-last-42 ] && mv /workspace/dr2/runs/effnet-last-42 /workspace/dr2/diverged/effnet-last-42
python scripts/monitor.py /workspace/dr2/results/telemetry_bnfix.csv & m=$!
trap "kill $m 2>/dev/null || true" EXIT
python -m dr2 train effnet --mode last --epochs 3 --batch 32 --workers 6
python -m scripts.compact effnet-last-42
python -m dr2 score effnet --mode last --batch 64 --workers 5 --cohorts mmrdr idrid messidor aptos
python -m dr2 compare
python -m dr2 xai effnet --mode last --cohort idrid_masks
python -m dr2 xai effnet --mode last --cohort ddr
echo BNFIX_DONE
