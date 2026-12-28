set -eu
while [ ! -s /workspace/dr2/manifests/aptos.csv ] || [ ! -f /workspace/dr2/runs/effnet-probe-42/mmrdr_fixed.csv ]; do sleep 2; done
python - <<'PY'
from pathlib import Path
from dr2.common import rows,dump
d=Path('/workspace/dr2')
cohorts=['mmrdr','idrid','aptos','messidor']
digests={n:set(r['digest'] for r in rows(d/'manifests'/f'{n}.csv')) for n in cohorts}
counts={a+'__'+b:len(digests[a]&digests[b]) for i,a in enumerate(cohorts) for b in cohorts[i+1:]}
print(counts); dump(d/'results/overlaps.json',counts)
if any(v for k,v in counts.items() if k.startswith('mmrdr')): raise RuntimeError('MMRDR overlap')
PY
WORKERS=5 EXTERNAL='idrid messidor aptos' bash scripts/pod.sh score
for name in retfound dino effnet; do
 while [ ! -s "/workspace/dr2/runs/$name-last-42/ready.json" ]; do sleep 3; done
 python -m dr2 score "$name" --mode last --batch 64 --workers 5 --cohorts mmrdr idrid messidor aptos
done
python -m dr2 compare
echo SCORE_DONE
