"""Offline verification of exported results. Requires only standard Python."""
import csv, json, hashlib, math, tarfile, io
from pathlib import Path

base=Path('results')
root=base/'check'
def rows(p):
    with p.open() as fh: return list(csv.DictReader(fh))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(b,msg):
    if not b: raise ValueError(msg)
data=rows(root/'results/comparison.csv')
cache={}
for run in (root/'runs').iterdir():
    for p in (run/'predictions').glob('*.csv'):
        lock=json.loads(p.with_suffix('.json').read_text())
        check(sha(p)==lock['predictions'] and sha(run/'config.json')==lock['config'],p)
        cache[run.name,p.stem]=rows(p)
check(len(cache)==35,'Need 35 prediction files')
check(len(data)==245,'Expected 245 comparison records')
tested=0
for r in data:
    if r['status']!='evaluated': continue
    subset=r['cohort']
    cases=cache[r['run'],subset.replace('_no_links','')+'_test']
    totals=[0]*6
    for x in cases:
        if subset.endswith('_no_links') and int(x['linked']):continue
        z=[float(x['logit_'+str(i)]) for i in range(5)]
        g=z.index(max(z)); y=int(x['grade'])
        c=1/sum(math.exp((v-max(z))/float(r['T'])) for v in z)
        keep=(g>=2 and r['negative_only']=='True') or c>float(r['cutoff'])
        miss=keep and y>=2 and g<2
        for i,value in enumerate([1,not keep,keep and y>=2,miss,miss and y==4,keep and g>=2]): totals[i]+=value
    expected=[int(r[k]) for k in ['n','review','retained_ref','missed','grade4_missed','auto_positive']]
    check(totals==expected,(r['run'],subset,r['policy'],totals,expected))
    tested+=1
for run in (root/'runs').iterdir():
    m=rows(run/'xai_idrid_masks_32_8/metrics.csv')
    for method in ('gradcam','ig','occlusion'):
        check(len({x['id'] for x in m if x['method']==method and x['lesion']=='lesions'})==81,run)
out=base/'DR-Paper-2-results.tar.gz'
temp=out.with_suffix('.part')
with tarfile.open(base/'interim.tar.gz') as old, tarfile.open(temp,'w:gz',compresslevel=1) as new:
    for member in old:
        if member.name.endswith('.pt'):
            b=old.extractfile(member).read()
            run=root/Path(member.name).parent
            if member.name.endswith('/delta.pt'):
                check(hashlib.sha256(b).hexdigest()==json.loads((run/'delta.json').read_text())['delta'],member.name)
            new.addfile(member,io.BytesIO(b))
    for p in root.rglob('*'):
        if not p.is_file() or p.suffix not in ('.csv','.json'):continue
        if 'xai_ddr' in str(p) and not (p.parent/'summary.csv').is_file(): continue
        new.add(p,arcname=p.relative_to(root))
temp.replace(out)
print('35 prediction checksums,',tested,'policy rows verified, 7 x 81 x 3 IDRiD maps, archive SHA256',sha(out))
