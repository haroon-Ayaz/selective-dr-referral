"""Make and verify an exact delta against the specified pretrained encoder plus probe.
Run from the project with python -m scripts.compact NAME. No image data are read.
"""
import argparse
import hashlib
import os
from pathlib import Path

import torch

from dr2.common import dump, guard, read, sha
from dr2.train import restore, save


def state_digest(values):
    h = hashlib.sha256()
    for key in sorted(values):
        x=values[key].detach().cpu().contiguous()
        h.update(str((key,str(x.dtype),tuple(x.shape))).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def reconstruct(root, run):
    payload=torch.load(run/'delta.pt',map_location='cpu',weights_only=True)
    base=root/'runs'/payload['parent']
    if sha(base/'probe.pt') != payload['parent_hash']:
        raise ValueError('Probe changed')
    model,_=restore(root,base,torch.device('cpu'))
    extra=model.load_state_dict(payload['changed'],strict=False).unexpected_keys
    if extra or state_digest(model.state_dict())!=payload['digest']:
        raise ValueError('Reconstruction mismatch')
    return model.eval()


def compact(root,name):
    run=root/'runs'/name
    cfg=read(run/'config.json')
    base=root/'runs'/f"{cfg['name']}-probe-{cfg['seed']}"
    if cfg['mode']!='last' or not (run/'ready.json').is_file():
        raise ValueError('Requires completed last-block tuning')
    model,_=restore(root,base,torch.device('cpu'))
    ref=model.state_dict()
    target=torch.load(run/'tuned.pt',map_location='cpu',weights_only=True)
    if set(target)!=set(ref): raise ValueError('Mismatched model architecture')
    changes={k:t for k,t in target.items() if not torch.equal(t,ref[k])}
    if not changes: raise ValueError('No changed parameters')
    payload={'parent':base.name,'parent_hash':sha(base/'probe.pt'),'digest':state_digest(target),'changed':changes}
    save(run/'delta.pt',payload)
    del model,ref,target
    reconstruct(root,run)
    report={'parent':base.name,'n_changed':len(changes),'state_digest':payload['digest'],
            'model':sha(run/'tuned.pt'),'delta':sha(run/'delta.pt'),'verified':True}
    dump(run/'delta.json',report)
    print(name,report,flush=True)


if __name__=='__main__':
    guard()
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    args=parser.parse_args()
    compact(Path(os.environ.get('DR_ROOT','/workspace/dr2')),args.name)
