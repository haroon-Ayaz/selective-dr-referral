"""Package completed metrics, predictions, experiment settings and trained parameters."""

import hashlib
import json
import os
import tarfile
from pathlib import Path


def export(root):
    dest = root / "selective-dr-referral-results.tar.gz"
    tmp = dest.with_suffix(".part")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as out:
        for folder in ["results", "runs", "manifests", "weights"]:
            for p in sorted((root / folder).rglob("*")):
                if not p.is_file() or p.is_symlink():
                    continue
                if p.suffix not in (".json", ".csv") and p.name not in (
                    "probe.pt",
                    "delta.pt",
                    "tuned.pt",
                ):
                    continue
                if folder == "manifests" and p.suffix == ".csv":
                    continue
                if p.name in ("delta.pt","tuned.pt") and (p.parent / 'delta.json').is_file():
                    check=json.loads((p.parent/'delta.json').read_text())
                    with p.open('rb') as reader:
                        actual=hashlib.file_digest(reader,'sha256').hexdigest()
                    key='model' if p.name=='tuned.pt' else 'delta'
                    if not check['verified'] or check[key]!=actual:
                        raise ValueError('Model or delta changed')
                    if p.name=='tuned.pt': continue
                out.add(p, arcname=p.relative_to(root))
    tmp.replace(dest)
    with dest.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(dest, digest)
    return dest


if __name__ == "__main__":
    export(Path(os.environ["DR_ROOT"]))
