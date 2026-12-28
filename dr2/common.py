"""Small, auditable I/O. No downloads or training at import time."""

import csv
import hashlib
import json
import os
import time
from pathlib import Path


def sha(path, algorithm="sha256"):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def temp(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    return path.with_name(path.name + ".part")


def dump(path, obj):
    t = temp(path)
    t.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )
    t.replace(path)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(path, records):
    if not records:
        raise ValueError(f"Empty table: {path}")
    t = temp(path)
    with t.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r))
        )
        writer.writeheader()
        writer.writerows(records)
    t.replace(path)


def guard():
    import sys

    if sys.platform != "linux" or not os.getenv("RUNPOD_POD_ID"):
        raise SystemExit(
            "Real runs and downloads are RunPod-only. Use python -m unittest locally."
        )


def budget():
    if time.time() >= float(os.getenv("DR_DEADLINE", "inf")):
        raise TimeoutError(
            "Compute deadline reached. Finished stages are on disk. This does not stop billing."
        )


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)
