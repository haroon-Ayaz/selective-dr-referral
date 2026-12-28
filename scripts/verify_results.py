"""Read-only audit of the published study. Requires Python 3.11+, no third-party packages."""

import csv
import hashlib
import io
import math
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(BASE))

from dr2.common import read, rows, sha
from dr2.paper1 import FILES

COHORTS = ("mmrdr", "messidor", "aptos", "idrid")
MASKS = {"idrid_masks": 81, "ddr": 757}
METHODS = ("gradcam", "ig", "occlusion")
RUNS = ["e2-probe-42"] + [
    f"{name}-{mode}-42"
    for name in ("dino", "effnet", "retfound")
    for mode in ("probe", "last")
]


def check(condition, context):
    if not condition:
        raise ValueError(f"Verification failed for {context}")


def checksums(path):
    return {name: digest for digest, name in (
        line.split() for line in path.read_text().splitlines()
    )}


def manifests(root):
    """Restore the pod's path prefixes and original CSV dialect in memory."""
    folder = root / "manifests"
    hashes = checksums(folder / "POD_FORM_SHA256SUMS")
    ids = {}
    for cohort in (*COHORTS, *MASKS):
        path = folder / f"{cohort}.csv"
        records = rows(path)
        ids[cohort] = {r["id"] for r in records}
        check(len(ids[cohort]) == len(records), path)
        source = "idrid" if cohort == "idrid_masks" else cohort
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            for key in ("path", "MA", "HE", "EX", "SE", "OD"):
                if record.get(key):
                    record[key] = f"/workspace/dr2/raw/{source}/" + record[key]
            if record.get("processed"):
                record["processed"] = f"/workspace/dr2/cache/{cohort}/" + record["processed"]
            writer.writerow(record)
        check(hashlib.sha256(out.getvalue().encode()).hexdigest() == hashes[path.name], path)
    return hashes, ids


def model_hashes(root):
    weights = root / "weights"
    hashes = checksums(weights / "SHA256SUMS")
    check(len(hashes) == 9, "weight inventory")
    for name, digest in hashes.items():
        check(sha(weights / name) == digest, name)
    for rel, digest in FILES.items():
        if rel.endswith(".csv"):
            check(sha(root / "paper1" / Path(rel).name) == digest, rel)
    models = {"e2-probe-42": FILES["models/e2_effb0_512_ce/best.pt"]}
    for run in RUNS[1:]:
        if "-last-" in run:
            delta = read(weights / run / "delta.json")
            check(delta["verified"] and delta["delta"] == hashes[f"{run}/delta.pt"], run)
            check(hashes[f"{run}/probe.pt"] == hashes[delta["parent"] + "/probe.pt"], run)
            models[run] = delta["model"]
        else:
            models[run] = hashes[f"{run}/probe.pt"]
    return models


def predictions(run, model, hashes):
    config = sha(run / "config.json")
    for name in (*COHORTS, "mmrdr_val"):
        stem = name if name == "mmrdr_val" else name + "_test"
        path = run / "predictions" / f"{stem}.csv"
        expected = dict(config=config, model=model, predictions=sha(path),
                        manifest=hashes[stem.split("_")[0] + ".csv"])
        check(read(path.with_suffix(".json")) == expected, path)
        if name != "mmrdr_val":
            yield name, rows(path)


def replay(records, policy):
    """Independently apply the stored cutoff, reviewing ties."""
    counts = Counter()
    missed = set()
    for r in records:
        logits = [float(r[f"logit_{i}"]) for i in range(5)]
        top = max(logits)
        positive = logits.index(top) >= 2
        referable = int(r["grade"]) >= 2
        confidence = 1 / sum(math.exp((x - top) / policy["T"]) for x in logits)
        keep = (positive and policy["negative_only"]) or confidence > policy["cutoff"]
        counts["n"] += 1
        counts["all_ref"] += referable
        counts["review"] += not keep
        counts["retained"] += keep
        counts["retained_ref"] += keep and referable
        counts["auto_positive"] += keep and positive
        counts["false_positive"] += keep and positive and not referable
        if keep and referable and not positive:
            missed.add(r["id"])
            counts["grade" + r["grade"] + "_missed"] += 1
    counts["missed"] = len(missed)
    return counts, missed


def verify_policy(records, policy, row):
    key = row["run"], row["cohort"], row["policy"]
    for field in ("negative_only", "T", "cutoff"):
        expected = "" if policy[field] is None else str(policy[field])
        check(row[field] == expected, (key, field))
    check(int(row["n"]) == len(records), key)
    if policy["cutoff"] is None:
        check(row["status"] == "no_feasible_cutoff" and not row["missed"], key)
        return None
    check(row["status"] == "evaluated", key)
    counts, misses = replay(records, policy)
    for field in set(counts).union(f"grade{i}_missed" for i in range(5)):
        check(counts[field] == int(row[field]), (key, field))
    for field, numerator, denominator in [
        ("workload", "review", "n"),
        ("miss_per_all_ref", "missed", "all_ref"),
        ("retained_miss", "missed", "retained_ref"),
    ]:
        check(math.isclose(float(row[field]), counts[numerator] / counts[denominator]), (key, field))
    return misses


def verify_maps(run, cohort, ids, digest):
    folder = run / f"xai_{cohort}_32_8"
    check(read(folder / "settings.json")["manifest"] == digest, folder)
    check(len(ids) == MASKS[cohort], cohort)
    expected = Counter((method, key) for method in METHODS for key in ids)
    with (folder / "metrics.csv").open(newline="") as stream:
        found = Counter((r["method"], r["id"]) for r in csv.DictReader(stream)
                        if r["lesion"] == "lesions")
    check(found == expected, folder)
    return len(found)


def verify(root):
    hashes, ids = manifests(root)
    models = model_hashes(root)
    print("Verified 6 manifests, 9 weight files and 4 E2 reference CSVs.")
    table = rows(root / "results/comparison.csv")
    index = {(r["run"], r["cohort"], r["policy"]): r for r in table}
    check(len(index) == len(table) == 245, "unique fixed-policy rows")
    evaluated = maps = 0
    baseline = {}
    for name in RUNS:
        run = root / "runs" / name
        data = dict(predictions(run, models[name], hashes))
        data["mmrdr_no_links"] = [r for r in data["mmrdr"] if r["linked"] == "0"]
        for policy in read(run / "policies.json"):
            for cohort, records in data.items():
                key = name, cohort, policy["policy"]
                misses = verify_policy(records, policy, index.pop(key))
                evaluated += misses is not None
                if name == "e2-probe-42" and cohort == "mmrdr":
                    baseline[policy["policy"]] = misses
        for cohort in MASKS:
            maps += verify_maps(run, cohort, ids[cohort], hashes[cohort + ".csv"])
    check(not index and evaluated == 215, "fixed-policy coverage")
    check(baseline["R2"] == baseline["LTT_retained"] and len(baseline["R2"]) == 16,
          "E2 MMRDR missed image IDs")
    print(f"Verified 35 prediction records, {evaluated} evaluated rows and {len(table)-evaluated} infeasible rows.")
    print(f"Checked {maps:,} image-method pairs across IDRiD and DDR.")
    print("E2 on MMRDR: R2 and LTT missed the same 16 images.")


if __name__ == "__main__":
    verify(BASE / "artifacts")
