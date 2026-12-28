"""Paired case resampling for conditional comparisons against the locked E2 R2 policy."""

from collections import defaultdict

import numpy as np

from .common import budget, read, rows, table
from .risk import prob, scores


def indicators(records, policy):
    z = np.array([[float(r[f"logit_{i}"]) for i in range(5)] for r in records])
    y = np.array([int(r["grade"]) for r in records])
    p = prob(z, policy["T"])
    keep = scores(p, policy["negative_only"]) > policy["cutoff"]
    pos = (y >= 2) & keep
    return np.stack(
        [pos & (p.argmax(1) < 2), pos, ~keep, np.ones(len(y), bool)], 1
    ).astype(float)


def paired(groups, a, b, draws=1000, seed=42):
    """New policy minus E2. Same groups in each draw, different retained denominators."""
    _, ix = np.unique(groups, return_inverse=True)
    n = int(ix.max()) + 1
    counts = np.zeros((n, 8))
    np.add.at(counts, ix, np.hstack([a, b]))
    rng = np.random.default_rng(seed)

    def delta(t):
        with np.errstate(divide="ignore", invalid="ignore"):
            return t[..., :4:2] / t[..., 1:4:2] - t[..., 4::2] / t[..., 5::2]

    point = delta(counts.sum(0))
    out = []
    for start in range(0, draws, 64):
        budget()
        sample = rng.integers(n, size=(min(64, draws - start), n))
        out.append(delta(counts[sample].sum(axis=1)))
    result = {"groups": n, "draws": draws}
    for j, key in enumerate(("miss", "workload")):
        values = np.concatenate(out)[:, j]
        valid = values[np.isfinite(values)]
        result["valid_" + key] = len(valid)
        if len(valid) and np.isfinite(point[j]):
            result["delta_" + key] = point[j]
            result[key + "_low"], result[key + "_high"] = np.quantile(
                valid, [0.025, 0.975]
            )
    return result


def compare(root):
    runs = root / "runs"
    baseline = runs / "e2-probe-42"
    if not (baseline / "policies.json").is_file():
        raise ValueError("Score the historical E2 first")
    ref = next(p for p in read(baseline / "policies.json") if p["policy"] == "R2")
    results = []
    for base in sorted((baseline / "predictions").glob("*_test.csv")):
        old = rows(base)
        b = indicators(old, ref)

        def keys(data):
            return [(r["id"], r["grade"], r["group"]) for r in data]

        for path in sorted(runs.glob("*/predictions/" + base.name)):
            run = path.parents[1]
            records = rows(path)
            if keys(records) != keys(old):
                raise ValueError(f"Unpaired data {path}")
            for p in read(run / "policies.json"):
                if (
                    p["policy"] not in ("R2", "LTT_retained", "CRC_all_ref")
                    or p["cutoff"] is None
                ):
                    continue
                stats = paired([r["group"] for r in records], indicators(records, p), b)
                results.append(
                    dict(
                        run=run.name,
                        cohort=base.stem,
                        policy=p["policy"],
                        reference="e2_R2",
                        **stats,
                    )
                )
    if results:
        table(root / "results/paired.csv", results)


def aggregate_xai(records):
    buckets = defaultdict(list)
    for r in records:
        buckets[r["method"], r["lesion"]].append(r)
    for (method, lesion), group in sorted(buckets.items()):
        row = {
            "method": method,
            "lesion": lesion,
            "n": len(group),
            "empty_maps": sum(r["zero_map"] for r in group),
            "nonempty_masks": sum(r["pixels"] > 0 for r in group),
        }
        for k in (
            "pointing",
            "mass",
            "area_fraction",
            "enrichment",
            "drop",
            "random",
            "rotated",
        ):
            values = [r[k] for r in group if r.get(k) is not None]
            row[k + "_n"] = len(values)
            row[k + "_mean"] = float(np.mean(values)) if values else None
        if row["drop_n"]:
            for control in ("random", "rotated"):
                diff = np.array([r["drop"] - r[control] for r in group if "drop" in r])
                row["vs_" + control] = float(diff.mean())
                row["se_" + control] = (
                    float(diff.std(ddof=1) / np.sqrt(len(diff)))
                    if len(diff) > 1
                    else None
                )
        yield row
