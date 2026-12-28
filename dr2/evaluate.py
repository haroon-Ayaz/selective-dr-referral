"""Keep calibration, untouched external scoring, and local adaptation separate."""

import numpy as np

from .common import budget, dump, log, read, rows, sha, table
from .paper1 import FILES, TEMPERATURE
from .risk import curve, evaluate, fit, local_split
from .train import dataset, forward, restore


def unpack(records):
    z = np.array(
        [[float(r[f"logit_{i}"]) for i in range(5)] for r in records], dtype=np.float64
    )
    y = np.array([int(r["grade"]) for r in records])
    return z, y


def predict(root, run, model, cfg, cohort, split, batch, workers, device):
    data = dataset(root, cohort, split)
    out = run / "predictions" / f"{cohort}_{split}.csv"
    manifest = sha(root / "manifests" / f"{cohort}.csv")
    lock = out.with_suffix(".json")
    identity = {
        "manifest": manifest,
        "config": sha(run / "config.json"),
        "model": cfg["artifact_sha256"],
    }
    if lock.exists():
        if read(lock) != {**identity, "predictions": sha(out)}:
            raise ValueError("Locked inputs or outputs changed")
        return rows(out)
    if cfg["name"] == "e2" and cohort == "mmrdr":
        old = root / "paper1" / f"{split}.csv"
        if sha(old) != FILES[f"results/predictions/e2_effb0_512_ce/{split}.csv"]:
            raise ValueError("E2 predictions checksum")
        by_id = {r["image_id"]: r for r in rows(old)}
        if len(by_id) != len(data) or any(
            by_id[r["id"]]["true_grade"] != r["grade"] for r in data
        ):
            raise ValueError("Labels do not match the E2 baseline")
        z = [[float(by_id[r["id"]][f"logit_{i}"]) for i in range(5)] for r in data]
    else:
        z = forward(model, data, cfg["size"], batch, workers, device).numpy()
    result = [
        dict(
            id=r["id"],
            group=r["group"],
            grade=r["grade"],
            linked=r["linked"],
            **{f"logit_{j}": float(v) for j, v in enumerate(vec)},
        )
        for r, vec in zip(data, z, strict=True)
    ]
    table(out, result)
    dump(lock, {**identity, "predictions": sha(out)})
    return result


def adapted(records, frozen, repeats):
    z, y = unpack(records)
    for seed in range(repeats):
        budget()
        subsets, held = local_split([r["group"] for r in records], seed)
        if not subsets:
            continue
        for n, policies in [(0, frozen)] + [
            (n, fit(z[ix], y[ix])) for n, ix in subsets.items()
        ]:
            for row in evaluate(z[held], y[held], policies):
                yield dict(repeat=seed, calibration_images=n, **row)


def score(root, run, cohorts, device, batch=64, workers=6, repeats=10):
    model, cfg = restore(root, run, device)
    if cfg["name"] == "e2":
        cfg["artifact_sha256"] = FILES["models/e2_effb0_512_ce/best.pt"]
    else:
        cfg["artifact_sha256"] = sha(
            run / ("probe.pt" if cfg["mode"] == "probe" else "tuned.pt")
        )

    def get(c, s):
        return predict(root, run, model, cfg, c, s, batch, workers, device)

    val = get("mmrdr", "val")
    policies = fit(*unpack(val), t=TEMPERATURE if cfg["name"] == "e2" else None)
    path = run / "policies.json"
    if path.exists() and read(path) != policies:
        raise ValueError("Policy change after lock")
    dump(path, policies)
    for cohort in cohorts:
        records = get(cohort, "test")
        z, y = unpack(records)
        stats = list(evaluate(z, y, policies))
        if cohort == "mmrdr":
            if cfg["name"] == "e2":
                r = next(x for x in stats if x["policy"] == "R2")
                if (r.get("review"), r.get("missed"), r.get("retained_ref")) != (
                    802,
                    16,
                    203,
                ):
                    raise ValueError("Historical E2 R2 failed to reproduce")
            ix = np.array([int(r["linked"]) == 0 for r in records])
            table(run / "mmrdr_no_links.csv", list(evaluate(z[ix], y[ix], policies)))
        table(run / f"{cohort}_fixed.csv", stats)
        table(run / f"{cohort}_curve.csv", list(curve(z, y)))
        log(
            run.name,
            cohort,
            [(r["policy"], r.get("missed"), r.get("retained_ref")) for r in stats],
        )
        if cohort != "mmrdr" and repeats:
            local = list(adapted(records, policies, repeats))
            if local:
                table(run / f"{cohort}_local.csv", local)


def summary(root):
    fixed = []
    local = []
    for path in sorted((root / "runs").glob("*/*.csv")):
        if path.name.endswith(("_fixed.csv", "_no_links.csv", "_local.csv")):
            out = local if path.name.endswith("_local.csv") else fixed
            out.extend(
                dict(
                    run=path.parent.name,
                    cohort=path.stem.removesuffix("_fixed").removesuffix("_local"),
                    **r,
                )
                for r in rows(path)
            )
    if fixed:
        table(root / "results/comparison.csv", fixed)
    if local:
        table(root / "results/local.csv", local)
    if not fixed:
        raise ValueError("No scored runs")
