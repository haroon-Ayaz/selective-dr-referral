"""Canonical manifest builders. Training only ever sees the MMRDR training partition."""

import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from .common import budget, dump, log, rows, sha, table, temp
from .crop import apply_circle_mask, crop_fundus, pad_to_square

EXT = ("aptos", "messidor", "idrid")
EXPECTED = {
    "mmrdr": 11118,
    "aptos": 3662,
    "messidor": 1744,
    "idrid": 516,
    "idrid_masks": 81,
    "ddr": 757,
}
SUFFIX = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def files(d):
    return sorted(
        p
        for p in d.rglob("*")
        if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts
    )


def unique(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError(f"Duplicate key {k}")
        out[k] = v
    return out


def one(paths):
    if len(paths) != 1:
        raise ValueError(f"Expected one file, got {paths[:5]}")
    return paths[0]


def index(paths):
    return unique((p.stem.lower(), p) for p in paths if p.suffix.lower() in SUFFIX)


def grade(raw):
    v = float(raw)
    if v not in range(5):
        raise ValueError(f"Invalid DR grade {raw}")
    return int(v)


def record(path, y, split="test", group="", linked=0):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not re.fullmatch(r"[\w. -]+", path.stem):
        raise ValueError(path)
    return {
        "id": path.stem,
        "path": str(path),
        "grade": grade(y),
        "split": split,
        "group": group or path.stem,
        "linked": linked,
    }


def source(d, ref):
    split = unique((r["image_id"], r["subset"]) for r in rows(ref / "split_v1.csv"))
    linked = {r["image_id"] for r in rows(ref / "test_with_train_copy.csv")}
    labels = one([p for p in d.rglob("FP.csv") if p.parent.name == "MMRDR-CFP"])
    data = []
    for r in rows(labels):
        image = (labels.parent / r["image"]).resolve()
        if r["type"] != "FP" or not image.is_relative_to(labels.parent.resolve()):
            raise ValueError(r)
        key = image.stem
        if (split[key] == "test") != key.startswith("ts"):
            raise ValueError(key)
        data.append(record(image, r["grade"], split[key], linked=int(key in linked)))
    if set(split) != {r["id"] for r in data} or not linked <= set(split):
        raise ValueError("Split mismatch")
    return data


def norm(s):
    return re.sub("[^a-z0-9]", "", str(s).lower())


def part(p, marker):
    return any(marker in norm(s) for s in p.parts)


def external(d, name):
    paths = files(d)
    if name == "idrid":
        subset = [p for p in paths if part(p.parent, "diseasegrading")]
        paths = subset or [
            p for p in paths if not (part(p, "segmentation") or part(p, "localization"))
        ]
        labels = [
            p for p in paths if p.suffix.lower() == ".csv" and "grading" in norm(p.name)
        ]
        if not labels:
            labels = [p for p in paths if p.suffix.lower() == ".csv"]
        cols = ("imagename", "retinopathygrade")
    else:
        filename, cols = {
            "aptos": ("train.csv", ("idcode", "diagnosis")),
            "messidor": ("messidor_data.csv", ("imageid", "adjudicateddrgrade")),
        }[name]
        if name == "aptos" and not any(p.name.lower() == filename for p in paths):
            labels = [one([p for p in paths if p.name.lower() == stem])
                      for stem in ("train_1.csv", "valid.csv", "test.csv")]
        else:
            labels = [one([p for p in paths if p.name.lower() == filename])]
    result = []
    for label in labels:
        prefix = ""
        subset = paths
        if name == "idrid" and len(labels) > 1:
            split = one([key for key in ("training", "testing") if key in norm(label.name)])
            subset = [p for p in paths if part(p.parent, split)]
            prefix = split + "_"
        images = index(subset)
        for raw in rows(label):
            r = {norm(k): str(v).strip() for k, v in raw.items() if k}
            if not any(r.values()):
                continue
            key = Path(r[cols[0]]).stem.lower()
            y = r[cols[1]]
            if name == "messidor" and y.lower() in (
                "",
                "nan",
                "na",
                "none",
                "ungradable",
            ):
                continue
            if key not in images:
                raise ValueError(f"No image for {key} from {label}")
            entry = record(images[key], y, group=r.get("patientid", ""))
            entry["id"] = prefix + entry["id"]
            if not r.get("patientid"):
                entry["group"] = entry["id"]
            result.append(entry)
    if not result:
        raise ValueError("No grading records in " + str(d))
    return result


def masks(d, name):
    # IDRiD segmentation and grading IDs are NOT assumed to represent the same eyes.
    paths = files(d)
    if name == "idrid_masks":
        paths = [p for p in paths if part(p, "segmentation")] or paths
    elif name == "ddr":
        paths = [p for p in paths if part(p, "lesionsegmentation")] or paths
    images = []
    lookup = {}
    for p in paths:
        if p.suffix.lower() not in SUFFIX:
            continue
        stem = p.stem.lower()
        m = re.match(r"(.+)[_-](ma|he|ex|se|od)$", stem)
        if m:
            key, kind = m[1], m[2].upper()
        elif p.parent.name.upper() in ("MA", "HE", "EX", "SE", "OD"):
            key, kind = stem, p.parent.name.upper()
        elif (
            p.suffix.lower() in (".jpg", ".jpeg", ".png")
            and not part(p, "groundtruth")
            and not part(p, "label")
        ):
            images.append(p)
            continue
        else:
            continue
        if kind in lookup.setdefault(key, {}):
            raise ValueError(f"Ambiguous mask {p}")
        lookup[key][kind] = str(p)
    result = []
    for k, p in index(images).items():
        if not set(lookup.get(k, {})) & {"MA", "HE", "SE", "EX"}:
            continue
        result.append(dict(id=p.stem, path=str(p), **lookup[k]))
    if not result:
        raise ValueError("No matched lesion masks")
    return result


def geometry(image):
    cropped, box, _ = crop_fundus(image.convert("RGB"), 10, 0.02, 0.30, 8, 10, 12)
    final = apply_circle_mask(
        pad_to_square(cropped).resize((512, 512), Image.Resampling.BOX)
    )
    return final, box


def convert(job):
    r, d = job
    budget()
    dest = d / (r["id"] + ".jpg")
    with Image.open(r["path"]) as img:
        image, box = geometry(img)
    t = temp(dest)
    image.save(t, format="JPEG", quality=95, subsampling=0)
    t.replace(dest)
    return dict(r, processed=str(dest), digest=sha(dest), box=" ".join(map(str, box)))


def groups(data, d):
    # Optional, trusted two-column patient map. Always join exact duplicate processed images.
    mapping = d / "groups.csv"
    ids = (
        unique((r["id"], r["group"]) for r in rows(mapping)) if mapping.exists() else {}
    )
    if ids and set(ids) != {r["id"] for r in data}:
        raise ValueError("Incomplete group map")
    parent = {}

    def root(k):
        while k != parent.setdefault(k, k):
            k = parent[k]
        return k

    for r in data:
        g = ids.get(r["id"], r["group"])
        if not g:
            raise ValueError("Empty group")
        parent[root("hash:" + r["digest"])] = root("id:" + g)
    for r in data:
        r["group"] = root("hash:" + r["digest"])[3:]


def prepare(root, name, workers=8, strict=True):
    raw = root / "raw" / ("idrid" if name == "idrid_masks" else name)
    manifest = root / "manifests" / f"{name}.csv"
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    if name == "mmrdr":
        data = source(raw, root / "paper1")
    elif name in EXT:
        data = external(raw, name)
    else:
        data = masks(raw, name)
    unique((r["id"].lower(), r) for r in data)
    if strict and len(data) != EXPECTED[name]:
        raise ValueError(
            f"{name}: {len(data)} rows, expected {EXPECTED[name]}. Investigate before use."
        )
    if (
        name == "mmrdr"
        and strict
        and (
            Counter(r["split"] for r in data)
            != {"train": 7625, "val": 1268, "test": 2225}
            or sum(r["linked"] for r in data) != 50
        )
    ):
        raise ValueError("Wrong MMRDR partition")
    audit = {"n": len(data)}
    if name in ("idrid_masks", "ddr"):
        audit["mask_counts"] = {
            m: sum(m in r for r in data) for m in ("MA", "HE", "SE", "EX", "OD")
        }
        if strict and not all(
            audit["mask_counts"][m] for m in ("MA", "HE", "SE", "EX")
        ):
            raise ValueError("Missing lesion class")
    else:
        jobs = [(r, root / "cache" / name) for r in data]
        if workers:
            with ProcessPoolExecutor(min(workers, os.cpu_count() or 1)) as ex:
                data = list(ex.map(convert, jobs, chunksize=8))
        else:
            data = list(map(convert, jobs))
        groups(data, raw)
        audit.update(
            grades=Counter(r["grade"] for r in data),
            splits=Counter(r["split"] for r in data),
            distinct_groups=len({r["group"] for r in data}),
            duplicates=len(data) - len({r["digest"] for r in data}),
        )
        if name == "mmrdr":
            train = {r["digest"] for r in data if r["split"] == "train"}
            if any(r["digest"] in train for r in data if r["split"] == "val"):
                raise ValueError("Train/validation overlap")
        else:
            base = root / "manifests/mmrdr.csv"
            if base.exists():
                seen = {r["digest"] for r in rows(base)}
                if any(r["digest"] in seen for r in data):
                    raise ValueError(f"{name} has exact MMRDR matches")
    data.sort(key=lambda r: r["id"])
    table(manifest, data)
    dump(manifest.with_suffix(".json"), audit)
    log(name, audit)
    return data
