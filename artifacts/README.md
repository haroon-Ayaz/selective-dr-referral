# Study artifacts

Trained parameters, predictions, result tables and provenance records for the run described in the [experiment record](../docs/RUNLOG.md). No photographs, lesion masks or pretrained backbone files are included. Dataset sources and reuse notes are in [data provenance](../DATA.md).

## Runs

| Run name | Backbone | What was trained | Input size |
| --- | --- | --- | --- |
| `e2-probe-42` | EfficientNet-B0, E2 reference checkpoint | Nothing. Historical baseline. `probe` is only part of the folder name. | 512 |
| `retfound-probe-42` | RETFound CFP, ViT-L/16 | Linear head on the frozen backbone | 224 |
| `retfound-last-42` | RETFound CFP, ViT-L/16 | Final block fine-tuned, starting from the probe | 224 |
| `dino-probe-42` | DINOv2 ViT-B/14 | Linear head on the frozen backbone | 224 |
| `dino-last-42` | DINOv2 ViT-B/14 | Final block fine-tuned, starting from the probe | 224 |
| `effnet-probe-42` | ImageNet EfficientNet-B0 | Linear head on the frozen backbone | 224 |
| `effnet-last-42` | ImageNet EfficientNet-B0 | Final block fine-tuned, starting from the probe | 224 |

All use seed 42.

## Folders

| Folder | Contents |
| --- | --- |
| `weights/<run>/` | `probe.pt`, `delta.pt` (the three `-last-` runs), `config.json`, `delta.json`, `policies.json`. `e2-probe-42` has no weight file here. |
| `weights/SHA256SUMS` | Checksums of every `.pt` file. Check with `cd artifacts/weights && shasum -a 256 -c SHA256SUMS`. |
| `runs/<run>/` | Per-run tables, settings, per-image predictions with lock files, and attribution results. |
| `results/` | Tables aggregated over runs, archive checksums, overlap check, benchmarks, platform record. `results/telemetry/` holds GPU and CPU samples. |
| `manifests/` | Cohort audit summaries (`*.json`) and full cohort manifests (`*.csv`). |
| `paper1/` | E2 reference split, validation and test predictions, and the linked-image list. Their SHA-256 values match those pinned in `dr2/paper1.py`. |
| `backbones/` | Repository, revision, file name and SHA-256 of each pretrained backbone. The `path` field is the location on the machine that ran the study. |
| `session/` | Shell and Python scripts and logs from the GPU session, kept as written. `session/logs/` holds the download logs. |

## Which file backs which result

From the repository root, run `python3 scripts/verify_results.py` to check the released files offline. See the [reproduction guide](../docs/REPRODUCING.md) for the scope of these checks.

| Quantity | Aggregate file | Per-run source in `runs/<run>/` |
| --- | --- | --- |
| Fixed-policy results per cohort: missed referable cases, review fraction, false positives, counts by grade, QWK, AUROC, calibration, Wilson intervals | [comparison.csv](results/comparison.csv) | `<cohort>_fixed.csv`, `mmrdr_no_links.csv` (MMRDR test without the linked cases) |
| Local recalibration with 0, 50, 100 and 250 local images over repeated group splits | [local.csv](results/local.csv) | `<cohort>_local.csv` for `aptos`, `idrid`, `messidor` |
| Paired bootstrap differences against the E2 R2 policy | [paired.csv](results/paired.csv) | computed from `predictions/` |
| Review and miss trade-off across cutoffs | none | `<cohort>_curve.csv` |
| Thresholds and temperatures fitted on MMRDR calibration data | none | `policies.json` |
| Per-image logits | none | `predictions/<cohort>_<split>.csv`, with a `.json` lock holding hashes of the manifest, configuration, model and predictions |
| Lesion alignment and deletion tests, IDRiD (81 images) | none | `xai_idrid_masks_32_8/summary.csv`, `metrics.csv`, one JSON per image |
| Lesion alignment and deletion tests, DDR (757 images) | none | `xai_ddr_32_8/summary.csv`, `metrics.csv`, one JSON per image |

Policy names in the tables are `raw`, `temperature`, `R1`, `R2`, `empirical_negative`, `CRC_all_ref` and `LTT_retained`. See [study design](../README.md#study-design) and the [policy implementation](../dr2/risk.py). In `comparison.csv`, 215 rows are `evaluated` and 30 are `no_feasible_cutoff`, all of them R2.

`xai_*` folder names record 32 integrated-gradient steps and an 8x8 occlusion grid. The per-image JSON files hold the same records as `metrics.csv`.

`effnet-last-42` was retrained after a BatchNorm fix (see [experiment record](../docs/RUNLOG.md), "BatchNorm fix"). Its first run let BatchNorm layers in the tuned block use per-batch statistics, and its training loss diverged (3.86, 2.41, 2.11 against 0.505 for the probe). Every file in `runs/effnet-last-42/` and `weights/effnet-last-42/` comes from the retrained run (losses 0.673, 0.622, 0.608), recorded in `session/bnfix.sh` and `session/bnfix.log`. The other six runs are unchanged, byte for byte. The DDR logs from the earlier run (`session/ddrx.log`, `session/ddr-effnet-last.log`) belong to the diverged model and are kept only as a record.

## Reading the fixed-policy table

| Quantity | Column or calculation |
| --- | --- |
| All images and all true grade 2+ images | `n` and `all_ref` |
| Images sent to human review | `review`, with fraction `workload = review / n` |
| Automatic positive referrals | `auto_positive` |
| Automatically cleared negative fraction | `(retained - auto_positive) / n` |
| Misses among all referable images | `miss_per_all_ref = missed / all_ref` |
| Misses among retained referable images | `retained_miss = missed / retained_ref` |
| Wilson interval on the retained rate | `ci_low`, `ci_high` |

Rows with `no_feasible_cutoff` have no operating point. Blank metrics in these rows must be excluded from averages. The [paired bootstrap](results/paired.csv) uses 1,000 group resamples against E2 R2 for differences in retained miss rate and review fraction.

## Manifests

The CSV paths were made relative so that no machine-specific prefix remains.

| Column | Relative to |
| --- | --- |
| `path`, `MA`, `HE`, `EX`, `SE`, `OD` | the cohort raw folder, `raw/<cohort>/` (`raw/idrid/` for `idrid_masks`) |
| `processed` | the cohort cache folder, `cache/<cohort>/` |

`config.json`, the prediction locks and the attribution `settings.json` files record hashes of the manifests as they existed during the run, with paths under `/workspace/dr2`. Those hashes are listed in `manifests/POD_FORM_SHA256SUMS`. Prefixing each path with `/workspace/dr2/raw/<cohort>/` or `/workspace/dr2/cache/<cohort>/` and writing with Python's `csv.DictWriter` reproduces the original bytes. The [offline verifier](../scripts/verify_results.py) does this for all six manifests.

`digest` is the SHA-256 of the processed JPEG and `box` is the crop applied to the original.

## Reloading a model

The weight files are not standalone models.

- `probe.pt` is a dictionary with `head` (linear layer state), `mu` and `sd` (feature standardisation) and `history`. It sits on top of the pretrained backbone listed in `backbones/`.
- `delta.pt` is a dictionary with `parent` (the probe run), `parent_hash` (SHA-256 of that run's `probe.pt`), `digest` (hash of the expected full state) and `changed` (only the tensors that differ from backbone plus probe). `scripts/compact.py` creates it and its `reconstruct` function reloads it.
- The full `tuned.pt` files are not stored. `dr2.train.restore` expects `tuned.pt` for a `-last-` run, so use `reconstruct` for those.

`dr2.train.restore` reads a data root and checks the hashes of the MMRDR manifest and the backbone file. Assemble that root from the repository folder (`work/` is git-ignored).

```python
import csv, json, shutil
from pathlib import Path

art, root = Path("artifacts"), Path("work/reload")
name, mode = "retfound", "last"  # retfound, dino or effnet; probe or last
run, parent = f"{name}-{mode}-42", f"{name}-probe-42"

# 1. MMRDR manifest in the byte form that config.json hashes
with (art / "manifests/mmrdr.csv").open(newline="") as f:
    records = list(csv.DictReader(f))
for r in records:
    r["path"] = "/workspace/dr2/raw/mmrdr/" + r["path"]
    r["processed"] = "/workspace/dr2/cache/mmrdr/" + r["processed"]
(root / "manifests").mkdir(parents=True, exist_ok=True)
with (root / "manifests/mmrdr.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)

# 2. Backbone record that points at your copy of the pretrained file
spec = json.loads((art / f"backbones/{name}.json").read_text())
spec["path"] = str(Path("/path/to") / spec["filename"])  # edit this
(root / "weights").mkdir(exist_ok=True)
(root / f"weights/{name}.json").write_text(json.dumps(spec))

# 3. Run files
for item in {run, parent}:
    d = root / "runs" / item
    d.mkdir(parents=True, exist_ok=True)
    for src in [art / f"runs/{item}/config.json", art / f"runs/{item}/ready.json",
                *(art / f"weights/{item}").glob("*.pt")]:
        shutil.copy(src, d)
```

Then, from the repository root with the packages in `requirements.txt` and matching torch and torchvision:

```python
import torch
from dr2.train import restore
from scripts.compact import reconstruct

if mode == "last":
    model = reconstruct(root, root / "runs" / run)  # verifies parent and state hashes
else:
    model, cfg = restore(root, root / "runs" / run, torch.device("cpu"))
```

Preprocess an image as the study did: `dr2.data.geometry` (crop, pad, 512 px, circular mask), a JPEG save at quality 95 with no chroma subsampling as in `dr2.data.convert`, then `dr2.model.tensor(image, size)` with the input size from the table above. The output is five logits. Apply the temperature and cutoff from `policies.json` as in `dr2/risk.py`.

For E2, place the E2 `best.pt` (URL and SHA-256 in `dr2/paper1.py`) at `<root>/paper1/best.pt`, copy `runs/e2-probe-42/config.json` and `ready.json` into `<root>/runs/e2-probe-42/`, and call `restore`. The E2 temperature in `dr2/paper1.py` applies to temperature scaling, R1 and R2. CRC and LTT use unscaled logits.

## What was checked when this folder was assembled

These checks ran on the stored files, without images or backbones.

- All 35 prediction files match their locks (predictions, configuration, model and manifest hashes).
- The 215 evaluated rows of `comparison.csv` were recomputed from the predictions. `comparison.csv` and `local.csv` match the per-run tables.
- `summary.csv` was reproduced from the per-image attribution JSON for all 7 runs on both mask sets.
- Each `delta.pt` matches the hash in `delta.json` and names the matching `probe.pt` as its parent.
- Each manifest keeps its row count and restores to the original bytes.

The study verified reconstruction on the training host. The standalone reload example above has not been tested with independent copies of the pretrained backbones.
