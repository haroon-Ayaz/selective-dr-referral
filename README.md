# DR Paper 2

Research pipeline for five-grade diabetic retinopathy classification and selective review. Use the existing MMRDR-CFP split to compare graders and referral rules. Evaluate transfer on each external dataset separately. Keep lesion localisation and perturbation evidence separate. This software is for retrospective research.

## Before renting

1. Confirm that the Hugging Face account can read the [official RETFound CFP checkpoint](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP). Create a fresh, read-only token. Save it in [RunPod Secrets](https://docs.runpod.io/pods/templates/secrets) and inject it as the pod variable `HF_TOKEN` using the reference `{{ RUNPOD_SECRET_HF_TOKEN }}`. Never put credentials in this tree, command arguments, or chat. Revoke any previously disclosed token.
2. Arrange authorised access for the external sets below before planning to run them. The MMRDR experiment can proceed independently. Do not accept terms for someone else. Use approved storage and region for the data.
3. Prefer a Python 3.11 or 3.12 Linux PyTorch image with matched CUDA-enabled torch and torchvision, BF16, working GPU drivers for the selected device, and 7z. For a 5090 use a Blackwell-compatible build with CUDA 12.8 or newer. Plan around 100–150 GiB free for all cohorts, caches and intermediate downloads. This is a planning estimate. Check actual storage and network speed. The stage checks for 45 GiB as a minimum for a fresh core run only.
4. Record the pod start time, hourly price and absolute stop time before work. Set a provider stop control if available and keep an independent timer. **The compute cutoff does not stop a pod or billing.** Allow time for results transfer, hash verification and an explicit stop. Stopped storage may remain billable. Avoid termination until results are secured.
5. Decide the model list, seeds, tuning depth, controls, primary endpoint and run order before looking at held-out metrics. The first hour prioritises getting the original split, frozen-feature comparisons and reproducible predictions. Full fine-tuning, all downloads and all XAI runs may take longer.

## Code-only transfer

Run `python3 scripts/pack.py` to rebuild `dr-paper-2-pod.zip`. Its allowlist omits images, weights, environment files, caches, and output. Upload this one ZIP to the pod. The real commands check for a Linux RunPod host. The local test suite uses temporary synthetic fixtures, small random networks and metadata-only construction of the larger models.

```bash
cd /workspace
python -m zipfile -e dr-paper-2-pod.zip .
cd dr-paper-2
export DR_ROOT=/workspace/dr2
# Supply the Unix timestamp recorded when billing started, not the time training starts.
: "${POD_START_EPOCH:?Set the actual pod start time in seconds}"
export DR_DEADLINE=$((POD_START_EPOCH + 50*60))
export MODELS="retfound e2 dino effnet"
# Only include external datasets whose access has been arranged.
export EXTERNAL="aptos messidor idrid"
bash scripts/pod.sh bootstrap
bash scripts/pod.sh stage
```

Bootstrap installs small dependencies into the pod environment, runs offline tests, checks GPU arithmetic, available disk, and checkpoint read permissions. Stage downloads the public [MMRDR archive](https://figshare.com/articles/dataset/MMRDR/29423747) in parallel with weights and pinned [Paper 1 files](https://github.com/Kyojur0/explainable-dr-grading/tree/1784278e47cb16786488a7d45691d263a1044f3c). It verifies archive MD5 values and Paper 1 SHA-256 values, extracts CFP only and checks the split. It verifies the E2 result and runs a small forward pass plus a synthetic CUDA batch benchmark for each model. Review the log and manifest audits **before** starting training. Stage ends here.

```bash
# Only after preflight. Training overlaps external data preparation.
bash scripts/pod.sh pipeline
# XAI is independent and resumable. Start with IDRiD if time permits.
MODELS="retfound e2" bash scripts/pod.sh xai
# Export early and again when finished. This command works after the compute cutoff.
bash scripts/pod.sh export
```

Copy `/workspace/dr2/paper2-results.tar.gz` to approved storage and compare its SHA-256 against the printed hash before stopping the pod. The archive includes settings, stage metrics, per-image predictions, model heads, full tuned weights if applicable, and telemetry. Keep it private. Treat tuned weights and predictions according to the source terms. It excludes original photographs, base checkpoints, raw archives and training optimiser state.

## Acquisition and adapters

| Input | How the pod obtains it | Check before use |
| --- | --- | --- |
| MMRDR | Figshare article 29423747, nine split parts, four concurrent streams with range resume. | 7,625 train, 1,268 calibration, 2,225 test, 50 linked cases excluded separately. |
| APTOS | [Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) with approved credentials in the pod, or authorised ZIPs in `APTOS_URLS`. | Join train.csv id_code to training images. Expect 3,662 labelled examples. Competition test labels are unused. |
| Messidor-2 | [ADCIS](https://www.adcis.net/en/third-party/messidor2/) authorised image ZIP links in `MESSIDOR_URLS`, plus [Google Brain grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) via Kaggle. | Set `MESSIDOR_LABELS_INCLUDED=1` only if messidor_data.csv is supplied. Check ungradable exclusions and 1,744 matched grades. Provide eye-pair groups where available. |
| IDRiD | [Authorised download](https://doi.org/10.21227/H25W98) via `IDRID_URLS` or directly staged archives. | Use original folders A and B separately. Expect 516 graded photographs and 81 segmentation images. OD masks are used where supplied. Folder C coordinate files are outside the current metrics. |
| DDR, optional | [Official dataset](https://github.com/nkicsl/DDR-dataset) segmentation folder staged on the pod, or ordinary ZIPs via `DDR_URLS`. | The original multipart download must be combined/extracted upstream on the pod. Run `python -m dr2 prepare ddr` on the staged folder. Check all mask classes and expected 757 matches. Use `MASKS=ddr bash scripts/pod.sh xai`. |

Each *_URLS value is a JSON array of HTTPS ZIP links supplied through secrets. Login pages and expired signed URLs cannot substitute for an archive. For manual staging use `$DR_ROOT/archives/<cohort>/*.zip` or extracted originals under `$DR_ROOT/raw/<cohort>/` with a `.staged` marker in that folder for the external script. Kaggle needs valid credentials and appropriate competition access. No authorisations are inferred. IDRiD masks use MA, HE, EX, SE and optionally OD suffixes. DDR also accepts mask-type parent folders. Counts are assertions from the plan, subject to verification against the actual release. Investigate mismatches before changing a count.

Preprocessing adapts the original MIT-licensed crop code, square padding, BOX resize, circular mask and 512 px JPEG cache. Cache hashes identify exact processed duplicates. An optional `raw/<cohort>/groups.csv` with columns `id,group` must cover every included stem. Supply stable pseudonymous patient IDs where available. Otherwise the grouping unit is the image with exact duplicates merged. This does not establish patient independence or detect all near duplicates or foundation-model pretraining overlap.

## Run modes and recovery

- `bash scripts/pod.sh train` runs internal training and evaluation only. `external` stages the requested cohorts. `score` reuses completed models and locked predictions. `pipeline` overlaps those first two phases then scores external cohorts and computes paired comparisons. If acquisition fails, completed model work stays on disk. Check `logs/external.log` and retry the failed stage only.
- `e2` replays historical Paper 1 validation and test predictions and loads its original checkpoint for external scoring. `effnet` starts from [ImageNet EfficientNet-B0](https://huggingface.co/timm/efficientnet_b0.ra_in1k). `dino` uses [DINOv2 ViT-B/14](https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m). `retfound` uses MAE ViT-L/16 with mean pooling and the encoder normalisation applied after pooling. The loader requires a complete encoder. If the model repository exposes multiple files set `RET_FILE` to the official CFP file. Loading never enables unrestricted pickle execution.
- New models default to 224 px, fixed 20-epoch linear probes on standardised training embeddings, batch 256, AdamW and cosine decay. E2 stays at 512 px. Report the matched 224 px comparison separately from E2. Fine-tuning uses GPU flips and transposition, fixed epochs, AdamW, gradient clipping and cosine decay. The validation partition is reserved for calibration. There is no early stopping or model selection on the new test results.
- Use the same options when resuming. A completed matching probe can initialise tuning. Fine-tuning saves restart state after each epoch. Interrupted probes restart. A new data release or protocol needs a fresh root. Hash locks protect scored predictions and calibration rules.

```bash
# Optional fixed-depth tuning for a predeclared run, with an explicit training batch.
python -m dr2 train retfound --mode last --batch 32 --epochs 3
python -m dr2 score retfound --mode last --batch 64 --cohorts mmrdr aptos messidor idrid
python -m dr2 xai retfound --mode last --cohort idrid_masks
# For whole-network training use --mode full and a measured smaller batch such as 8.
python -m dr2 compare
```

The wrapper defaults to the smallest forward batch within 5% of peak synthetic throughput. Override with `BATCH` and `WORKERS`. Never use a forward-only estimate as a backward-pass memory budget. Host workers decode to uint8, pinned transfers use a separate CUDA stream, normalisation runs on GPU, and a bounded VRAM cache can hold the training inputs across tuning epochs. CPU preprocessing workers share the host with training. Telemetry CSVs sample GPU compute, memory activity, allocated device memory, power and host CPU every three seconds. Check measured images per second as well. Download, validation and extraction phases may leave GPU compute idle.

## Interpretation

The main endpoint is missed true grade 2+ images divided by retained true grade 2+ images. Always report review fraction, false positives, counts by true grade and the alternative denominator of all referable images. A review flag models deferral only. Five percent is an experimental target.

- R1 and R2 replay the temperature-scaled symmetric rules. R1 targets 20% review. R2 takes the first nominal review fraction up to 50% in 1% steps attaining the empirical validation target. Ties are reviewed. Historical E2 used validation for selection, so its formal control variants are descriptive.
- The negative-only policies keep automatic positives. Compare the empirical negative-only rule with the two risk-control rules to separate policy shape from threshold selection. Neither formal rule fits temperature on its calibration sample.
- [CRC](https://arxiv.org/abs/2208.02814) bounds expected missed cases per **all referable** images under exchangeability for the nested loss. [Learn Then Test](https://arxiv.org/abs/2110.01052) uses one-sided binomial tests with Bonferroni correction across 17 fixed cutoffs for the **retained** denominator. This requires independent observations from the calibration population and a fixed grader. Report infeasible thresholds explicitly. Even with zero misses, 50 and 100 local examples cannot certify this LTT grid. There is no automatic guarantee after dataset shift, with correlated eyes, or for selection across multiple models.
- External fixed policies are evaluated before local recalibration. The latter uses 10 seeded group splits with nested 50, 100 and 250 image budgets where achievable and a common held-out set per repeat. The zero-local-data arm on those same examples is the fair comparator. Overlapping repeats are dependent. Recalibration is exploratory.
- Per-run predictions, review curves, calibration, QWK, AUROC, Wilson intervals and per-grade counts feed `results/comparison.csv` and `results/local.csv`. The optional paired file reports 1,000 matched group bootstrap replicates against E2 R2 with policies held fixed. Report valid draws. These intervals omit fitting uncertainty.
- XAI targets the log odds of grade 2+ with Grad-CAM, 32-step integrated gradients and batched 8×8 occlusion. Masks use the same crop and positive-preserving pooling. Report saliency mass, enrichment over mask area, tied-peak hit fraction and zero maps. The 10% deletion experiment compares a blurred intervention with rotated and random controls. Spatial agreement alone cannot establish causal faithfulness. IDRiD grading and segmentation identifiers are never joined by filename.

## Rechecking the package

With PyTorch, matching torchvision and the listed Python packages installed, run `python -m unittest discover -v`. The tests cover archive safety, adapters, split integrity, CPU parallel equivalence, model plumbing, training, recovery, calibration, threshold failures, attribution and result export. CUDA throughput, remote access, real checkpoint compatibility and external file layouts require the pod preflight.
