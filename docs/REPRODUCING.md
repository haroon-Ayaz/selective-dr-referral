# Reproducing the referral study

## Verify the stored results

From the repository root, run `python3 scripts/verify_results.py` with Python 3.11 or later. It reads [artifacts](../artifacts/README.md) in place. It compares the prediction files and model references with the recorded hashes, reconstructs the original manifest paths in memory, and applies the stored cutoffs to the saved logits. It checks the image IDs covered by each attribution method. It does not retrain models, refit cutoffs or generate new explanations.

## Run the tests

Use Python 3.11 or 3.12 in an isolated environment with a matching pair of PyTorch and torchvision builds. The [recorded environment](../artifacts/results/platform.json) identifies the GPU builds used for training. For local CPU tests, from the repository root run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision -r requirements.txt
python -m unittest discover -v
```

The tests use synthetic data, small networks and model construction without pretrained checkpoint downloads. Only the full experiment needs the original data.

## Repeat the GPU experiments

Training, acquisition and full evaluation are guarded for Linux RunPod hosts. The recorded run used one NVIDIA L40S. Use a CUDA-enabled PyTorch image with BF16 support, matching torchvision, Python 3.11 or 3.12 and 7-Zip. The preflight requires 45 GiB free for a fresh core run. Allow additional space for external archives, caches and checkpoints.

For RETFound, arrange access to the [CFP checkpoint](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP) and supply a read-only `HF_TOKEN` through the host's secret manager. Keep credentials out of the checkout. The downloader records the revision it resolves. Compare these records with the [study revisions and archive hashes](../DATA.md) before interpreting a new run as a replication.

### Prepare the host

From the local repository root, `python3 scripts/pack.py` builds a source-only archive named `selective-dr-referral-pod.zip`. Transfer it to `/workspace` on the host. Alternatively, use a fresh checkout and skip extraction.

```bash
cd /workspace
python -m zipfile -e selective-dr-referral-pod.zip .
cd selective-dr-referral
export DR_ROOT=/workspace/dr2
export MODELS="retfound e2 dino effnet"
# Set DR_DEADLINE to an absolute Unix timestamp in seconds before continuing.
: "${DR_DEADLINE:?Set the compute cutoff and leave time to export results}"
export DR_DEADLINE
# Leave empty for MMRDR only. Enable external cohorts after arranging access.
export EXTERNAL="aptos messidor idrid"
bash scripts/pod.sh bootstrap
bash scripts/pod.sh stage
```

Bootstrap installs the supplementary dependencies and checks GPU arithmetic, storage and model access. Stage retrieves the MMRDR archive, E2 reference files and backbones in parallel, verifies file hashes, prepares the split and benchmarks forward passes. It checks E2 against 802 reviews and 16 misses among 203 retained referable images. Review the logs and manifests before training.

The deadline limits computation. It does **not** stop a host or its billing. Set a separate provider stop control and allow time for verification and export.

### Supply external data

Use data you are authorised to process. [DATA.md](../DATA.md) records the exact sources used for the stored predictions. The adapters also support other releases, which can produce different results. For each cohort choose one input method.

- Place ZIPs under `$DR_ROOT/archives/<cohort>/`.
- Provide a JSON array of direct HTTPS ZIP URLs in the corresponding secret, such as `IDRID_URLS`.
- Extract files to `$DR_ROOT/raw/<cohort>/` and create a `.staged` marker there to skip fetching in the external wrapper.

| Cohort | Adapter inputs | Checks |
| --- | --- | --- |
| MMRDR | Stage fetches the nine [Figshare parts](https://figshare.com/articles/dataset/MMRDR/29423747) and the [pinned E2 split](../dr2/paper1.py). | 11,118 images. A sensitivity analysis excludes 50 linked test images. |
| APTOS | `APTOS_URLS`, staged files or authorised [Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) access. | 3,662 labelled images. The stored run combined three labelled mirror folds. |
| Messidor-2 | `MESSIDOR_URLS` or staged images and the [adjudicated grades](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades). Set `MESSIDOR_LABELS_INCLUDED=1` when the supplied archives include the grades. | 1,744 graded images. The adapter otherwise requests labels via Kaggle. |
| IDRiD | `IDRID_URLS` or staged segmentation and grading folders A and B. | 516 graded images and 81 segmentation images. The two ID spaces are separate. |
| DDR | `DDR_URLS` or staged lesion segmentation files. Combine multipart archives before use. | 757 mask sets. Prepare separately from grading cohorts. |

Where available, supply `raw/<cohort>/groups.csv` with columns `id,group` covering all included stems. Without patient IDs, the grouping unit is the image with exact processed duplicates merged. The cache uses a fundus crop, square padding, BOX resizing, a circular mask and 512 px JPEGs.

### Train and evaluate

```bash
# Fit the three probes and replay E2 while preparing external cohorts.
bash scripts/pod.sh pipeline

# Reproduce the three additional final-block configurations.
for model in retfound dino effnet; do
  python -m dr2 train "$model" --mode last --batch 32 --epochs 3 --workers 6
  python -m dr2 score "$model" --mode last --batch 32 --cohorts mmrdr $EXTERNAL
  python -m scripts.compact "$model-last-42"
done
python -m dr2 compare
```

The loop assumes all three probes are available. Training uses seed 42, 20 probe epochs, AdamW and cosine decay. The last-block runs initialise from their probes and keep BatchNorm statistics fixed. Full-network tuning is outside the reported comparison.

The wrapper uses the smallest inference batch within 5% of peak measured synthetic throughput. Override it with `BATCH` and `WORKERS`. Choose a separate training batch for fine-tuning. The host records compute and memory activity under `$DR_ROOT/results/`.

If external staging fails, inspect `$DR_ROOT/logs/external.log`. The wrapper accepts `train`, `external` and `score` separately. Resume with the same settings and data root. Fine-tuning saves state after each epoch. Use a fresh root for changed inputs or settings.

### Attribution and export

Run the following after preparing IDRiD and the classified cohorts. If DDR is already extracted in `$DR_ROOT/raw/ddr/`, skip its fetch step.

```bash
python -m dr2 fetch ddr
python -m dr2 prepare ddr
for masks in idrid_masks ddr; do
  MASKS="$masks" bash scripts/pod.sh xai
  for model in retfound dino effnet; do
    python -m dr2 xai "$model" --mode last --cohort "$masks"
  done
done
bash scripts/pod.sh export
```

Attribution uses the grade 2+ logit margin, 32 integrated-gradient steps and an 8 × 8 occlusion grid. The deletion test replaces the most attributed 10% of the field of view with blurred pixels and compares the result with random and rotated controls.

The export command writes `$DR_ROOT/selective-dr-referral-results.tar.gz` and prints its SHA-256. Verify the transfer before stopping the host. The export contains run outputs and trained parameters, including full tuned weights unless compacted. It omits raw images, pretrained checkpoints and manifest CSVs. The [public artifact layout](../artifacts/README.md) additionally includes portable manifests and separates weights from run records.
