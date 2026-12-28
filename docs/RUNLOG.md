# Run log: DR Paper 2, 28 December 2026

An edited copy of the working handoff notes. Connection details and local file locations have been removed. Times are UTC.

## Hardware and budget

- First allocation: one A100 SXM 80 GB, 32 vCPUs and 251 GB host RAM on RunPod Community at $1.39/h. The limit for the run was one hour from 20:09:40. Provider auto-stop was confirmed for 21:07:39, with a compute deadline of 20:59:39.
- Replacement: L40S at $1.09/h under the original time and cost cap. The RTX 5090 had no stock, and an L40S or RTX 6000 Ada fallback was approved.

## Timeline

| Time | Event |
| --- | --- |
| 20:09:40 | Start of the one-hour limit. |
| 20:14:01 | First allocation returned EXITED. Before that, the code upload hash matched, 18/18 offline tests passed on the pod and Hugging Face read permission for the official RETFound CFP file was confirmed. CUDA failed with error 802 on the native driver, including in a direct `cuInit` call. No training ran and no dataset transferred successfully. Zenodo denied requests from that host (403). |
| 20:15 | L40S allocated with the same 21:07:39 stop. |
| 20:19 | Analysis plan locked before any new model test results. |
| 20:28 | Core work complete and verified locally. Optional DDR attribution running. |
| 20:31 onward | Continuation session. |
| about 20:44 | One-hour extension authorised. The provider stop moved from 21:07:39 to 22:07:39 without a restart. |
| by 20:46 | DDR attribution done for the E2, RETFound and DINOv2 probes. |
| 20:46 | A `timeout` wrapper that would have ended the DDR queue at about 21:01:40 was removed, and the queue continued. DINOv2 and RETFound final-block runs were in progress, with both EfficientNet runs still to come. |
| about 21:13 | Expected finish of the DDR queue. |

The notes end while the DDR queue was still running. The stored outputs are described in `../artifacts/README.md`.

## Code versions

- Source archive `dr-paper-2-pod.zip`, first upload: SHA-256 `5b12ceac44e6d05f6a9cf48afc6225f1fa1e53bf9f02c33d9a43fbb7c1357221`. Local tests passed 18/18.
- Updated source for the L40S: SHA-256 `c34608fb92af13e87b213610870ff3b1024d82830e319ce1b3f547118b465a19`. It includes model and configuration hashes in the prediction locks. Local tests passed 18/18 again.
- Replay of the historical E2 R2 policy from saved predictions confirmed 802 reviews and 16/203 retained referable misses.

## Priorities

Fixed 224-pixel linear probes, E2 replay and zero-shot IDRiD came first. Messidor-2 and APTOS were to be attempted only with available access. No tuning against held-out scores. Uncertainty about shift was to be kept explicit. DDR and additional tuning were lower priority. Comparative analysis, external evaluation, attribution and results verification followed training.

## Analysis plan, locked 20:19

All four model adapters had run forward.

- Main comparison: frozen RETFound, DINOv2 and EfficientNet probes at 224 pixels, seed 42, against the existing E2 protocol at 512 pixels.
- Secondary matching experiment if time permitted: the final block of all three new models, 3 epochs, batch of 32 examples, seed 42.
- All schedules fixed.
- Primary outcome: retained referable miss rate, with workload and severity, reported separately by cohort.
- LTT may fail to select any threshold. CRC controls a different denominator. No winning threshold is picked from test data.
- Historical MMRDR and external cohorts are retrospective. No clinical inference and no unconditional guarantee under hospital shift.

## Dataset sources

- IDRiD: the `MahsaTorki/IDRiD_Dataset` mirror on Hugging Face, after a 403 from Zenodo. Both the grading and mask archives matched the checksums of Zenodo record 17219542.
- Messidor-2: a preprocessed Kaggle mirror with separate Google Brain labels. Exploratory. The Google Brain `messidor_data.csv` takes priority over the image mirror's CSV.
- APTOS 2019: the public `MahsaTorki/APTOS-2019_dataset` mirror, because Kaggle required authentication. Exploratory. The `train_1.csv`, `valid.csv` and `test.csv` folds of the 3,662 labelled images were combined after checking unique IDs and image matches.
- MMRDR: the archive begins at `MMRDR-CFP/`.
- DDR: https://github.com/ress4859/DDR_dataset_lesion_segmentation_detection at commit `627f219d7a6629dbff53e880935257fc7eb3dd20`.

IDRiD labels need separate train and test prefixes because identifiers restart. External archive hashes are in `../artifacts/results/`. Exact processed-image overlaps between cohorts were zero. Patient-level independence is not assumed. Provenance is to be documented and terms verified before publication. Images and credentials are never to be redistributed.

## Results at 20:28

- All seven configurations completed all four grading cohorts and the 81 IDRiD mask images.
- 35 prediction checksums verified, 215 feasible policy rows recomputed and 1,701 attribution method and image pairs checked. The remaining policy rows were explicitly infeasible.
- Compact checkpoint deltas reconstructed exactly on the pod.
- Only aggregated outputs, predictions, parameters and code were copied off the pod. Raw data stayed on it.
- The RETFound probe with LTT missed 6/500 with 850/2225 flagged on MMRDR. On the preprocessed Messidor-2 mirror it missed 20/211 and flagged 1234/1744.

## Caveats

- No blanket 5% miss-rate claim holds across cohorts.
- Check the number of automatic negatives before interpreting any result with zero misses.
- Messidor-2 and APTOS results come from mirrors and are exploratory.
- Grade counts and policy details are in `../artifacts/results/comparison.csv`.

## BatchNorm fix, 21:22–21:30 UTC

An independent audit found that `effnet-last-42` had diverged. Its training loss was 3.86, 2.41 and 2.11 over the three tuning epochs, against 0.505 at the end of its probe, and its zero-miss rows came from sending nearly every image for review.

- Cause: in `last` mode, `blocks[-1].train()` put that block's BatchNorm layers into training mode. They then normalised each augmented batch with its own statistics and updated their running statistics, while the probe head and its feature normalisation (`mu`/`sd`) had been fitted on eval-mode features.
- Fix: `dr2/train.py::train_mode` keeps every encoder BatchNorm layer in eval mode during tuning. Their affine parameters still train. RETFound and DINOv2 use LayerNorm and were unaffected; their runs are byte-identical.
- Test: `tests/test_parallel.py::BatchNormTuning`. It fails on the old behaviour and passes on the fix. 23/23 tests passed on the pod, including the real EfficientNet case.
- Retrain: `session/bnfix.sh` trained, compacted, scored, compared and explained `effnet-last-42` again. Training losses were 0.673, 0.622 and 0.608. The delta reconstructed exactly. The diverged run was set aside on the pod and is not used.
- Verification: comparison, curve, local, paired and explainability tables recomputed independently with 0 mismatches. 35/35 prediction locks match. Thresholds reproduce from MMRDR validation data. Only `effnet-last-42` rows changed.
