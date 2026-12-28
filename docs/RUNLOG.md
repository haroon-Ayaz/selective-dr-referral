# Experiment record

The study ran on 28 December 2026. Times are UTC. The [platform record](../artifacts/results/platform.json) identifies the Python, PyTorch, CUDA and package versions. The [data record](../DATA.md) lists archive checksums and model revisions.

## Execution

| Time | Event |
| --- | --- |
| 20:14 | The initial A100 host failed CUDA initialisation with error 802. No training completed on that host. |
| 20:15 | Training environment moved to one NVIDIA L40S. |
| 20:19 | The analysis plan was recorded before inspecting the new model test results. |
| 20:28 | All seven configurations had predictions for the four grading cohorts and attribution results for 81 IDRiD images. |
| 20:46 onward | DDR attribution continued across the seven configurations. The stored results cover 757 images per configuration. |
| 21:22–21:30 | The final-block EfficientNet run was repeated after correcting BatchNorm behaviour. The published tables use the corrected run. |

The original and replacement source uploads had SHA-256 digests `5b12ceac44e6d05f6a9cf48afc6225f1fa1e53bf9f02c33d9a43fbb7c1357221` and `c34608fb92af13e87b213610870ff3b1024d82830e319ce1b3f547118b465a19`, respectively. The latter added model and configuration hashes to the prediction records. Both uploads preceded the BatchNorm correction.

## Analysis plan

The main comparison used frozen RETFound, DINOv2 and EfficientNet probes at 224 px against the existing E2 protocol at 512 px. All runs used seed 42. The secondary comparison trained the final block of each 224 px model for three epochs with a batch size of 32. The training schedules were fixed in advance.

The prespecified outcome was the miss rate among retained referable images, reported by cohort alongside review workload and the severity of missed cases. LTT could return no feasible threshold. CRC used all referable images as its denominator. No fixed-policy threshold was selected on test labels. The analysis was retrospective and did not assume that a guarantee transferred between cohorts.

## Reporting the two denominators

The original endpoint above is preserved in `retained_miss`. In the subsequent cross-policy analysis, we also compare `miss_per_all_ref` and the proportion cleared automatically. This keeps the denominator fixed within each cohort. E2 R2 and LTT both missed the same 16 MMRDR test images. R2 retained 203 referable images and LTT retained 526, out of 643 overall.

The [artifact guide](../artifacts/README.md) maps the stored results to their source files. [Session logs](../artifacts/session/) preserve historical commands and may refer to superseded outputs or machine-specific paths.

## BatchNorm fix

An independent audit found that `effnet-last-42` had diverged. Its training loss was 3.86, 2.41 and 2.11 over the three tuning epochs, against 0.505 at the end of its probe, and its zero-miss rows came from sending nearly every image for review.

- in `last` mode, `blocks[-1].train()` put that block's BatchNorm layers into training mode. They then normalised each augmented batch with its own statistics and updated their running statistics, while the probe head and its feature normalisation (`mu`/`sd`) had been fitted on eval-mode features.
- `dr2/train.py::train_mode` keeps every encoder BatchNorm layer in eval mode during tuning. Their affine parameters still train. RETFound and DINOv2 use LayerNorm and were unaffected. Their runs are byte-identical.
- `tests/test_parallel.py::BatchNormTuning`. It fails on the old behaviour and passes on the fix. 23/23 tests passed on the pod, including the real EfficientNet case.
- The [correction script](../artifacts/session/bnfix.sh) trained, compacted, scored, compared and explained `effnet-last-42` again. Training losses were 0.673, 0.622 and 0.608. The delta reconstructed exactly. The reported results exclude the diverged run.
- Independent recomputation of comparison, curve, local, paired and explainability tables found no mismatches. 35/35 prediction locks match. Thresholds reproduce from MMRDR validation data. Only `effnet-last-42` rows changed.
