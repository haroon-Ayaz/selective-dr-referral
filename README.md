# Risk-Controlled Referral for Diabetic Retinopathy Screening

[Results](artifacts/results/comparison.csv) · [Study artifacts](artifacts/README.md) · [Data sources](DATA.md) · [Reproduction guide](docs/REPRODUCING.md) · [Run log](docs/RUNLOG.md)

How often does a screening model miss referable diabetic retinopathy when it clears an image without human review? How many images can it clear at that miss rate, and what happens when the same threshold is used on a different dataset?

This repository contains the training code, model heads, fine-tuning updates and image-level predictions for a retrospective study of **seven model configurations across four grading cohorts**. A separate analysis compares three attribution methods with lesion masks on **838 images**.

## What the results show

Two policies applied to the same EfficientNet-B0 baseline (E2) missed **the same 16 images** on the MMRDR test set. One reported a 7.9% miss rate and the other 3.0%. The difference came from which images each policy kept for an automated decision.

| MMRDR test policy | Missed / retained referable | Missed / all referable | Cleared as negative | Sent for review |
| --- | ---: | ---: | ---: | ---: |
| Empirical 5% rule (R2) | 16/203 (7.9%) | 16/643 (2.5%) | 55.2% | 36.0% |
| Learn Then Test (LTT) | 16/526 (3.0%) | 16/643 (2.5%) | 54.3% | 19.1% |

R2 sends uncertain predictions of any grade for review. LTT here sends only uncertain negative predictions for review and refers predicted positives directly. **Cleared** and **reviewed** are shares of all images. The remainder are automatic referrals.

### Transfer across datasets

The table shows E2 with the same thresholds fitted on MMRDR validation images. Each miss rate below uses **all** referable images in that cohort. The paired clearance rates show how much negative screening the model automated.

| Test cohort | Images | CRC misses | CRC cleared | LTT misses | LTT cleared |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMRDR | 2,225 | 50/643 (7.8%) | 62.7% | 16/643 (2.5%) | 54.3% |
| Messidor-2 | 1,744 | 103/457 (22.5%) | 63.6% | 35/457 (7.7%) | 46.1% |
| APTOS 2019 | 3,662 | 39/1,487 (2.6%) | 46.3% | 7/1,487 (0.5%) | 37.1% |
| IDRiD | 516 | 10/323 (3.1%) | 17.6% | 1/323 (0.3%) | 11.8% |

On the preprocessed Messidor-2 dataset, all seven configurations exceeded 5% missed among all referable images under conformal risk control (CRC). Three exceeded 5% among **retained** referable images under LTT. The other four cleared only 0.5–4.4% of images. [Compare all configurations](artifacts/results/comparison.csv).

## Verify the results locally

With Python 3.11 or later, run these commands from a terminal. Verification uses the standard library and the files in this repository. It requires no GPU, credentials, image downloads or model loading.

```bash
git clone https://github.com/haroon-Ayaz/selective-dr-referral.git
cd selective-dr-referral
python3 scripts/verify_results.py
```

The verifier checks the six manifests, nine weight files and 35 prediction files. It replays the fixed-policy counts for 215 evaluated rows, checks the 30 infeasible rows and verifies attribution coverage for both mask sets. It also checks that R2 and LTT missed the same E2 images.

## Study design

- **Grading.** Grades 2–4 are referable. MMRDR-CFP contributed 7,625 training, 1,268 validation and 2,225 test images. The [E2 baseline](https://github.com/Kyojur0/explainable-dr-grading/tree/1784278e47cb16786488a7d45691d263a1044f3c) was trained end to end at 512 px. At 224 px, ImageNet EfficientNet-B0, DINOv2 and RETFound each received a linear probe and a separate final-block fine-tune.
- **Referral.** [CRC](https://arxiv.org/abs/2208.02814) targets expected misses among all referable images. [LTT](https://arxiv.org/abs/2110.01052) tests misses among retained referable images across 17 fixed cutoffs. The [original analysis plan](docs/RUNLOG.md#analysis-plan) specified the retained rate. We also report the all-referable rate and clearance together to compare policies with different denominators.
- **Local recalibration.** [Repeated splits](artifacts/results/local.csv) compare the transferred thresholds with thresholds fitted on 50, 100 or 250 local images. With this LTT grid and error budget, even zero observed misses require at least 114 retained referable calibration images.
- **Attribution.** Grad-CAM, integrated gradients and occlusion are evaluated on IDRiD (81 images) and DDR (757). [Lesion overlap and deletion tests](artifacts/README.md) measure spatial agreement and changes in model scores under perturbation.

## Interpreting the evidence

The 5% target is experimental. These results are for research use only. This is a retrospective image-level analysis with one seed and no clinical outcome data. The data do not establish patient independence. E2 used its validation set for checkpoint selection, so its risk-control results are descriptive. Resolution and training depth also differ across configurations.

Dataset shifts can invalidate calibration assumptions. External cohorts came from mirrors, and Messidor-2 had already been preprocessed. DDR lesion images may overlap MMRDR training data. See [data provenance and restrictions](DATA.md) before reusing any material.

## Repository guide

| Task | Start here |
| --- | --- |
| Inspect scores, cutoffs and per-image results | [Run directory](artifacts/runs/) and [column definitions](artifacts/README.md) |
| Reload a probe or reconstruct a tuned model | [Weight guide](artifacts/README.md#reloading-a-model) |
| Inspect the implementation | [Referral rules](dr2/risk.py), [training](dr2/train.py), [evaluation](dr2/evaluate.py), [attribution](dr2/xai.py) |
| Run tests or repeat the experiments | [Reproduction guide](docs/REPRODUCING.md) and [recorded environment](artifacts/results/platform.json) |

The [MIT licence](LICENSE) covers the project code. Original photographs, lesion masks and pretrained backbones are excluded. Dataset and model terms apply separately.
