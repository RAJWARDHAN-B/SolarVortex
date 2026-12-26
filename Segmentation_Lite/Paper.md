# Segmentation Lite Paper

Working document. Exploratory baselines, the fixed five-fold comparison,
the controlled module-overlap experiment, and the within-dataset source
holdouts are recorded below. Independent dataset validation remains pending.
The separate [ICIP draft](ICIP_Draft.md) is the manuscript for supervisor review.

## Abstract

## Introduction

### Proposed contributions

These are hypotheses, not results. The reasoning and experiment order are in the
[roadmap](../RESEARCH_AND_PUBLISHING_ROADMAP.md#revised-direction-december-2026), and the
venue plan is in [PUBLICATION_TARGETS.md](../PUBLICATION_TARGETS.md).

1. Measure how module leakage and unseen image sources affect EL defect segmentation.
2. Show how thin and misaligned crack labels distort scores, and evaluate with a small
   edge tolerance as well as strictly.
3. Train a compact student with help from a larger teacher and unlabelled EL cells, using
   crack labels that tolerate small edge errors, to recover missed cracks.
4. Report accuracy, speed and memory on this dataset and on MSPS.

### Related Work

Notes for the final text; read each paper in full before citing its results.

- **Dataset and supervised baselines:** Pratt et al. 2023,
  [benchmark paper](https://www.sciencedirect.com/science/article/pii/S2772941923000017).
- **Pretraining and semi-supervised learning on related data:** Torpey et al. 2024,
  [arXiv:2402.17611](https://arxiv.org/abs/2402.17611).
- **Closest method:** PV-S3 2025, mean-teacher semi-supervised EL segmentation,
  [arXiv:2404.13693](https://arxiv.org/abs/2404.13693).
- **Overlapping cracks and busbars:** MultiSolSegment 2026,
  [arXiv:2603.13337](https://arxiv.org/abs/2603.13337).
- **MSPS dataset and lightweight model:** DACN and DACN-Lite 2026,
  [dataset page](https://github.com/wch313/MSPS-Dataset).
- **Semi-supervised thin structures:** SemiCurv 2022,
  [arXiv:2205.08706](https://arxiv.org/abs/2205.08706).
- **Training on centre lines:** Skeleton Recall Loss 2024,
  [arXiv:2404.03010](https://arxiv.org/abs/2404.03010).
- **Label errors in thin crack detection:**
  [IEEE conference paper 10208334](https://ieeexplore.ieee.org/document/10208334).
- **Distillation for solar-cell classification:**
  [dual-teacher distillation, 2026](https://www.sciencedirect.com/science/article/pii/S0038092X2600811X).

## Dataset

### Dataset Details

**Primary dataset:** BenchmarkELimages, `dataset_20221008`; cell-level EL images
and indexed pixel masks. The local dataset audit found 695 original cells across
the grouped train, validation and test splits.

### Dataset Link and Source

[BenchmarkELimages repository](https://github.com/TheMakiran/BenchmarkELimages).
See the dataset repository for provenance and citation information.

### Labels and Class Grouping

The initial protocol trains on 29 native labels and evaluates both native labels
and the derived EL-10 groups. EL-10 contains four non-defect and six defect
groups; the latter are crack, inactive, gridline, corrosion, surface anomaly and
edge dark. Derived predictions sum native-class probabilities before argmax.
Ground-truth measurement artifacts are ignored for EL-10 evaluation.

### Data Splits and Class Distribution

**Local audit:** module-grouped split, seed 42. No overlap was found between
source-module identifiers.

| Split | Original cells | Samples including augmentations | Modules |
|---|---:|---:|---:|
| Train | 549 | 1,863 | 363 |
| Validation | 74 | 74 | 45 |
| Test | 72 | 72 | 45 |

Training has no native `belt_mark` pixels; test has no corrosion pixels. The
test split therefore cannot measure corrosion recall. Check whether the test
set has previously influenced model or protocol choices before treating it as
an untouched final test. No saved run in this checkout contains a test-set
evaluation; notebooks and unsaved runs were not checked. The three server-run audits match the prior audit's
train, validation and test content hashes and report no module overlap.

**Correction (2026-12-25):** that check compares filename numbers, which do not always
identify a physical module. See
[hidden module overlap](#hidden-module-overlap-and-five-folds). Up to 7 of 74 validation
cells and 20 of 72 test cells in this split may share a module with training, not counting
BMRK cells, whose modules are unknown. Results on it are for model selection only.

**Why the official split is not used:** 36 of its 72 test cells and 26 of its 70
validation cells come from modules that also appear in training, although no
identical cells are shared. The [controlled module-overlap experiment](#controlled-module-overlap)
tests a specific exposure, not the effect of using the official split as a whole.

**Image sources:** the 695 original cells carry five filename prefixes: CSIR 231,
ARTS 194, CFVS 187, BMRK 65 and SDLE 18. This allows testing on an unseen source.

### Preprocessing and Augmentation

Training contains existing augmented copies; validation and test contain
originals only. The shared runner loads EL images as grayscale and preserves
indexed masks. See the [segmentation guide](../Segmentation/README.md) for
dataset details and the [baseline protocol](baselines/README.md) for run settings.

## Experimental Setup

### Hardware and Software

The exploratory runs used an Ubuntu server with an NVIDIA RTX PRO 4500
Blackwell, Python 3.12.13, PyTorch 2.12.0 with CUDA 13.0,
segmentation-models-pytorch 0.5.0 and transformers 4.46.3 in the `raj`
conda environment. An actual CUDA operation and batch-size-8 smoke tests passed.
The shared Python runner is the execution backend; exact package versions and
commands are in each run's environment record.

### Training and Evaluation Protocol

Initial exploratory runs use scratch initialization, cross-entropy, a fixed
module-grouped split and validation-based checkpoint selection. Hyperparameters
and model choices are decided on validation, not test. Repeat the final
comparison over multiple training seeds.

For corrosion, report the missing test support rather than invent a score.
Potential follow-up: a separately specified module-grouped cross-validation
study within the development data and/or independent annotated corrosion data.
The shared runner now supports the [frozen five folds](#hidden-module-overlap-and-five-folds),
which include corrosion examples. Do not reselect a test split after inspecting
results or claim external validation until provenance and labels have been checked.

### Metrics

Report EL-29 per-class IoU/Dice and derived EL-10 per-class and defect-only
IoU/Dice with class support and undefined values. Compare parameter count,
batch-1 GPU latency, throughput and peak memory using a consistent benchmark.

## Baselines

### Baseline Models

Explored: U-Net with ResNet-34, DeepLabV3+ with ResNet-34 and SegFormer-B0,
all randomly initialized (scratch), not ImageNet-pretrained. DeepLabV3+ with a
MobileNetV3-Large encoder (`deeplabv3plus-mnv3l`, 4,715,261 parameters) is now
supported by the shared runner as a lightweight reference. Its single-seed
results are in the [capacity study](#capacity-and-initialization-study).

### Baseline Run Details

The three `lite-explore-ce-b8-seed42` runs completed 50 epochs each, using
scratch initialization, native 29-class cross-entropy, AdamW (weight decay
0.01), batch size 8, and split and training seeds 42. The learning rate was
0.0001 for the CNNs and 0.00005 for SegFormer-B0. Best checkpoints were
selected by minimum validation cross-entropy. This is one exploratory training
seed; it is not a final benchmark or evidence of convergence.

The CE + Dice ablation repeated the three models with equally weighted
cross-entropy and soft Dice losses, retaining the split, seed, batch size,
learning rates, budget and minimum-validation-CE checkpoint selection.

The [implementation history](baselines/implementation.md) and
[artifact archive](baselines/results/lite-explore-ce-b8-seed42/) record the
settings, source, full epoch CSVs, audits and graphs. Complete run artifacts
and checkpoints are linked from the implementation history.

### Baseline Metrics

The table and per-class values in this section are for the CE-only baselines.
The paired CE + Dice results are reported separately below.

Validation metrics below are from the epoch selected by **minimum validation
cross-entropy**. A separate evaluation of each saved best checkpoint reproduced
the recorded epoch's IoU and Dice. These are not held-out test results. Values
are fractions; EL-10 is derived from EL-29 probabilities.

| Model | Parameters | Selected epoch | Val. CE | EL-29 mIoU | EL-29 macro Dice | EL-10 defect mIoU | EL-10 defect Dice |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net/ResNet-34 | 24,434,157 | 27 | 0.2421 | 0.3628 | 0.4419 | 0.3061 | 0.4395 |
| DeepLabV3+/ResNet-34 | 22,438,381 | 18 | 0.2129 | 0.4140 | 0.5063 | 0.3151 | 0.4472 |
| SegFormer-B0 | 3,721,597 | 50 | 0.2292 | 0.3553 | 0.4414 | 0.3456 | 0.4832 |

Zero-union classes are excluded from macro means; classes absent in ground
truth but predicted receive zero IoU and remain in the mean. Validation has
no ground-truth pixels for four native classes. These single-seed validation
results are for development, not evidence of held-out or external performance.
SegFormer's lowest validation CE was at the final epoch, so its convergence
is unresolved.

Derived EL-10 per-defect IoU from the separate validation reports:

| Defect group | Ground-truth pixels | U-Net | DeepLabV3+ | SegFormer-B0 |
|---|---:|---:|---:|---:|
| Crack | 28,252 | 0.0768 | 0.0427 | 0.0922 |
| Inactive | 34,558 | 0.1213 | 0.1762 | 0.3189 |
| Gridline | 94,126 | 0.2457 | 0.2080 | 0.1629 |
| Corrosion | 105,545 | 0.4363 | 0.4796 | 0.5612 |
| Surface anomaly | 203,803 | 0.3571 | 0.3997 | 0.3155 |
| Edge dark | 134,649 | 0.5995 | 0.5844 | 0.6230 |

Crack IoU is below 0.10 for all three models on this validation split. All
three also have zero native `belt_mark` IoU there; that class has no training
ground-truth pixels. These observations are not test-set estimates.

### Baseline Graphs and Predictions

Training and validation curves:
[U-Net](baselines/results/lite-explore-ce-b8-seed42/unet-resnet34/plots/training_curves.png),
[DeepLabV3+](baselines/results/lite-explore-ce-b8-seed42/deeplabv3plus/plots/training_curves.png),
[SegFormer-B0](baselines/results/lite-explore-ce-b8-seed42/segformer-b0/plots/training_curves.png).
The archive also contains EL-29 and EL-10 validation IoU histories and loss
components, plus the separate validation metrics and confusion matrices:
[U-Net report](baselines/results/lite-explore-ce-b8-seed42/unet-resnet34/validation-val-20261217T191818358056Z/),
[DeepLabV3+ report](baselines/results/lite-explore-ce-b8-seed42/deeplabv3plus/validation-val-20261217T191833166773Z/),
[SegFormer-B0 report](baselines/results/lite-explore-ce-b8-seed42/segformer-b0/validation-val-20261217T191847760442Z/).
Each original report contains 74 prediction masks and 20 qualitative panels:
[U-Net panels](../Segmentation/results/runs/unet-resnet34/lite-explore-ce-b8-seed42/evaluation/val-20261217T191818358056Z/qualitative/),
[DeepLabV3+ panels](../Segmentation/results/runs/deeplabv3plus/lite-explore-ce-b8-seed42/evaluation/val-20261217T191833166773Z/qualitative/),
[SegFormer-B0 panels](../Segmentation/results/runs/segformer-b0/lite-explore-ce-b8-seed42/evaluation/val-20261217T191847760442Z/qualitative/).
The 20 panels are not a complete qualitative review of the validation split.

## SolarVortex Lite

### Model Architecture

**Candidate v1:** a scratch-initialized grayscale
encoder-decoder with depthwise-separable convolutions, four downsampling
stages, three skip-connected decoder stages and 29 output logits. It has
100,902 parameters for the native classes, compared with 3,721,597 for the
recorded SegFormer-B0 baseline. Parameter count alone does not establish
latency, memory usage or predictive quality. Details and source are linked
from the [Lite workspace](SolarVortex_Lite/README.md).

**Detail-branch candidate:** the `detail` variant adds a
full-resolution intensity/Sobel/Laplacian path conditioned on the original
semantic decoder, with a fixed 0.5 residual-logit coefficient. It has 103,091
parameters. This tests fine-detail preservation, not the global two-weight
fusion mechanism in CAFUNet; the branch may also amplify normal texture. No
controlled latency or memory measurement is yet available. The original
`plain` variant and its checkpoint format remain unchanged.

**Detail + context candidate:** the `detail-context` variant keeps
the detail model and adds SolarUNet's local, dilated and row/column pooled
context module at the stride-16 bottleneck, with 32 hidden channels. It has
135,155 parameters. The hypothesis is that broader context may reduce
confusion between defects and surrounding structures. The validation results
below show trade-offs; no controlled efficiency measurement is available.

**Capacity candidates (trained with one seed, 2026-12-24):**
[solar_vortex_lite_v2.py](../Segmentation/models/custom/solar_vortex_lite_v2.py)
keeps the earlier Lite detail branch and optional row/column context module,
but uses a five-level encoder (strides 2 to 32), a 192-channel bottleneck and
four skip-connected decoder stages of 128, 64, 48 and 32 channels.
`solar-vortex-lite-m` has a scratch-only GroupNorm inverted-residual encoder
with 24, 32, 64, 128 and 192 channels. `solar-vortex-lite-mnv3s` and
`solar-vortex-lite-mnv3l` use single-channel timm MobileNetV3-Small and
MobileNetV3-Large encoders, either randomly initialized or from pinned
ImageNet-1k weights (`mobilenetv3_small_100.lamb_in1k` and
`mobilenetv3_large_100.ra_in1k`). With ImageNet weights, only the encoder
input is normalized, as (x - 0.449) / 0.226; the detail branch still receives
unnormalized pixels. With detail + context and 29 classes, these models have
1,110,002, 1,222,634 and 3,350,906 parameters. All are below the roadmap's
approximate 5M-parameter Lite target. The original `solar-vortex-lite`, its
variants and its checkpoints are unchanged.

### Run Details

The first server run completed 50 epochs with CE + Dice, training seed 42,
grouped split seed 42, batch size 8, learning rate 0.0001 and
minimum-validation-CE checkpoint selection. It selected epoch 49 and evaluated
74 validation images, not the held-out test set. The dataset audit, recorded
package versions and GPU match the U-Net CE + Dice baseline; settings match
apart from model and variant. The separately evaluated checkpoint's EL-29
and EL-10 metrics exactly match its recorded training-epoch validation metrics.
The detail-variant run also completed 50 epochs using the v1 settings and a
new run directory. The saved configurations differ only in variant; dataset
audits, recorded package versions and GPU match. Epoch 50 was selected by
minimum validation CE and evaluated on validation only. The separately
evaluated EL-29 and EL-10 metrics match the selected training epoch.
The detail-context run also completed 50 epochs using the detail run's
settings; their saved configurations differ only in variant. Dataset audits,
recorded package versions and GPU match. Epoch 49 was selected by minimum
validation CE and evaluated on validation only. The separately evaluated
EL-29 and EL-10 metrics match the selected training epoch.
The focused-loss run kept the detail-context architecture and settings; its
saved configuration differs only in loss and loss description. Dataset audits,
recorded package versions, CUDA runtime and GPU match. All 31 server tests,
the batch-size-8 CUDA smoke test and 50 epochs completed. Epoch 48 was
selected by minimum unweighted validation CE, and its separately evaluated
EL-29 and EL-10 metrics match the selected training epoch.

### Model Metrics

The following comparisons use the same validation split, training seed,
scratch initialization, batch size and epoch budget. All use CE + Dice except
the focused-loss row. SegFormer used learning rate 0.00005; the other models
used 0.0001.

| Model | Parameters | EL-29 mIoU | EL-10 defect mIoU | Crack recall | Crack precision |
|---|---:|---:|---:|---:|---:|
| SolarVortex Lite v1 | 100,902 | 0.3121 | 0.1910 | 18.92% | 16.28% |
| SolarVortex Lite detail | 103,091 | 0.3199 | 0.2253 | 25.69% | 20.18% |
| SolarVortex Lite detail + context | 135,155 | 0.3496 | 0.2366 | 24.84% | 30.95% |
| SolarVortex Lite detail + context, focused loss | 135,155 | 0.3610 | 0.2723 | 36.88% | 27.46% |
| U-Net/ResNet-34 | 24,434,157 | 0.3803 | 0.3496 | 47.00% | 27.36% |
| DeepLabV3+ | 22,438,381 | 0.4605 | 0.3964 | 26.29% | 29.32% |
| SegFormer-B0 | 3,721,597 | 0.3981 | 0.3445 | 32.39% | 26.70% |

These are exploratory, single-seed validation results, not held-out test
estimates. All four Lite runs have fewer parameters and lower defect mIoU
than each baseline. The focused-loss run's crack recall exceeds DeepLabV3+
and SegFormer-B0 but remains below U-Net. Detail + context has higher crack
precision than each baseline; focused loss is above U-Net and SegFormer-B0
but below DeepLabV3+. Lite v1's derived EL-10
crack counts are 5,346 true positives, 27,495 false positives and 22,906
false negatives; 17,643 of the false positives are labeled background.
These are pixel counts, not counts of individual defects.

The Lite selected-checkpoint derived EL-10 defect IoUs are: crack 0.0959,
inactive 0.0700, gridline 0.0913, corrosion 0.1419, surface anomaly 0.2395
and edge dark 0.5074. Probability groups are summed before EL-10 argmax;
native argmax prediction masks cannot reproduce these derived metrics.

For the detail variant, derived crack counts are 7,259 true positives,
28,713 false positives and 20,993 false negatives, with 16,247 false
positives labeled background. Crack precision and recall both improved over
v1, although total false-positive crack pixels increased by 1,218.

| Derived EL-10 defect | v1 IoU | Detail IoU | Detail + context IoU | Focused-loss IoU |
|---|---:|---:|---:|---:|
| Crack | 0.0959 | 0.1274 | 0.1598 | 0.1868 |
| Inactive | 0.0700 | 0.0813 | 0.1152 | 0.1104 |
| Gridline | 0.0913 | 0.1551 | 0.1289 | 0.2271 |
| Corrosion | 0.1419 | 0.1630 | 0.1698 | 0.1818 |
| Surface anomaly | 0.2395 | 0.2192 | 0.2768 | 0.3079 |
| Edge dark | 0.5074 | 0.6059 | 0.5689 | 0.6200 |

Despite the higher inactive IoU, inactive recall fell from 13.34% to
11.62%; surface-anomaly recall fell from 28.74% to 24.88%. The detail
run selected its final epoch, so convergence is not established.

For detail + context, the derived crack counts are 7,017 true positives,
15,654 false positives and 21,235 false negatives, including 11,020
false positives on labeled background. Compared with detail alone, total
false-positive crack pixels fell by 13,059 (45.48%) and precision increased,
but crack recall fell from 25.69% to 24.84%. Gridline recall also fell from
22.49% to 15.77%, while inactive and surface-anomaly IoUs increased.
The selected epoch 49 is near the end of the budget and does not establish
convergence.

With focused loss, derived crack counts are 10,420 true positives, 27,530
false positives and 17,832 false negatives, including 19,807 false positives
on labeled background. Compared with detail + context, crack recall increased
from 24.84% to 36.88%, but crack false positives increased by 11,876
(75.87%) and precision fell from 30.95% to 27.46%. Gridline recall increased
from 15.77% to 41.05%, while gridline precision fell from 41.34% to 33.71%
and its false positives rose from 21,070 to 75,978. Inactive IoU fell from
0.1152 to 0.1104; the other derived defect IoUs increased. The selected
epoch 48 does not establish convergence.

### Graphs and Predictions

[Training curves](SolarVortex_Lite/results/lite-v1-cedice-b8-seed42/plots/training_curves.png),
[per-class EL-10 history](SolarVortex_Lite/results/lite-v1-cedice-b8-seed42/plots/validation_el10_iou_history.png),
and [validation report](SolarVortex_Lite/results/lite-v1-cedice-b8-seed42/validation/)
are saved with the run. Validation CE was lowest at epoch 49, near the
50-epoch budget; this does not establish convergence. The growing train/val
gap and fluctuating validation scores also warrant caution when changing the
budget or architecture.

All 74 saved native prediction masks reproduce the reported EL-29 confusion
matrix against hash-verified local validation masks. In
[one validation example](SolarVortex_Lite/results/lite-v1-cedice-b8-seed42/validation/qualitative/ARTS_00152_r9_c5.png),
Lite predicts none of 664 native crack pixels correctly, whereas the seed-42
CE + Dice U-Net predicts 243; this is one example, not an aggregate result.
The original run contains the masks; ignored checkpoints were not included in
this checkout and must be preserved on the server.

The [detail run archive](SolarVortex_Lite/results/lite-detail-cedice-b8-seed42/)
contains source, settings, histories, graphs, 20 qualitative panels and
validation metrics. Its 74 saved native masks also reproduce the reported
EL-29 confusion matrix against hash-matched validation labels. In the same
example above, neither Lite variant correctly predicted any of the 664 native
crack pixels. Ignored detail checkpoints remain on the server.

The [detail + context archive](SolarVortex_Lite/results/lite-detail-context-cedice-b8-seed42/)
contains source, settings, histories, graphs, 20 qualitative panels and
validation metrics. Its 74 saved native masks reproduce the reported EL-29
confusion matrix against hash-matched validation labels. In the example above,
this variant also correctly predicted none of the 664 native crack pixels.
Ignored checkpoints remain on the server.

The [focused-loss archive](SolarVortex_Lite/results/lite-detail-context-focus-cedice-b8-seed42/)
contains source, settings, histories, graphs, 20 qualitative panels and
validation metrics. Its 74 saved native masks reproduce the reported EL-29
confusion matrix against hash-matched validation labels, and its archived
source matches the current loss, runner and Lite model source. In the example
above, it also correctly predicted none of the 664 native crack pixels and
predicted no labeled-background pixels as native crack. Ignored checkpoints
remain on the server.

#### Detail-model error review

The derived EL-10 confusion matrix shows that 16,804 of 28,252
ground-truth crack pixels were predicted as background. Of 28,713
false-positive crack pixels, 16,247 came from labeled background and 6,519
from labeled corrosion. For inactive pixels, 19,086 of 34,558 were predicted
as module furniture; 144,092 of 203,803 surface-anomaly pixels were predicted
as background. These are pixel-level comparisons against dataset labels, not
proof that individual annotations are correct.

The saved **native** argmax masks provide a separate image-level view. Of 33
validation images containing native crack pixels, the detail variant correctly
classified more such pixels than v1 in 13 images, fewer in three and the same
number in 17. Across all 74 images, 9,026 of the detail variant's 16,269
native crack predictions on labeled background came from one image,
`CFVS_00132_r7_c4.png`. These native counts are not derived EL-10 counts;
they highlight concentration in this split, not performance on other data.
Inspect more examples before attributing these errors to a particular cause.

The sums of recorded training and validation epoch times were approximately
522 seconds for v1, 857 seconds for the detail run and 908 seconds for the
focused-loss run. These are run-level observations, not controlled latency,
throughput or peak-memory benchmarks.

#### Focused-loss experiment

For detail + context, derived EL-10 validation predictions label 18,371 of
28,252 crack pixels and 74,894 of 94,126 gridline pixels as background. In the
training split, native crack and gridline labels represent approximately
0.239% and 0.562% of valid pixels, respectively. These errors and imbalanced
counts motivate a focused-loss hypothesis; they do not establish its outcome.

The experiment retains the detail-context architecture and all
training settings, but replaces CE + Dice with `ce-dice-focus`: the original
CE + Dice plus three times the sum of per-pixel CE for native
`crack_rbn_edge`, `crack` and `gridline` targets, divided by the number of
valid pixels. This is equivalent to quadrupling those pixels' CE
contributions while leaving Dice unchanged. Validation checkpoint selection
remains minimum **unweighted** CE for comparison. The focused component is
recorded separately. In this single-seed validation run it increased crack
and gridline recall and defect mIoU, but also increased their false positives.
The result is a candidate for more seeds and tuning, not held-out test
evidence or proof of generalization.

#### Balanced Optuna search

The completed study held the detail-context architecture, grouped split,
training seed 42, batch size 8 and 50-epoch maximum fixed. It searches
learning rate from 0.00003 to 0.0003 (log scale), additional focused CE
weight from 0 to 7 (total focused-pixel CE weight 1 to 8), and Dice weight
from 0.5 to 2. Each checkpoint is selected by minimum unweighted validation
CE, as before. Trials are ranked by the mean of derived EL-10 crack and
gridline pixel F1 (Dice), balancing precision and recall equally within each
class. This score does not directly optimize other defect classes; their
metrics and confusion matrix are saved for review.

The median pruner may stop trials after 20 epochs once 10 trials have
completed. The study has a 48-hour wall-clock deadline from first start,
including interruptions; an already-running trial can finish after the
deadline. It stops before starting another trial if less than 1 GiB remains
on the study filesystem; this is not a guarantee against filling the disk
during a trial. It records protocol, versions, split and dataset audit, source
hashes, full trial histories and checkpoints. Only the compact summary is
intended for Git; the full study and SQLite database must be backed up on the
server. It does not evaluate the held-out test set. Repeated optimization on
74 validation images risks overfitting that split, so the winner is not a
proven final model. Review all classes, repeat selected recipes with other
training seeds, benchmark efficiency and freeze the protocol before any
held-out evaluation. Confirm whether prior choices were influenced by test
data before treating that evaluation as independent.

**Result (2026-12-24):** the study stopped at its deadline after 270 trials: 86
completed and 184 were pruned. Trial 38 ranked first, with learning rate
0.000184, additional focused CE weight 4.80 and Dice weight 1.64. The score is
the mean of derived EL-10 crack and gridline F1.

| Model (validation, seed 42) | Score | Crack F1 | Gridline F1 | EL-10 defect mIoU |
|---|---:|---:|---:|---:|
| Lite, focused loss before tuning | 0.3425 | 0.315 | 0.370 | 0.2723 |
| **Lite, Optuna trial 38** | **0.3816** | **0.344** | **0.419** | **0.3162** |
| SegFormer-B0, CE + Dice | 0.3363 | 0.293 | 0.380 | 0.3445 |
| DeepLabV3+, CE + Dice | 0.3492 | 0.277 | 0.421 | 0.3964 |
| U-Net/ResNet-34, CE + Dice | 0.4138 | 0.346 | 0.482 | 0.3496 |
| U-Net++, CE + Dice, batch size 4 | 0.4691 | 0.431 | 0.507 | 0.3727 |

Trial 38's crack precision and recall are 34.6% and 34.2%. Its largest class
gain over the focused run is corrosion IoU, from 0.1818 to 0.3592; edge-dark IoU
fell slightly, from 0.6200 to 0.6125.

No trial after number 38 scored higher, so more trials with this model and
search range are unlikely to help much. The seven completed trials with similar
settings scored 0.3567-0.3816, all above the untuned run. However, trial 38 is
the best of many trials on the same 74 images and one training seed, so its
score is probably optimistic. The baselines were not tuned this way, so the
table does not show that Lite's design is better. The recipe needs training
seeds 7 and 123 before it is reported as a result. The
[summary](SolarVortex_Lite/results/lite-optuna-balanced-v1/summary.json) and
[server log](../ServerTerminalRun/solar-vortex-lite-optuna.log.8yPimCsf) record
every trial. Checkpoints and the study database remain on the server.

#### Capacity and initialization study

The original Lite has about 0.6% of DeepLabV3+/ResNet-34's parameters, so
loss and learning-rate tuning alone may not close its validation gap. This
study asks how much comes from capacity and how much from ImageNet
initialization. Every run uses the focused-loss recipe unchanged: CE + Dice
plus 3x focused CE, learning rate 0.0001, batch size 8, 50 epochs, training
and split seed 42, and minimum-unweighted-validation-CE checkpoint selection.
The Optuna-tuned recipe is not used, so architectures are not compared with
settings selected for one of them. Optuna's best trials for the original Lite used
learning rates above 0.00016, so 0.0001 may also undertrain the larger scratch
models. Check a higher learning rate on the leading models before ruling any out.

| Model | Parameters | Initializations | Role |
|---|---:|---|---|
| Lite-MNV3-L detail + context | 3,350,906 | ImageNet, scratch | Main candidate |
| DeepLabV3+/MobileNetV3-L | 4,715,261 | ImageNet, scratch | Same encoder weights, standard decoder |
| Lite-M detail + context | 1,110,002 | scratch | Capacity without pretraining |
| Lite-MNV3-S detail + context | 1,222,634 | ImageNet, scratch | Smaller pretrained encoder |
| DeepLabV3+/ResNet-34 | 22,438,381 | scratch, ImageNet | Focused-loss reference and pretraining control |

The DeepLabV3+/ResNet-34 runs separate the focused loss from the
architecture, and their pretrained run checks whether ImageNet initialization
also helps the strongest baseline. Existing CE + Dice baselines are compared
but not retrained. The study evaluates validation only, with one seed, so it
selects candidates rather than a final model. The winner should next be
trained with the tuned recipe and repeated with other training seeds, then
benchmarked for batch-1 and batch-32 latency, throughput, GFLOPs and peak
memory. Distillation remains an option once the strongest student is known.

**Results (2026-12-24, validation, training seed 42):** all nine runs completed.
Thin F1 is the mean of derived EL-10 crack and gridline F1.

| Model | Initialization | Parameters | GMACs | Defect mIoU | Thin F1 | Batch-1 GPU ms |
|---|---|---:|---:|---:|---:|---:|
| DeepLabV3+/ResNet-34 | ImageNet | 22,438,381 | 31.24 | **0.4243** | 0.4161 | 2.63 |
| Lite-MNV3-S | ImageNet | 1,222,634 | 1.80 | 0.4218 | 0.4441 | 4.45 |
| Lite-MNV3-L | ImageNet | 3,350,906 | 2.67 | 0.3986 | **0.4730** | 4.75 |
| Lite-MNV3-L | scratch | 3,350,906 | 2.67 | 0.3574 | 0.3730 | 4.73 |
| DeepLabV3+/MNV3-L | ImageNet | 4,715,261 | 4.71 | 0.3487 | 0.4073 | 2.36 |
| DeepLabV3+/ResNet-34 | scratch | 22,438,381 | 31.24 | 0.3475 | 0.3813 | 2.61 |
| DeepLabV3+/MNV3-L | scratch | 4,715,261 | 4.71 | 0.3289 | 0.3281 | 2.36 |
| Lite-M | scratch | 1,110,002 | not measured | 0.3278 | 0.3702 | 5.17 |
| Lite-MNV3-S | scratch | 1,222,634 | 1.80 | 0.2886 | 0.3180 | 4.46 |

A paired bootstrap resampled the 45 validation modules 5,000 times. It used the
saved native masks mapped to EL-10, so its scores differ slightly from the table.
It covers which images were chosen, not training-seed variation.

| Comparison (first minus second) | Defect mIoU, 95% interval | Thin F1, 95% interval |
|---|---:|---:|
| Lite-MNV3-L vs DeepLabV3+/MNV3-L, ImageNet | +0.050 [-0.024, +0.094] | +0.066 [+0.043, +0.087] |
| Lite-MNV3-L vs DeepLabV3+/MNV3-L, scratch | +0.027 [-0.027, +0.048] | +0.045 [+0.029, +0.087] |
| Lite-MNV3-S vs DeepLabV3+/ResNet-34, ImageNet | -0.004 [-0.045, +0.032] | +0.028 [-0.012, +0.072] |
| Lite-MNV3-L vs DeepLabV3+/ResNet-34, ImageNet | -0.026 [-0.056, +0.045] | +0.057 [+0.031, +0.091] |
| Lite-MNV3-L ImageNet vs U-Net++ scratch, CE + Dice | +0.027 [-0.017, +0.097] | +0.004 [-0.020, +0.042] |

- **ImageNet weights helped all four architectures** that were trained both ways.
- **The Lite decoder improved thin defects** with the same encoder and weights. The
  overall defect difference is not conclusive.
- **Defect mIoU is unstable here.** Corrosion appears in only 4 validation images,
  edge dark in 7 and inactive in 9; one image holds 57% of the inactive pixels.
  Cracks appear in 34 images and gridline defects in 43, so thin F1 is more reliable.
- **Fewer parameters did not mean lower GPU latency.** Lite-MNV3-S uses about 17 times
  fewer operations than DeepLabV3+/ResNet-34 but took 4.45 ms against 2.63 ms. Do not
  claim it is faster unless batch or CPU measurements show it.
- **The baselines may not be at their best.** With scratch weights, the focused loss
  scored lower than CE + Dice for DeepLabV3+ (0.3475 against 0.3964). Pretrained
  DeepLabV3+ and U-Net++ also need CE + Dice runs.

#### Where false and missed cracks occur

This review used the native masks from five seed-42 runs: the
two pretrained Lite-MNV3 models, both pretrained DeepLabV3+ models and scratch U-Net++.
Distance is measured with a square window.

- **Most false crack pixels are beside real cracks.** Between 75% and 83% lie within
  3 pixels of a labelled crack. About 1% would by chance in images with cracks.
- **One image matters a lot but does not explain this.** `CFVS_00132_r7_c4.png` holds
  21% of the crack pixels. Without it, the range is 69-83%.
- **False cracks in crack-free images are rare:** at most 2% of false crack
  pixels in the four runs checked (not DeepLabV3+/MNV3-L).
- **Missed cracks are the larger problem.** With a 3-pixel tolerance, precision is
  84-90% but recall is only 64-79%. Between 5 and 12 of the 34 cracked images have
  less than 10% of their crack pixels found.

The models therefore mostly draw cracks wider than the labels, or miss them
completely. The next two sections check the labels themselves.

#### Crack label width

[crack_label_width.py](analysis/crack_label_width.py) compared 3,927 cross-sections of
straight, isolated cracks from 27 validation images, excluding the two misaligned
masks described below. [Full results](analysis/crack_label_width/summary.json),
[example crops](analysis/crack_label_width/examples.png).

- **Labels are thinner than the visible dark line.** The median width is 2.5 px for
  labels and 4 px for the dark line at half depth. Synthetic cracks 2, 3 and 4 px wide
  measured 2, 3.5 and 4.5 px, so the method explains at most about 0.5 px of the gap.
- **Predictions are closer to the image than to the labels:** median 3.5-5.5 px.
- **The gap depends on the source:** 2 against 3 px for ARTS, 2 against 5 px for CFVS and
  4 against 5 px for CSIR.
- **Strict crack scores have a low ceiling.** A prediction covering every labelled crack
  with just 1 extra pixel on each side would score an F1 of only 0.60.
- **Many missed cracks are visible.** 74-81% of missed cross-sections have a clear dark
  line, although in five of six runs they are fainter than the cracks that were found.

Image blur may widen the dark line, so this does not prove the crack's physical width
or that annotators made mistakes; they may have traced centre lines on purpose.

| Model (72 validation images, seed 42) | Strict crack F1 | F1 with 2 px tolerance |
|---|---:|---:|
| Lite-MNV3-L, ImageNet | **0.458** | **0.824** |
| U-Net++, scratch CE + Dice | 0.449 | 0.759 |
| Lite-MNV3-S, ImageNet | 0.441 | 0.765 |
| DeepLabV3+/MNV3-L, ImageNet | 0.385 | 0.767 |
| DeepLabV3+/ResNet-34, ImageNet | 0.377 | 0.767 |

Lite-MNV3-L leads either way. Lite-MNV3-S's strict lead over DeepLabV3+ disappears with
tolerance, so it came from thinner outlines, not from finding more cracks. Tolerance
favours thick predictions slightly, so report both.

#### Misaligned label masks

[label_alignment.py](analysis/label_alignment.py) compared the blank border of each
image with the padding in its mask, and the largest mismatches were checked by eye.
**Eight of 623 training and validation masks do not line up with their image**, six in
training and two in validation ([figure](analysis/label_alignment/misaligned.png),
[details](analysis/label_alignment/summary.json)). The six training masks also have 18
augmented copies. Images without padding (268) could not be checked this way, and the
held-out test split was not inspected.

The two validation masks hold 7.5% of crack pixels and 60% of inactive pixels.
Without them, using native masks mapped to EL-10:

| Model | Defect mIoU, all 74 | Defect mIoU, 72 | Thin F1, all 74 | Thin F1, 72 |
|---|---:|---:|---:|---:|
| Lite-MNV3-S, ImageNet | 0.4212 | **0.4472** | 0.4441 | 0.4575 |
| DeepLabV3+/ResNet-34, ImageNet | **0.4253** | 0.4436 | 0.4161 | 0.4246 |
| Lite-MNV3-L, ImageNet | 0.3988 | 0.4190 | **0.4729** | **0.4866** |
| U-Net++, scratch CE + Dice | 0.3714 | 0.4109 | 0.4691 | 0.4780 |
| DeepLabV3+/MNV3-L, ImageNet | 0.3487 | 0.3952 | 0.4073 | 0.4174 |
| DeepLabV3+/ResNet-34, scratch CE + Dice | 0.3964 | 0.3666 | 0.3494 | 0.3568 |

Two images are enough to change the defect mIoU order, but not the thin F1 order. The
dataset and split have not been changed.

**Update (2026-12-25):** a second check, comparing labelled cell gaps and ribbons with
the dark lines in all 695 images, found five more shifted masks: four in training and one
in the old test split. All 13 are listed in
[folds.py](../Segmentation/datasets/folds.py). They are excluded from training in the new
folds and kept in testing, so results can be reported with and without them.

#### Hidden module overlap and five folds

Filename numbers give 453 modules, but a review of all 695 cells found that some share a
physical module ([examples](analysis/repeated_modules/examples.png),
[counts](analysis/repeated_modules/summary.json)):

- **Repeated photographs:** the same damaged cells appear under several CFVS numbers, and
  two ARTS modules also appear twice.
- **Panel names elsewhere in the filename:** the 18 SDLE cells come from three panels.
- **Unknown modules:** the 65 BMRK cells do not name their module.

Merging these gives 332 groups. Merged CFVS ranges are wider than the confirmed repeats,
because numbers from different modules interleave, so overlap counts are upper bounds.
Repeats at different cell positions could still be missed.

| Split | Cells sharing a filename number with training | Upper bound after merging, without BMRK |
|---|---:|---:|
| Official validation | 26 of 70 | 33 of 70 |
| Official test | 36 of 72 | 44 of 72 |
| Module-grouped validation, seed 42 | 0 of 74 | 7 of 74 |
| Module-grouped test, seed 42 | 0 of 72 | 20 of 72 |

**Five folds, version 1.** Each group stays in one fold, and every cell is tested once. The
folds were balanced on cell, source and defect counts, using labels only, and frozen
before any model was trained on them. Each has 133-153 cells, 61-62 cracked cells, 84 with
gridline defects and 4-7 with corrosion. BMRK is entirely in fold 0, so that fold also
tests an unseen source.

**Fixed protocol:** U-Net++, Lite-MNV3-L, DeepLabV3+/ResNet-34 and DeepLabV3+/MNV3-L; ImageNet
weights; focused loss; 50 epochs; training seed 42; final epoch always used. The main
measure is thin F1 pooled over all cells, computed from the saved native masks mapped to
EL-10. [fold_scores.py](analysis/fold_scores.py) fixes the scoring rules, comparisons and
group-level intervals, and was written before training. Do not change models or settings in response to
these scores. The shortlist and recipe were chosen on the old split, whose cells reappear
in the folds, so the folds are not a fully untouched test.

#### Three-seed confirmation of pretrained models

All 17 runs completed on 2026-12-25 ([log](../ServerTerminalRun/solar-vortex-lite-confirm.log.wZ1fBvcs),
[archive](SolarVortex_Lite/results/lite-confirm-pretrained-b8/)). With the earlier seed-42
runs, each row covers training seeds 7, 42 and 123 on all 74 validation images. The
checkpoint has the lowest validation CE. Values are mean and sample SD.

| Model | Loss | Parameters | Defect mIoU | Thin F1 | Crack F1 |
|---|---|---:|---:|---:|---:|
| U-Net++ | CE + Dice | 26,076,397 | 0.399 ± 0.056 | **0.490 ± 0.013** | 0.449 ± 0.017 |
| U-Net++ | focused | 26,076,397 | 0.403 ± 0.018 | **0.490 ± 0.011** | **0.463 ± 0.015** |
| Lite-MNV3-L | focused | 3,350,906 | 0.400 ± 0.001 | 0.472 ± 0.006 | 0.433 ± 0.017 |
| Lite-MNV3-S | focused | 1,222,634 | 0.396 ± 0.042 | 0.430 ± 0.025 | 0.386 ± 0.039 |
| DeepLabV3+/ResNet-34 | focused | 22,438,381 | **0.404 ± 0.018** | 0.410 ± 0.007 | 0.351 ± 0.012 |
| DeepLabV3+/ResNet-34 | CE + Dice | 22,438,381 | 0.388 ± 0.014 | 0.406 ± 0.013 | 0.356 ± 0.017 |
| DeepLabV3+/MNV3-L | focused | 4,715,261 | 0.354 ± 0.005 | 0.404 ± 0.004 | 0.357 ± 0.007 |

**The checkpoint rule changes the size of Lite's lead.** Lowest validation CE picks
epochs 9-16 for DeepLabV3+, before its crack and gridline scores finish rising.
[seed_confirmation.py](analysis/seed_confirmation.py) compared three rules using the
saved epoch histories ([results](analysis/seed_confirmation/summary.json)).

| Lite-MNV3-L thin F1 minus | Lowest validation CE | Mean of last 10 epochs | Best thin F1 epoch |
|---|---:|---:|---:|
| DeepLabV3+/MNV3-L, same encoder | +0.067 | +0.025 | +0.028 |
| DeepLabV3+/ResNet-34, focused | +0.062 | +0.012 | +0.013 |
| U-Net++, focused | -0.018 | -0.028 | -0.030 |

- **The order holds for all three seeds under all three rules:** U-Net++, then
  Lite-MNV3-L, then both focused DeepLabV3+ models.
- **More than half of Lite's lead came from the checkpoint rule.** Do not quote +0.067 as
  the architecture's effect. The single-seed capacity results above use the same rule
  and need the same caution.
- **The last two rules were added after seeing the results.** Best-epoch selection is also
  optimistic. Fix one rule before the next experiments.
- **Overall defect mIoU does not separate the top models.** Module-bootstrap intervals for
  Lite-MNV3-L against U-Net++ and DeepLabV3+/ResNet-34 all include zero.
- **Lite-MNV3-S is unstable.** Its thin F1 ranged from 0.401 to 0.445, so its near tie with
  DeepLabV3+ in the seed-42 run was not reliable.
- **Removing the two misaligned masks** raises every model's score but not the thin F1 order
  of the top models.

Speed on the RTX PRO 4500, FP32 at 512 x 512 in eager PyTorch; CPU uses 4 threads:

| Model | GMACs | GPU batch 1, ms | GPU batch 32, images/s | Batch 32 peak MiB | CPU, ms |
|---|---:|---:|---:|---:|---:|
| Lite-MNV3-L | 2.67 | 4.76 | 303 | 6,621 | 125 |
| Lite-MNV3-S | 1.80 | 4.48 | 369 | 6,569 | 128 |
| DeepLabV3+/MNV3-L | 4.71 | **2.38** | **593** | **2,748** | **57** |
| DeepLabV3+/ResNet-34 | 31.24 | 2.62 | 428 | 3,287 | 140 |
| U-Net++ | 74.18 | 7.00 | 127 | 10,677 | 412 |

Compared with U-Net++, Lite-MNV3-L has 7.8 times fewer parameters and 28 times fewer
operations, and is 1.5 times faster at batch 1, 2.4 times at batch 32 and 3.3 times on
CPU. It is slower than both DeepLabV3+ models on the GPU and uses about twice their
memory. The full-resolution detail branch is a likely cause but has not been profiled.

### Ablation Studies

### CE + Dice ablation

All three runs completed 50 epochs and were evaluated on the same 74 validation
images. The recorded configurations differ from their paired CE baselines only
in loss; audited dataset contents, source snapshots, recorded package versions
and GPU matched. The first tables below show seed 42; the later three-seed
comparison remains a development result, not a held-out test or proof of
generalization.

| Model | CE + Dice selected epoch | Val. CE | EL-29 mIoU | Derived EL-10 defect mIoU |
|---|---:|---:|---:|---:|
| U-Net/ResNet-34 | 30 | 0.2654 | 0.3803 | 0.3496 |
| DeepLabV3+ | 18 | 0.2326 | 0.4605 | 0.3964 |
| SegFormer-B0 | 50 | 0.2489 | 0.3981 | 0.3445 |

For derived EL-10 crack pixels, the selected-checkpoint comparison is:

| Model | CE recall | CE + Dice recall | CE precision | CE + Dice precision |
|---|---:|---:|---:|---:|
| U-Net/ResNet-34 | 9.13% | 47.00% | 32.64% | 27.36% |
| DeepLabV3+ | 4.81% | 26.29% | 27.67% | 29.32% |
| SegFormer-B0 | 11.86% | 32.39% | 29.30% | 26.70% |

Crack recall improved in each paired run, but U-Net and SegFormer precision
decreased. U-Net's false-positive crack pixels rose from 5,324 to 35,263.
Other classes also changed: SegFormer's inactive-group IoU fell from 0.3189
to 0.1323. The selected CE + Dice checkpoints have higher validation CE
than their CE-only counterparts. These trade-offs require further validation
and repeated seeds before choosing a final protocol.

For CE + Dice, the largest source of derived EL-10 false-positive crack pixels
was ground-truth background: 29,404 of 35,263 for U-Net, 15,753 of 17,902
for DeepLabV3+, and 19,214 of 25,127 for SegFormer-B0. This is pixel-level
confusion against dataset labels, not proof that every annotation is correct.
In one [U-Net validation panel](../Segmentation/results/runs/unet-resnet34/lite-explore-cedice-b8-seed42/evaluation/val-20261217T195626108942Z/qualitative/ARTS_00152_r9_c5.png),
the native CE + Dice mask correctly identifies 243 of 664 native crack pixels
but also predicts 236 background pixels as native cracks; the
[CE-only mask](../Segmentation/results/runs/unet-resnet34/lite-explore-ce-b8-seed42/evaluation/val-20261217T191818358056Z/qualitative/ARTS_00152_r9_c5.png)
predicts none of those crack pixels correctly and has no native crack false
positives in that image. Native-mask counts are distinct from the derived
EL-10 probability-aggregation metrics above.

Repeats using training seeds 7 and 123 completed on the same split seed 42;
their validation comparison follows below.

The [CE + Dice archive](baselines/results/lite-explore-cedice-b8-seed42/)
contains source, settings, histories, per-class results and graphs. Each
original validation run contains 74 prediction masks and 20 panels:
[U-Net](../Segmentation/results/runs/unet-resnet34/lite-explore-cedice-b8-seed42/evaluation/val-20261217T195626108942Z/qualitative/),
[DeepLabV3+](../Segmentation/results/runs/deeplabv3plus/lite-explore-cedice-b8-seed42/evaluation/val-20261217T201332568647Z/qualitative/),
[SegFormer-B0](../Segmentation/results/runs/segformer-b0/lite-explore-cedice-b8-seed42/evaluation/val-20261217T202950642094Z/qualitative/).
The checkpoints were excluded from Git and were available on the server when
these validation reports were produced; they are not in this checkout.

### Three-seed validation comparison

All 12 repeats completed: training seeds 7 and 123 for each model and loss.
Together with the original seed 42, each row summarizes three runs on the
same module-grouped validation split. All use batch size 8, 50 epochs and
minimum-validation-CE checkpoint selection. Configurations, dataset audits,
source snapshots, recorded package versions and GPU match the corresponding
seed-42 baseline apart from training seed.

| Model | Loss | Crack recall: mean (range) | Crack precision: mean (range) | Mean EL-10 defect mIoU |
|---|---|---:|---:|---:|
| U-Net/ResNet-34 | CE | 9.54% (2.21-17.29%) | 34.61% (32.50-38.68%) | 0.3116 |
| U-Net/ResNet-34 | CE + Dice | 43.13% (37.39-47.00%) | 32.93% (27.36-37.84%) | 0.3504 |
| DeepLabV3+ | CE | 9.75% (4.81-14.81%) | 29.19% (27.67-30.59%) | 0.3465 |
| DeepLabV3+ | CE + Dice | 28.39% (26.15-32.72%) | 28.91% (27.95-29.44%) | 0.3880 |
| SegFormer-B0 | CE | 10.30% (8.91-11.86%) | 28.21% (26.26-29.30%) | 0.3086 |
| SegFormer-B0 | CE + Dice | 29.25% (26.10-32.39%) | 25.44% (23.53-26.70%) | 0.3434 |

CE + Dice increased crack recall in all nine paired model/seed comparisons;
average crack precision was lower for each model. These are pixel-level
metrics and the ranges reflect only three training seeds on one validation
split, not confidence intervals or independent test performance. In
particular, CE + Dice did not eliminate false positives.

The [repeat archive](baselines/results/lite-repeats-split42/) contains per-run
settings, source, histories, graphs and validation metrics. Checkpoints and
full prediction masks remain on the server. No held-out test evaluation was
run.

## Comparative Results

### Segmentation Accuracy

**Fixed five-fold comparison (2026-12-26).** All 20 runs completed and
evaluated `last.pt` at epoch 50. Each model tested all 695 original cells
exactly once across the five frozen folds. The
[fixed scorer's results](analysis/fold_scores/summary.json) were reproduced
exactly from the saved masks. The launcher's independently verified
[pooled](SolarVortex_Lite/results/folds-v1-pretrained-focus-b8-seed42/pooled.csv)
and [per-fold](SolarVortex_Lite/results/folds-v1-pretrained-focus-b8-seed42/per_fold.csv)
reports group class probabilities before selecting a label; all comparable
pooled metrics differ from the mask-based scores below by less than 0.0002.

| Model | Thin F1 (95% interval) | Crack F1 | Gridline F1 | Crack F1 at 2 px | Defect mIoU | Thin F1 without 13 misaligned masks |
|---|---:|---:|---:|---:|---:|---:|
| U-Net++ | **0.5044** [0.4722, 0.5252] | 0.5237 | 0.4852 | 0.8468 | 0.4210 | 0.5083 |
| DeepLabV3+/ResNet-34 | 0.4934 [0.4639, 0.5119] | 0.5035 | 0.4833 | 0.8344 | 0.4257 | 0.4970 |
| Lite-MNV3-L | 0.4908 [0.4355, 0.5227] | 0.4944 | 0.4873 | 0.7965 | 0.3965 | 0.4964 |
| DeepLabV3+/MNV3-L | 0.4669 [0.4270, 0.4899] | 0.4755 | 0.4583 | 0.7941 | 0.4036 | 0.4706 |

- **Same encoder:** Lite gained **0.0239 thin F1** over DeepLabV3+/MNV3-L
  (paired 95% interval [0.0063, 0.0350]; ahead in 4 of 5 folds). The strict
  crack F1 gain was 0.0189, but at 2 px tolerance it was only 0.0024
  ([-0.0137, 0.0231]). The strict gain does not establish better crack
  detection when small boundary differences are allowed.
- **Against U-Net++:** Lite was **0.0136 lower on thin F1**
  ([-0.0397, 0.0007]; ahead in 1 of 5 folds). The interval includes zero,
  which does not establish equivalence. Lite had a clearer deficit on crack
  F1, both strict (-0.0293) and at 2 px tolerance (-0.0503).
- **Sensitivity to labels and source:** Excluding the 13 known misaligned
  masks raised thin F1 for all four models without changing the pooled order.
  On the 65 BMRK cells, all in fold 0 and absent from its training data,
  Lite scored 0.1591 compared with 0.2745 for DeepLabV3+/MNV3-L, 0.3762 for
  U-Net++, and 0.4096 for DeepLabV3+/ResNet-34. This is a warning about Lite's
  performance on this source, not a controlled estimate of the effect of
  changing sources.

The 95% intervals resample module groups from the saved predictions; they do
not capture variation across training seeds. The old split informed model
and recipe selection, so these scores are not independent final validation.

### Controlled module overlap

**BenchmarkELimages (2026-12-26).** Lite-MNV3-L and DeepLabV3+/MNV3-L ran in
both conditions across five folds (20 runs), with the same recipe as the
fixed five-fold comparison and evaluation at epoch 50. Within each fold,
both conditions used the same test cells and the same training counts by
source. For each eligible test module, the related condition swapped one
distinct cell from that module into training, replacing a randomly chosen
training cell from a different module of the same source.
Across folds, 118 cells were swapped. Training used originals only and
excluded the 13 known misaligned masks. Known repeat groups and groups
without reliable cell coordinates were not used as donors. No byte-identical
images were found across training and testing within any run.

The primary outcome is pooled thin F1 on the **198 aligned test cells**
whose modules supplied a training cell in the related condition. The
secondary analysis covers all 577 test cells, including those 198.
The [score summary](analysis/leakage_v1_summary.json) in `687c946` was
reproduced from the saved predictions and matches the
[server log](../ServerTerminalRun/solar-vortex-leakage.log.3tYSDB5X).

| Model | Clean thin F1 | Related thin F1 | Related minus clean (paired 95% interval) | Change across all 577 cells |
|---|---:|---:|---:|---:|
| Lite-MNV3-L | 0.4779 | 0.4835 | +0.0055 [-0.0045, +0.0186] | +0.0004 |
| DeepLabV3+/MNV3-L | 0.4193 | 0.4283 | +0.0089 [+0.0004, +0.0199] | +0.0029 |

Changes are computed before rounding. On the 198-cell subset, both models
gained more than 0.05 in fold 0 (+0.0815 and +0.0518) but declined in fold 3
(-0.0278 and -0.0415). The pooled gains were small. Lite's interval includes
zero, and DeepLabV3+'s lower bound is just above zero. The intervals resample
paired test-module groups; they do not include variation from training seeds
or donor selection. The arms match training source counts, not defect-class
composition. This experiment does not estimate the effect of the official
split or of repeated photographs.

### Unseen-source holdouts

**BenchmarkELimages (2026-12-27).** Each of the four models held out CSIR,
ARTS and CFVS in turn (12 runs). Each run trained on original cells from the
other sources, excluding known misaligned training masks, and evaluated the
final checkpoint at epoch 50. All original cells from the held-out source
were tested. The recorded image and mask hashes matched the dataset, with
no shared module groups or byte-identical images between training and test.
The [score summary](analysis/source_v1_summary.json) in `dccb5da` was
reproduced from the saved predictions and matches the
[server log](../ServerTerminalRun/solar-vortex-source.log.a6nFMFdK).

| Model | CSIR thin F1 (231 cells) | ARTS thin F1 (194 cells) | CFVS thin F1 (187 cells) |
|---|---:|---:|---:|
| U-Net++ | **0.3359** | **0.4185** | **0.4781** |
| DeepLabV3+/ResNet-34 | 0.3241 | 0.3332 | 0.4466 |
| Lite-MNV3-L | 0.2626 | 0.3224 | 0.4179 |
| DeepLabV3+/MNV3-L | 0.2964 | 0.2803 | 0.4356 |

U-Net++ led on thin F1 for all three sources. Lite beat DeepLabV3+ with
the same encoder on ARTS (+0.0421), but trailed it on CSIR (-0.0338) and
CFVS (-0.0177). All four models scored lower than in the
[five-fold results](analysis/fold_scores/summary.json) on the exact same
cells from each source. Lite showed the largest drop for each source:
0.1755 on CSIR, 0.1534 on ARTS, and 0.1068 on CFVS.

These are single-seed transfer results within one dataset. Compared with
the five-fold protocol, the holdouts also used fewer original training
cells and no pre-made augmentations. The score differences therefore do
not isolate the effect of changing sources at a fixed training size.

### Latency, Throughput, Parameters and Memory

### Error and Failure Analysis

**CE-only validation review, one training seed:** the selected checkpoints were
evaluated on 74 images. Their saved native-label prediction masks reproduce the
reported EL-29 confusion matrices when compared with the local ground-truth
masks, whose validation content hash matches the run audit.

For derived EL-10 crack detection, pixel-level recall is the fraction of
ground-truth crack pixels identified as cracks; precision is the fraction of
predicted crack pixels that are ground-truth cracks:

| Model | Crack recall | Crack precision | Ground-truth crack pixels classified as background |
|---|---:|---:|---:|
| U-Net/ResNet-34 | 9.13% | 32.64% | 79.22% |
| DeepLabV3+ | 4.81% | 27.67% | 88.65% |
| SegFormer-B0 | 11.86% | 29.30% | 76.68% |

These are pixel-level results, not the percentage of cracked cells detected.
All three frequently predict background for crack pixels. SegFormer has the
highest crack recall in this single exploratory run, but its precision remains
below 30%; this does not establish a general model ranking.

The 20 saved qualitative panels are a limited, non-random subset. Ten contain
native `crack` ground-truth pixels; across those ten panels, none of the three
native prediction masks correctly labels any of their combined 5,498 native
crack pixels as native `crack`. For example, in `ARTS_00097_r4_c5` all three
miss all 927 native crack pixels; most are labeled background, with some
assigned other labels. See the [U-Net example](../Segmentation/results/runs/unet-resnet34/lite-explore-ce-b8-seed42/evaluation/val-20261217T191818358056Z/qualitative/ARTS_00097_r4_c5.png),
[DeepLabV3+ example](../Segmentation/results/runs/deeplabv3plus/lite-explore-ce-b8-seed42/evaluation/val-20261217T191833166773Z/qualitative/ARTS_00097_r4_c5.png),
and [SegFormer-B0 example](../Segmentation/results/runs/segformer-b0/lite-explore-ce-b8-seed42/evaluation/val-20261217T191847760442Z/qualitative/ARTS_00097_r4_c5.png).
The native-mask analysis is not the same as the derived EL-10 metric, which
groups softmax probabilities before argmax.

The models' EL-29 pixel accuracy is approximately 93.5-93.8%, despite poor
crack recall, so overall pixel accuracy alone obscures this failure. This
validation set was used for development and checkpoint selection; conclusions
require multiple seeds and a separately frozen held-out evaluation.

## External Validation

The [unseen-source holdouts](#unseen-source-holdouts) are within BenchmarkELimages.
For independent validation, use MSPS subject to verifying provenance, overlap,
access and a compatible defect-label mapping. Binary masks cannot be assumed
to provide corrosion labels. Report MSPS results without and with fine-tuning
separately.

## Discussion and Limitations

The current grouped test split has no corrosion ground-truth pixels. It can
still reveal false-positive predictions but cannot establish corrosion recall.
Training has no native `belt_mark` pixels. Small class and module counts limit
the precision of per-class conclusions.

## Conclusion

## References
