# Segmentation Lite Paper

Working document. Facts and plans are marked below; no new baseline results have
been produced for this workspace.

## Abstract

## Introduction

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
an untouched final test. Verify the dataset and audit on the server before runs.

### Preprocessing and Augmentation

Training contains existing augmented copies; validation and test contain
originals only. The shared runner loads EL images as grayscale and preserves
indexed masks. See the [segmentation guide](../Segmentation/README.md) for
dataset details and the [baseline protocol](baselines/README.md) for run settings.

## Experimental Setup

### Hardware and Software

Planned training platform: Ubuntu server with an NVIDIA RTX PRO 4500 Blackwell.
Python, JupyterLab and Jupyter Notebook are installed on the server. Select and
verify an existing conda environment as the JupyterLab kernel; its dependencies,
CUDA operation and dataset audit still need verification. The shared Python
runner is the execution backend. Use JupyterLab for checks and plots and a server
terminal inside `tmux` for long runs.

### Training and Evaluation Protocol

Initial exploratory runs use scratch initialization, cross-entropy, a fixed
module-grouped split and validation-based checkpoint selection. Hyperparameters
and model choices are decided on validation, not test. Repeat the final
comparison over multiple training seeds.

For corrosion, report the missing test support rather than invent a score.
Potential follow-up: a separately specified module-grouped cross-validation
study within the development data and/or independent annotated corrosion data.
Grouped cross-validation is not currently implemented in the shared runner;
inspect class and module support before deciding whether it is feasible. Do not
reselect a test split after inspecting results or claim external validation
until provenance and labels have been checked.

### Metrics

Report EL-29 per-class IoU/Dice and derived EL-10 per-class and defect-only
IoU/Dice with class support and undefined values. Compare parameter count,
batch-1 GPU latency, throughput and peak memory using a consistent benchmark.

## Baselines

### Baseline Models

Planned: U-Net with ResNet-34, DeepLabV3+ and SegFormer-B0. A MobileNet-based
segmenter is planned but is not yet supported by the shared runner.

### Baseline Run Details

No fresh baseline runs for this workspace yet. See the
[baseline steps](baselines/README.md).

### Baseline Metrics

### Baseline Graphs and Predictions

## SolarVortex Lite

### Model Architecture

### Run Details

### Model Metrics

### Graphs and Predictions

### Ablation Studies

## Comparative Results

### Segmentation Accuracy

### Latency, Throughput, Parameters and Memory

### Error and Failure Analysis

## External Validation

Candidate: MSPS, subject to verifying provenance, overlap, access and compatible
defect-label mapping. Binary masks cannot be assumed to provide corrosion labels.

## Discussion and Limitations

The current grouped test split has no corrosion ground-truth pixels. It can
still reveal false-positive predictions but cannot establish corrosion recall.
Training has no native `belt_mark` pixels. Small class and module counts limit
the precision of per-class conclusions.

## Conclusion

## References
