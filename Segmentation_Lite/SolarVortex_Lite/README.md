# SolarVortex Lite

## First candidate

The scratch-initialized `solar-vortex-lite` is a small grayscale
encoder-decoder with depthwise-separable convolutions, four encoder stages
(32, 64, 128 and 192 channels), and three decoder stages with skip connections.
It produces 29 native-class logits at the input size. Its source is
[solar_vortex_lite.py](../../Segmentation/models/custom/solar_vortex_lite.py);
the shared runner snapshots this source with each run.

The candidate has 100,902 parameters with 29 classes, compared with 3,721,597
for the recorded SegFormer-B0 baseline. Fewer parameters do not establish lower
latency or memory use. This is a starting point, not a claim of novelty or a
finished model.

## First server experiment

The first 50-epoch run completed successfully. Its selected epoch 49 reached
0.1910 derived EL-10 defect mIoU, 18.92% crack recall and 16.28% crack
precision on validation. The corresponding seed-42 CE + Dice baselines
performed better on all three metrics; see the [paper](../Paper.md#model-metrics)
for the comparison and its limitations.

The [server log](../../ServerTerminalRun/solar-vortex-lite.log.vFQ48HRc)
records the checks, tests, batch-size-8 CUDA smoke test, training and
validation. No held-out test evaluation was run.

The [archive](results/lite-v1-cedice-b8-seed42/) contains source, settings,
plots, validation metrics and 20 qualitative panels. All 74 native
predictions are also present in the
[original run](../../Segmentation/results/runs/solar-vortex-lite/lite-v1-cedice-b8-seed42/).
Ignored checkpoints were not pulled here; preserve and back them up on the
server. Later launchers use separate run directories.

## Detail-branch candidate

The `detail` variant keeps the v1 encoder, decoder and logits and adds a
full-resolution branch. It reuses SolarUNet's intensity, Sobel magnitude and
Laplacian features, combines them with upsampled semantic features, and adds
half of the resulting detail logits to the original logits. This tests whether
preserving fine spatial detail helps; it might instead amplify texture and
false positives. The variant has 103,091 parameters. The original `plain`
variant remains compatible with its saved checkpoint.

The detail-variant run completed with the same loss, seed, split, learning
rate, batch size, epoch budget and checkpoint-selection rule as v1. At its
selected epoch 50, validation defect mIoU improved from 0.1910 to 0.2253,
crack recall from 18.92% to 25.69%, and crack precision from 16.28% to
20.18%. Total false-positive crack pixels increased from 27,495 to 28,713,
and surface-anomaly IoU declined. These are single-seed validation results.

The [server log](../../ServerTerminalRun/solar-vortex-lite-detail.log.vdRPX3sP)
records 27 passing tests, the batch-size-8 CUDA smoke test, training and
validation. No held-out test evaluation was run.

The [archive](results/lite-detail-cedice-b8-seed42/) contains source,
settings, plots, validation metrics and 20 qualitative panels. All 74 native
prediction masks are in the
[original run](../../Segmentation/results/runs/solar-vortex-lite/lite-detail-cedice-b8-seed42/).
Ignored checkpoints were not pulled here; preserve and back them up on the
server. Latency, memory and a MobileNet comparison remain future work.

## Detail + context candidate

The `detail-context` variant adds a small local, dilated and row/column
context module to the detail model's stride-16 bottleneck. It has 135,155
parameters; both earlier variants and their saved checkpoints remain
compatible.

The 50-epoch run completed using the detail run's loss, split, seed, batch
size, learning rate and validation-CE checkpoint selection. At selected epoch
49, validation defect mIoU improved from 0.2253 to 0.2366 and crack precision
from 20.18% to 30.95%, while crack recall fell from 25.69% to 24.84% and
gridline recall from 22.49% to 15.77%. These are single-seed validation
results, not held-out test results.

The [server log](../../ServerTerminalRun/solar-vortex-lite-detail-context.log.UhcYuu9H)
records 29 passing tests, the batch-size-8 CUDA smoke test, training and
validation. The [archive](results/lite-detail-context-cedice-b8-seed42/)
contains source, settings, plots, validation metrics and 20 qualitative
panels; all 74 native prediction masks are in the
[original run](../../Segmentation/results/runs/solar-vortex-lite/lite-detail-context-cedice-b8-seed42/).
Ignored checkpoints were not pulled here; preserve and back them up on the
server.

## Focused-loss run

This detail-context experiment kept its architecture and settings but
quadrupled the cross-entropy contribution of native crack, crack-at-ribbon-edge
and gridline target pixels. Dice and checkpoint selection by unweighted
validation CE remain unchanged. The added loss component is recorded as
`focus_ce`.

The 50-epoch run completed and selected epoch 48. Compared with detail +
context, validation defect mIoU improved from 0.2366 to 0.2723, crack recall
from 24.84% to 36.88% and gridline recall from 15.77% to 41.05%. Crack
precision fell from 30.95% to 27.46%, and crack false-positive pixels rose
from 15,654 to 27,530. These are single-seed validation results, not
held-out test results.

The [server log](../../ServerTerminalRun/solar-vortex-lite-focus.log.K8EvSukd)
records 31 passing tests, the batch-size-8 CUDA smoke test, training and
validation. The [archive](results/lite-detail-context-focus-cedice-b8-seed42/)
contains source, settings, plots, validation metrics and 20 qualitative
panels; all 74 native prediction masks are in the
[original run](../../Segmentation/results/runs/solar-vortex-lite/lite-detail-context-focus-cedice-b8-seed42/).
Ignored checkpoints were not pulled here; preserve and back them up on the
server. The new search uses a separate directory and will not overwrite this
run.

## Optuna search

The Optuna launcher, now preserved in commit `10b8bea`
(`git show 10b8bea:ServerTerminalRun/temp.txt`), ran a 48-hour
single-worker search of learning rate, focused CE weight and Dice weight.
It ranks each trial's minimum-validation-CE checkpoint by the mean EL-10
crack and gridline F1, with pruning of weaker trials. It trains only Lite,
uses validation rather than held-out test performance, and does not guarantee
a better model. Review the other defect classes as well: they are recorded but
not part of the score.

The summary is updated after each trial in
`results/lite-optuna-balanced-v1/summary.json`. The ignored server study
directory `Segmentation/results/optuna/lite-balanced-v1/` contains the SQLite
database, full trial histories, source snapshots and checkpoints; back it up.
If interrupted, first verify no study process is running, then use
`bash ServerTerminalRun/temp.txt --resume` from commit `10b8bea`. Resume keeps
the original deadline and refuses changed source, dataset, environment or
protocol. The capacity-study commit changes hashed Python source, so do not
pull it on the server until `summary.json` reports `"status": "stopped"`. A
crashed trial is marked failed and kept; it is not resumed mid-epoch.
See the [paper](../Paper.md#balanced-optuna-search) for the protocol
and limitations.

The study finished on 2026-12-24 after 270 trials. Its best recipe (learning
rate 0.000184, additional focused CE weight 4.80, Dice weight 1.64) raised
validation defect mIoU from 0.2723 to 0.3162 and the mean crack/gridline F1 from
0.3425 to 0.3816. This is one training seed and the best of many trials, so
repeat it with seeds 7 and 123 before relying on it.

## Capacity study

The original Lite has 135,155 parameters, about 0.6% of
DeepLabV3+/ResNet-34. Three larger candidates in
[solar_vortex_lite_v2.py](../../Segmentation/models/custom/solar_vortex_lite_v2.py)
keep its detail branch and context module:

| Runner name | Encoder | Parameters (detail + context) |
|---|---|---:|
| `solar-vortex-lite-m` | GroupNorm inverted residual, scratch only | 1,110,002 |
| `solar-vortex-lite-mnv3s` | MobileNetV3-Small, scratch or ImageNet | 1,222,634 |
| `solar-vortex-lite-mnv3l` | MobileNetV3-Large, scratch or ImageNet | 3,350,906 |

The capacity launcher, preserved in commit `d10a3f5`, trained these and
DeepLabV3+ with MobileNetV3-Large and ResNet-34 controls, from scratch and
with ImageNet weights where available: nine runs using the focused-loss
recipe unchanged. It refused to start until the Optuna summary reports
`stopped`, unless `--allow-unfinished-optuna` was given deliberately. It
checked the dataset, environment, original-Lite and loss reproducibility,
tests and CUDA smoke tests before training. Expect about 15-25 minutes per
run.

Each completed run is evaluated on validation and archived to
`results/lite-capacity-focus-b8-seed42/<model>-<initialization>/` with six
qualitative panels. `comparison.csv` there compares EL-10 defect mIoU with
the focused Lite and CE + Dice baselines, plus preliminary batch-1 FP32 GPU
latency. Rerunning the launcher skips archived runs and resumes interrupted
ones from `last.pt`. A pretrained run is skipped, not substituted, if its
weights cannot be downloaded. No held-out test evaluation is run. See the
[paper](../Paper.md#capacity-and-initialization-study) for the
protocol.

**Result (2026-12-24, one seed):** all nine runs completed. ImageNet-pretrained
Lite-MNV3-S reached 0.4218 validation defect mIoU with 1.22M parameters, against
0.4243 for pretrained DeepLabV3+/ResNet-34 with 22.4M. Lite-MNV3-L had the best
mean crack/gridline F1 of the nine (0.4730). Lite was slower per image on the GPU.
Files are in [the archive](results/lite-capacity-focus-b8-seed42/).

## Three-seed confirmation

The current [server launcher](../../ServerTerminalRun/temp.txt) repeated the
pretrained models with seeds 7 and 123 and added pretrained DeepLabV3+ and U-Net++
baselines: 17 runs. It wrote `per_seed.csv`, `summary.csv` and `speed.csv` to
`results/lite-confirm-pretrained-b8/`.

**Result (2026-12-25):** all runs completed. Lite-MNV3-L is the main Lite candidate. It
beat DeepLabV3+ on cracks and gridlines for every seed, but U-Net++ was better still.
Part of its lead over DeepLabV3+ came from the checkpoint rule. Lite-MNV3-S was
unstable across seeds. See the
[paper](../Paper.md#three-seed-confirmation-of-pretrained-models).
