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
server. The new launcher uses a separate run directory.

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
context module to the detail model's stride-16 bottleneck. This tests whether
broader context helps distinguish defects from background and cell
structures. It has 135,155 parameters. It is an unverified hypothesis, not a
proven accuracy improvement; both existing variants and their saved
checkpoints remain compatible.

The [server launcher](../../ServerTerminalRun/temp.txt) prepares one run with
the detail run's loss, split, seed, batch size, learning rate, 50-epoch budget
and validation-CE checkpoint selection. It checks prior source and dataset,
runs tests and a batch-size-8 CUDA smoke test before training, and evaluates
only validation. It uses a new run directory and will not overwrite an
existing run or archive. No server result is available yet.
