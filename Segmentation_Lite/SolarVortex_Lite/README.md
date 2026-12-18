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

The [server launcher](../../ServerTerminalRun/temp.txt) is prepared for one
new detail-variant run, with the same loss, seed, split, learning rate, batch
size, epoch budget and checkpoint-selection rule as v1. After committing and
pushing the changes, pull them on the server and run from the repository root:

```bash
bash ServerTerminalRun/temp.txt
```

The launcher verifies the original run and dataset, runs tests and a
batch-size-8 CUDA smoke test before training, and evaluates validation only.
It stops on errors and refuses to overwrite either new run or archive. Its
results are not yet available; share the log if anything fails. Latency,
memory and a MobileNet comparison remain future work.
