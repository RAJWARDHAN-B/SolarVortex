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
latency or memory use, and accuracy is not yet known. This is a starting point,
not a claim of novelty or a finished model.

## First server experiment

After transferring the current changes to the server, from the repository root
run:

```bash
bash ServerTerminalRun/temp.txt
```

The script checks the baseline dataset and environment, runs tests and a
batch-size-8 CUDA smoke test, then trains **one** Lite model for 50 epochs using
CE + Dice, seed 42, split seed 42, and minimum-validation-CE checkpoint
selection. These settings match the corresponding U-Net baseline; the loss is
an exploratory choice informed by crack recall, not a final protocol. It
evaluates validation only and saves a compact report, source, settings, plots
and 20 qualitative panels here under `results/`. Full predictions and
checkpoints remain in the original server run directory. Back those up.

The script stops on failure and refuses to overwrite an existing run. If it
stops, share its log before trying again. No held-out test is run. Compare
accuracy, false positives, latency and memory with the saved baselines before
making performance claims. A MobileNet comparison remains future work.
