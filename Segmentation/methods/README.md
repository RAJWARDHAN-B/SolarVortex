# EL segmentation server experiments

Keep the labelled BenchmarkELimages release at
`Segmentation/data/BenchmarkELimages/dataset_20221008/` on the server
([dataset setup](../README.md)). Each experiment gets its own byte-for-byte
copy of the original image/mask pairs, without the pre-generated augmentations.
The source is not modified; reruns compare the copy against the source rather
than overwriting it. The dataset copies and results are ignored by Git.

From the server repository root, in tmux:

```bash
# Optional: run CPU tests and a one-epoch CUDA smoke run per arm, without scoring the test set.
bash ServerTerminalRun/methods.sh check

# Full run: all five teacher–student folds first, then TopoEL-Seg, then Adaptive EL-Seg.
bash ServerTerminalRun/methods.sh all
```

The launcher uses the `raj` conda environment, requires CUDA with bfloat16 and
at least 30 GiB free, and may download ImageNet encoder weights if not cached.
Each standalone launcher can also run its own group independently. The code
and [frozen fold manifest](folds_v2.json) are shared; the data, logs, checkpoints,
and predictions are not. Adaptive and Topo each train their own plain U-Net
control, so the full run contains 45 arm/fold runs.

Fold *k* is held out for testing, the next fold is validation, and the other
three are training. The same module groups are held out in all three projects.
The known misaligned masks are excluded from training and validation and
reported both with and without them at test time. Full runs use 50 epochs and
the final checkpoint. Scoring pools held-out predictions and computes paired
confidence intervals over module groups, with crack/gridline F1 as the primary
measure.

Rerun the same command to resume. Each project keeps smoke checkpoints under
`results/smoke-v2/` and full runs and pooled summaries under `results/methods-v2/`.

## Completed study and saved-run audit

The [working paper draft](paper.md) interprets the five-fold results in
`9d318d6` and the completed [saved-run audit](../../Adaptive%20EL-Seg/results/methods-v2/adaptive_diagnostics.json)
in `38b907be`. To reproduce the CPU-only audit on the server:

```bash
cd /home/user/SolarVortex/Segmentation &&
report="../Adaptive EL-Seg/results/methods-v2/adaptive_diagnostics.json" &&
conda run --no-capture-output -n raj python -m methods.diagnose \
    > "$report.tmp" &&
mv -- "$report.tmp" "$report"
```

The report compares the two plain SolarUNet runs' configs, data digests,
partitions, saved code, and recorded environments. It lists differing
environment fields without exporting their values. It also reports EL-10
defect precision and recall and two-pixel crack precision and recall for
Adaptive versus its own control, with aligned-mask results broken down by
fold and source, and includes each saved training plan. It reads saved
test predictions; it does not train, change checkpoints, or require a GPU.
An empty audit means the recorded
inputs match, not that it has explained the baseline score difference.

## Adaptive weight-floor follow-up

From the repository root on the GPU server, in tmux:

```bash
git pull --ff-only && bash ServerTerminalRun/temp.sh
```

Keep the existing Adaptive dataset and ten seed-42 `unet-fixed` and `adaptive`
checkpoints in `results/methods-v2/`. The launcher checks these and the GPU,
runs a one-epoch smoke check, then trains 35 runs (roughly 10 hours, plus
scoring). It trains both controls at seeds 43 and 44 and the new
`adaptive-weight-floor` arm at seeds 42, 43 and 44, across all five folds.
The new arm changes only the planned cross-entropy weights for `crack`,
`crack_rbn_edge`, and `gridline`, setting a minimum of 4× at each
supervision scale. All other settings and the final-epoch rule stay fixed.

The report pools validation pixels across all five folds within each seed
before computing scores. It treats the original Adaptive trade-off as
repeated if crack F1 is lower and gridline F1 higher than fixed U-Net in
every seed. The weight floor passes if exact crack recall rises versus
unmodified Adaptive in all three seeds, by at least **1 percentage point on
average**, without lowering average thin F1. Seed means are equally
weighted; this is a descriptive decision rule, not a significance test.
The same benchmark motivated the ablation and each validation fold is
another run's test fold. This is a development result, not independent
evidence of an improvement.

Rerun the same command to resume from the last saved epoch. The launcher
writes logs and the JSON under `Adaptive EL-Seg/results/weight-floor-v1/`,
commits only `adaptive_followup.json`, and never pushes. After `COMPLETE`,
run `git push`. The original checkpoints and the old
[temp.txt launcher](../../ServerTerminalRun/temp.txt) are unchanged.
