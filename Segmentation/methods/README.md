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

## Completed study and next server step

The [working paper draft](paper.md) interprets the five-fold results in
`9d318d6`. The next step is a CPU-only audit of the saved runs. On the
server, after pulling the revision containing the diagnostic:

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

If the crack recall gap persists at two pixels across sources, investigate
missed crack structure. If the gap largely disappears at two pixels, inspect
localisation and label width first. A precision drop with stable recall
instead points to excess false calls. Treat these as diagnostic leads, not a
way to pick a recipe on the test set. Compare any candidate with a matched
fixed recipe on development folds, then use additional seeds and an
independent, audited dataset with a label mapping fixed before scoring.
