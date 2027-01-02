# Teacher–Student EL segmentation

Trains a fresh U-Net++/ResNet-34 teacher and three SolarVortex-Lite students per
fold: supervised only, standard distillation, and thin-defect-weighted
distillation. These runs use labelled data only.

From the repository root on the GPU server, in tmux:

```bash
bash Teacher-Student/run.sh
```

The launcher creates `dataset/dataset_20221008/` here from the server's
labelled BenchmarkELimages release. Checkpoints, logs and `teacher_summary.json`
are written under `results/`. See the [server protocol](../Segmentation/methods/README.md).

## Results and decision

In the [five-fold results](results/methods-v2/teacher_summary.json), thin
weighting recovered the thin-F1 loss from standard distillation, but did
not clearly beat the supervised student and increased thin-defect false
positives on metallisation and borders. Keep the supervised student as
the default and report distillation as an ablation in the
[working paper](../Segmentation/methods/paper.md).
