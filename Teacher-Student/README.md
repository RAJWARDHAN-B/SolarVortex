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
