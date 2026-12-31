# Adaptive EL-Seg

Compares a plain SolarUNet with a pipeline that plans class weighting, image
sampling, augmentation, and deep supervision from each fold's training data
only. This experiment covers BenchmarkELimages, not cross-dataset validation.

From the repository root on the GPU server, in tmux:

```bash
bash "Adaptive EL-Seg/run.sh"
```

The launcher creates `dataset/dataset_20221008/` here from the server's
labelled BenchmarkELimages release. Checkpoints, logs and `adaptive_summary.json`
are written under `results/`. See the [server protocol](../Segmentation/methods/README.md).