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

## Results and decision

The [five-fold results](results/methods-v2/adaptive_summary.json) show
higher gridline F1 and lower crack F1 in all five folds, with little change
in their mean. The [working paper](../Segmentation/methods/paper.md)
records this trade-off. Before training again, run the
[saved-prediction diagnostic](../Segmentation/methods/README.md#completed-study-and-next-server-step)
to separate localisation, missed cracks, and false calls.