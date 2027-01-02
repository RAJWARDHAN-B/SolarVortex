# TopoEL-Seg

Compares a plain SolarUNet with a parameter-matched gate control and an
image-derived lattice model. The latter uses row/column profiles, residuals,
and edge distance, with auxiliary structural supervision during training.

From the repository root on the GPU server, in tmux:

```bash
bash TopoEL-Seg/run.sh
```

The launcher creates `dataset/dataset_20221008/` here from the server's
labelled BenchmarkELimages release. Checkpoints, logs and `topo_summary.json`
are written under `results/`. See the [server protocol](../Segmentation/methods/README.md).

## Results and decision

The [five-fold results](results/methods-v2/topo_summary.json) do not show a
clear thin-F1 or structure-specific false-positive improvement over the
plain control. Keep this as a controlled negative result in the
[working paper](../Segmentation/methods/paper.md). A future geometry study
should separate lattice inputs from auxiliary supervision.