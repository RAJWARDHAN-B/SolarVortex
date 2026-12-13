# Segmentation Lite

Workspace for fresh lightweight EL defect segmentation experiments.

- [baselines/](baselines/): baseline experiment plans and settings.
- [SolarVortex_Lite/](SolarVortex_Lite/): proposed model design and ablations.

Reuse the dataset loader, training runner, and evaluator in [Segmentation/](../Segmentation/).
The dataset remains in `Segmentation/data/`, and runs use the existing
`Segmentation/results/runs/` location with distinct run names. See the
[server run guide](../Segmentation/how_to_run.md) for the current workflow.

The primary dataset is BenchmarkELimages `dataset_20221008`. The current runner
trains on native labels and reports derived groups; see the
[segmentation documentation](../Segmentation/README.md) for its split and metric
policies. Confirm the experiment protocol before starting fresh benchmark runs.
