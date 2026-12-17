# Exploratory baseline artifact archive

Run: `lite-explore-ce-b8-seed42`, split and training seed 42, batch size 8.
All three models completed 50 epochs. See the
[implementation history](../../implementation.md) and
[paper](../../../Paper.md#baseline-metrics) for protocol and interpretation.

- [Shared source snapshot](source/): copied from the U-Net run after verifying
  that the three run snapshots were identical.
- [U-Net/ResNet-34](unet-resnet34/), [DeepLabV3+](deeplabv3plus/) and
  [SegFormer-B0](segformer-b0/): copied configurations, environments, audits,
  epoch-level CSV histories, best-validation details, parameter counts, status
  and training plots. Each contains a timestamped validation directory with
  metrics, per-image reports, per-class scores and confusion matrices.

These are archival copies, not live-synchronized outputs. Complete per-epoch
JSON, split manifests and large Git LFS checkpoints remain in the original
run directories linked from the implementation history. The 74 prediction masks
and 20 panels per model remain in the original validation directories, linked
from the [paper](../../../Paper.md#baseline-graphs-and-predictions), rather than
being duplicated here.
