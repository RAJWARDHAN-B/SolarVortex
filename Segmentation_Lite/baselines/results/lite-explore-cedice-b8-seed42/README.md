# CE + Dice exploratory artifact archive

The three `lite-explore-cedice-b8-seed42` runs completed 50 epochs each.
See the [implementation history](../../implementation.md) and
[paper](../../../Paper.md#ce--dice-ablation) for the paired protocol and
validation comparison.

- [Shared source snapshot](source/): copied from the U-Net run after verifying
  that all three source snapshots match each other and their CE baselines.
- [U-Net/ResNet-34](unet-resnet34/), [DeepLabV3+](deeplabv3plus/) and
  [SegFormer-B0](segformer-b0/): copied configurations, environments, audits,
  epoch histories, selected-validation details, parameter counts, status,
  training plots and validation metrics and graphs.

These are archival copies, not live-synchronized outputs. The original run
directories contain complete epoch JSON, split manifests, prediction masks and
qualitative panels; see the links in the implementation history. CE + Dice
checkpoints were excluded by Git ignore and are not present in this checkout.
The server loaded the best checkpoints for validation; preserve and back up
those server files before any cleanup.
