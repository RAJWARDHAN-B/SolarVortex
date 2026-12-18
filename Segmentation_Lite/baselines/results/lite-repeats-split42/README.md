# Paired training-seed repeats

The 12 runs use training seeds 7 and 123, both CE and CE + Dice, and three
models. The module-grouped split seed remains 42. Each run contains its source
snapshot, configuration, audit, epoch CSV, selected-validation details,
training plots and validation metrics.

- [U-Net/ResNet-34](unet-resnet34/)
- [DeepLabV3+](deeplabv3plus/)
- [SegFormer-B0](segformer-b0/)

The [paper](../../../Paper.md#three-seed-validation-comparison) compares these
with the earlier seed-42 runs. The [server log](../../../../ServerTerminalRun/baseline-repeats.log.SqG7NY5A)
records successful completion. These validation results are exploratory;
they are not held-out test results.

The original server run directories retain the complete epoch JSON, prediction
masks and ignored checkpoints. Those files were not included in this archive;
preserve and back them up on the server.
