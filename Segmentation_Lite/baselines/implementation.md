# Baseline implementation history

This is the running record of the segmentation-lite baseline workflow. Keep
completed observations separate from plans; update [the paper](../Paper.md)
when verified results or limitations change.

## Completed

- **Dataset and split:** BenchmarkELimages `dataset_20221008`; fixed
  `module_grouped` split, seed 42. The server audit found 1,863/74/72
  train/validation/test samples and no overlap by filename module number.
  Later review found that different numbers can identify the same physical
  module, so this split may leak; see
  [hidden module overlap](../Paper.md#hidden-module-overlap-and-five-folds).
  All three training-run audits match the earlier saved audit's content hashes.
  Training has no `belt_mark` pixels; the test split has no corrosion pixels.
  [Server audit](../../Segmentation/results/runs/audits/20261217T163636990170Z/dataset_audit.json).
- **Server preparation (2026-12-17):** the `raj` conda environment imported the
  required model libraries and completed a CUDA operation on the RTX PRO 4500
  Blackwell. All 23 unit tests passed; the three models passed batch-size-2
  GPU smoke tests. [Environment report](../../ServerTerminalRun/raj_diagnostics.txt).
- **Exploration (2026-12-17):** batch-size-8 GPU smoke tests passed, followed
  by 50 epochs each for U-Net/ResNet-34, DeepLabV3+/ResNet-34 and SegFormer-B0.
  All three runs completed. The script did not run held-out test evaluation.
  [Training log](../../ServerTerminalRun/baseline-training.log.2r3ssrDx).
- **Recorded results:** best checkpoints were selected by minimum validation
  cross-entropy, not maximum IoU. The epoch-level validation measurements and
  their limitations are summarized in [the paper](../Paper.md#baseline-metrics).
- **Validation (2026-12-18):** all three selected checkpoints evaluated
  successfully on the 74-image validation split; IoU and Dice matched their
  selected training epochs. Each evaluation saved 74 prediction masks and 20
  qualitative panels, plus per-class metrics and confusion matrices.
  [Validation log](../../ServerTerminalRun/baseline-validation.log.RzE70bio).
  The derived EL-10 crack IoU was below 0.10 for all three; all had zero
  native `belt_mark` IoU, a class absent from training. These are development
  observations, not held-out test results.
- **Prediction review (2026-12-18):** checked all 74 native prediction masks
  against the validation ground truth, independently reproducing each EL-29
  confusion matrix. Derived EL-10 crack pixel recall was 9.13% / 4.81% /
  11.86% for U-Net / DeepLabV3+ / SegFormer-B0. Examined matching qualitative
  examples and quantified the 20-panel subset; see the paper's
  [error analysis](../Paper.md#error-and-failure-analysis).
- **CE + Dice ablation (2026-12-18):** all three 50-epoch runs and their
  validation evaluations completed. Paired configurations differed only in
  loss, and dataset audits, source snapshots, recorded package versions and
  GPU matched. Crack recall increased for all three models, with precision
  decreases for U-Net and SegFormer. These are single-seed validation results.
  See the [comparison](../Paper.md#ce--dice-ablation) and
  [server log](../../ServerTerminalRun/ce-dice-training.log.KDzxmyi0).
- **False-positive review:** in all three CE + Dice validation reports,
  ground-truth background accounts for the largest share of derived EL-10
  false-positive crack pixels. A paired native-mask example and its counts are
  recorded in the [paper](../Paper.md#ce--dice-ablation).
- **Paired repeats (2026-12-18):** all 12 runs for training seeds 7 and 123
  completed and passed validation. Their configurations, data audits, source
  snapshots, recorded package versions and GPU match the corresponding
  seed-42 runs apart from training seed. CE + Dice improved crack recall in all
  nine model/seed pairs, while mean crack precision decreased for each model.
  See the [three-seed comparison](../Paper.md#three-seed-validation-comparison)
  and [server log](../../ServerTerminalRun/baseline-repeats.log.SqG7NY5A).
- **Lite candidate (2026-12-18):** implemented a separate compact
  encoder-decoder and added it to the shared runner. Local model and
  training/validation integration tests passed.
- **First Lite run (2026-12-18):** the 25 server tests, batch-size-8 CUDA
  smoke test, 50 training epochs and validation completed. The selected
  epoch-49 report and all 74 native prediction masks were verified against
  the recorded metrics and hash-matched validation labels. The candidate had
  lower defect mIoU, crack recall and crack precision than the three
  seed-42 CE + Dice baselines; see the
  [results](../Paper.md#model-metrics) and
  [server log](../../ServerTerminalRun/solar-vortex-lite.log.vFQ48HRc).
- **Lite detail revision (2026-12-18):** added an optional full-resolution
  detail path while preserving the original `plain` variant. Local tests and
  a strict v1 source-snapshot compatibility check passed.
- **Lite detail run (2026-12-18):** 27 server tests, the batch-size-8 CUDA
  smoke test, all 50 epochs and validation completed. Saved configuration
  differs from Lite v1 only in variant; audits, package versions and GPU
  match. Validation defect mIoU and crack precision/recall improved, but
  crack false positives increased and surface-anomaly IoU declined. All 74
  saved native masks reproduce the EL-29 confusion matrix against hash-matched
  validation labels. See the [paper](../Paper.md#model-metrics) and
  [server log](../../ServerTerminalRun/solar-vortex-lite-detail.log.vdRPX3sP).
- **Lite error review (2026-12-18):** the derived validation confusion matrix
  shows many crack and surface-anomaly pixels predicted as background, and
  many inactive pixels predicted as module furniture. Native-mask errors are
  concentrated in some images; see the
  [review](../Paper.md#detail-model-error-review). The results do not prove
  the cause or generalize beyond this split.
- **Lite detail + context revision (2026-12-18):** added an optional
  stride-16 context module to the detail variant. Local tests, a real-data CPU
  smoke test and strict compatibility checks against both prior source
  snapshots passed.
- **Lite detail + context run (2026-12-18):** 29 server tests, the
  batch-size-8 CUDA smoke test, 50 epochs and validation completed. Saved
  configuration differs from the detail run only in variant; audits,
  package versions and GPU match. Defect mIoU and crack precision increased,
  while crack and gridline recall decreased. All 74 saved native masks
  reproduce the EL-29 confusion matrix against hash-matched validation
  labels. See the [paper](../Paper.md#model-metrics) and
  [server log](../../ServerTerminalRun/solar-vortex-lite-detail-context.log.UhcYuu9H).
- **Focused-loss motivation:** context validation predicts 18,371 of 28,252
  crack pixels and 74,894 of 94,126 gridline pixels as background. One
  additional Lite experiment quadrupled native crack,
  crack-at-ribbon-edge and gridline CE contributions; Dice, architecture,
  training settings and unweighted validation-CE selection remain unchanged.
- **Lite focused-loss run (2026-12-22):** 31 server tests, the batch-size-8
  CUDA smoke test, 50 epochs and validation completed. Configuration differs
  from detail-context only in loss; audits, package versions, CUDA runtime and
  GPU match. Defect mIoU, crack recall and gridline recall increased, while
  crack and gridline false positives also increased. All 74 saved native
  masks reproduce the EL-29 confusion matrix against hash-matched validation
  labels. See the [paper](../Paper.md#model-metrics) and
  [server log](../../ServerTerminalRun/solar-vortex-lite-focus.log.K8EvSukd).
- **Lite Optuna search (2026-12-24):** 270 trials in 48 hours, 86 completed and
  184 pruned, with no errors in the log. The best trial raised validation defect
  mIoU from 0.2723 to 0.3162, still below DeepLabV3+ (0.3964). No trial after
  number 38 scored higher. This is one training seed on a repeatedly used
  validation split. See the [paper](../Paper.md#balanced-optuna-search) and
  [server log](../../ServerTerminalRun/solar-vortex-lite-optuna.log.8yPimCsf).
- **Capacity study (2026-12-24):** all nine 50-epoch runs completed and passed
  validation. Pretrained Lite-MNV3-S (1.22M parameters) nearly matched pretrained
  DeepLabV3+/ResNet-34 (22.4M) on defect mIoU: 0.4218 against 0.4243. With the same
  encoder, Lite's decoder beat DeepLabV3+'s on crack/gridline F1, but the overall
  defect difference was not conclusive. This is one training seed. See the
  [paper](../Paper.md#capacity-and-initialization-study) and
  [server log](../../ServerTerminalRun/solar-vortex-lite-capacity.log.sGKNObbt).
- **Crack error review (2026-12-24):** most false crack pixels lie within 3 pixels of a
  real crack, while many cracks are missed completely. See the
  [paper](../Paper.md#where-false-and-missed-cracks-occur).
- **Label review (2026-12-24):** crack labels are thinner than the visible dark lines
  (median 2.5 against 4 px), and 8 of 623 training and validation masks are misaligned,
  two of them in validation. Neither the dataset nor the split was changed. See
  [crack label width](../Paper.md#crack-label-width) and
  [misaligned masks](../Paper.md#misaligned-label-masks).
- **Three-seed confirmation (2026-12-25):** all 17 runs completed without errors. On
  crack/gridline F1, U-Net++ (0.490) beat Lite-MNV3-L (0.472), which beat DeepLabV3+
  (0.404-0.410), for every seed. Selecting checkpoints by lowest validation CE
  exaggerated Lite's lead over DeepLabV3+; averaged over the last 10 epochs it falls
  from 0.067 to 0.025 with the same encoder. Lite-MNV3-S was unstable. See the
  [paper](../Paper.md#three-seed-confirmation-of-pretrained-models) and
  [server log](../../ServerTerminalRun/solar-vortex-lite-confirm.log.wZ1fBvcs).
- **Leakage-safe folds (2026-12-25):** found repeated photographs of the same modules under
  different filename numbers, and five more misaligned masks (13 in total). Built five
  frozen folds from 332 merged groups and added final-epoch evaluation to the runner.
  All 42 local tests passed. See the
  [paper](../Paper.md#hidden-module-overlap-and-five-folds).
- **Five-fold results (2026-12-26):** all 20 runs completed at epoch 50.
  Verified the configurations, epoch histories, fold membership and archived
  reports; reproduced the fixed scorer's outputs from the saved predictions
  and both launcher CSVs from the test confusion matrices. See the
  [server log](../../ServerTerminalRun/solar-vortex-folds.log.0E9CRNEa) and
  [comparison](../Paper.md#segmentation-accuracy). Results are in `7505d61`;
  `db8640b0` contains the scoring protocol but no results.
- **Controlled module overlap (2026-12-26):** all 20 runs completed at
  epoch 50. Verified matching test membership and training counts by source
  within each pair; reproduced the [summary](../analysis/leakage_v1_summary.json)
  from the saved predictions in `687c946`. Adding one related training cell
  per eligible module increased pooled thin F1 by 0.0055 for Lite-MNV3-L and
  0.0089 for DeepLabV3+/MNV3-L on the 198 aligned exposed test cells, with
  mixed effects across folds. See the [protocol and results](../Paper.md#controlled-module-overlap)
  and [server log](../../ServerTerminalRun/solar-vortex-leakage.log.3tYSDB5X).
- **Unseen-source holdouts (2026-12-27):** all 12 runs completed at epoch 50.
  Verified each training and test split and its content hashes; reproduced the
  [summary](../analysis/source_v1_summary.json) from the predictions in
  `dccb5da`. U-Net++ led on thin F1 for CSIR, ARTS and CFVS. Lite beat
  the same-encoder DeepLabV3+ only on ARTS. See the
  [protocol and results](../Paper.md#unseen-source-holdouts) and
  [server log](../../ServerTerminalRun/solar-vortex-source.log.a6nFMFdK).

## Artifacts and source

The curated [exploration archive](results/lite-explore-ce-b8-seed42/) contains
the recorded settings, environment, dataset audits, epoch histories, selected
validation details, model parameter counts, graphs, and a shared snapshot of
the Python source used in these three runs. All three original source snapshots
were identical when archived. The live shared runner is
[training/run.py](../../Segmentation/training/run.py), with its model
definitions in [training/models.py](../../Segmentation/training/models.py).
The [server launcher](../../ServerTerminalRun/temp.txt) prepares the five-fold
evaluation. The three-seed launcher is preserved in commit `6fff562`. The capacity launcher is
preserved in commit `d10a3f5` and the Optuna launcher in commit `10b8bea`. The completed repeat
workflow is recorded in its server log; training and validation commands are
recorded in each run's environment.

Original run directories remain authoritative for complete `history.json`,
exact `splits.json`, checkpoints, original prediction masks and qualitative
panels. Curated validation metrics and graphs are in each model's archive:

- [U-Net/ResNet-34](../../Segmentation/results/runs/unet-resnet34/lite-explore-ce-b8-seed42/)
- [DeepLabV3+](../../Segmentation/results/runs/deeplabv3plus/lite-explore-ce-b8-seed42/)
- [SegFormer-B0](../../Segmentation/results/runs/segformer-b0/lite-explore-ce-b8-seed42/)

The [CE + Dice archive](results/lite-explore-cedice-b8-seed42/) contains its
source, settings, histories and validation results. Original CE + Dice runs:
[U-Net](../../Segmentation/results/runs/unet-resnet34/lite-explore-cedice-b8-seed42/),
[DeepLabV3+](../../Segmentation/results/runs/deeplabv3plus/lite-explore-cedice-b8-seed42/)
and [SegFormer-B0](../../Segmentation/results/runs/segformer-b0/lite-explore-cedice-b8-seed42/).
Their ignored checkpoints are not in this checkout. The server loaded the best
checkpoints during evaluation; preserve and back up those files there.

The [repeat archive](results/lite-repeats-split42/) contains compact reports
for all 12 runs. Their complete epoch JSON, prediction masks and ignored
checkpoints remain in the original server run directories; preserve backups.

The existing checkpoints use Git LFS and are large. Preserve them in the
original runs rather than duplicating them in the curated archive. For new
runs, create a distinct archive directory, retain the original artifacts, and
record source provenance, parameters, logs, graphs, metrics and any missing
artifacts here and in the paper. Do not copy source snapshots as shared unless
they have been verified identical. Review output for sensitive paths before
sharing or committing it.

## Next steps

The target is a paper at ICIP 2027, due 31 March 2027. See the
[revised research direction](../../RESEARCH_AND_PUBLISHING_ROADMAP.md#revised-direction-december-2026)
and [publication targets](../../PUBLICATION_TARGETS.md).

1. Share the [ICIP evaluation draft](../ICIP_Draft.md) with the supervisor.
   Teacher-student training and new architectures are future work, not
   requirements for this manuscript.
2. Run `bash ServerTerminalRun/temp.txt source-matched` on the GPU server.
   The launcher checks and reuses the six unseen-source runs and saved
   predictions for Lite-MNV3-L and U-Net++ from `dccb5da`. It trains one
   new model per architecture, source and frozen fold (30 runs). For each
   new run, replace a fixed random sample of other-source training originals
   with all eligible target-source originals from the other four folds.
   The training count per arm stays at 459 (CSIR), 493 (ARTS), or 495
   (CFVS); neither arm uses pre-made augmentations or known misaligned
   training masks. Both arms score the same target-source originals, with
   test modules held out in both.

   Pool thin F1 by source and report matched-minus-unseen differences with
   paired test-module bootstrap intervals. This compares five fitted models
   per architecture and source against one unseen-source fit; it does not
   match training class balance or isolate the effect of imaging conditions.
   The intervals do not measure training-seed variation. Push the log,
   new run folders, and `Segmentation_Lite/analysis/source_matched_v1_summary.json`.
3. Decide whether [MSPS](../../DATASETS_GUIDE.md#23-msps--external-production-line-segmentation-validation)
   is usable by 17 January 2027. If needed, regenerate the CPU audit with
   `bash ServerTerminalRun/temp.txt msps-audit`; push the log and
   `Segmentation_Lite/analysis/msps_audit_v1.json`, not the ZIP. Use MSPS
   only if the split-count discrepancy and capture overlap are resolved and
   the binary mapping can be fixed before scoring. Otherwise keep the paper
   focused on BenchmarkELimages and state the single-dataset limitation.

Do not delete or overwrite prior results when cleaning or reorganizing. New
experiments need distinct run names; interrupted runs require inspection of
their status and checkpoints before resuming.

The repeat launcher saved no new qualitative panels and did not evaluate the
held-out test set.
