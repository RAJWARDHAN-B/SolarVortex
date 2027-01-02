# When Thin-Defect Scores Hide Trade-offs: A Grouped Evaluation of Electroluminescence Segmentation

## Abstract

Cracks and broken gridlines in photovoltaic cell electroluminescence (EL)
images are thin, and a single summary score can hide changes in how well a
model detects each defect. We evaluate three interventions on 695 labelled
BenchmarkELimages cells in five module-grouped folds: pixelwise
teacher–student distillation, a detail gate conditioned on image-derived
lattice features, and a training recipe planned from each fold's training
data. Thin-weighted distillation improved over standard distillation by
1.77 thin-F1 points (paired 95% bootstrap interval: 0.85 to 2.46), but
did not clearly improve over the supervised student and increased its false
thin-defect predictions on labelled metallisation and borders. The tested
lattice model showed no clear advantage over plain U-Net. Adaptive training
improved gridline F1 by 1.11 points but reduced crack F1 by 0.99 points; the
aggregate thin F1 changed by only 0.06 points. These results describe the
tested recipes on one benchmark at one training seed, not a general ranking
of the methods. They show why exact and tolerance-aware crack scores,
gridline scores, and structure-specific errors should be reported together.

## 1. Introduction

EL imaging reveals defects in photovoltaic cells that can be difficult to
see in visible-light inspection. Pixelwise segmentation can distinguish
defects from normal structures such as busbars and ribbons, but small
localisation errors have an outsized effect on pixel overlap for narrow
features. The two thin categories in this study also have different shapes:
a crack may cross the cell or run along a ribbon edge, whereas a broken
gridline follows the cell's finger pattern. An apparent gain on one category
may therefore mask a loss on the other.

We compare three ways to address these problems: weighting the teacher
signal toward thin classes, providing a model with row and column structure,
and adjusting the training recipe to measured dataset characteristics.
Each is evaluated against its own control. The purpose is to identify which
errors change under the tested recipes, not to claim a new best model.

## 2. Related work

Pratt et al. [1] established a detailed supervised EL segmentation benchmark.
Torpey et al. [2] studied supervised, self-supervised, and semi-supervised
pretraining on related EL data, and Jha et al.'s PV-S3 [3] used labelled and
unlabelled EL images for semi-supervised segmentation. Our distillation arms
use labelled cells only, so they do not test annotation efficiency or compete
directly with those semi-supervised protocols. We use the softened
teacher-output approach of Hinton et al. [4], applied pixelwise; structured
distillation for dense prediction has also been studied by Liu et al. [5].

MultiSolSegment [6] predicts overlapping features in separate channels,
including cracks crossing busbars. The present study uses single-label masks
and asks a narrower question: whether a lattice cue helps distinguish thin
defects from pixels labelled as normal structure. It cannot test
multilabel overlap or guarantee topological connectivity. Losses such as
clDice [7] and Skeleton Recall Loss [8] are relevant comparisons for future
work on thin-structure connectivity. The idea of configuring segmentation
from a training-set fingerprint is established by nnU-Net [9]; our adaptive
arm tests an EL-specific set of rules, not the novelty of self-configuration.

## 3. Experimental protocol

**Dataset and splits.** We use the `dataset_20221008` release of
BenchmarkELimages, with 512 × 512 grayscale inputs and 29 training labels.
The study uses 695 original image/mask pairs, not the pregenerated
augmentations. The [frozen fold assignment](folds_v2.json) places related
cells in the same conservative module group (332 groups total) and balances
grouped folds using class presence and source labels. For each run, one fold
is test, the next is validation, and the remaining three are training.
Thirteen known misaligned masks are omitted from training and validation;
we report all held-out cells and repeat scoring without those 13. Filename
and repeat-capture grouping reduces known leakage but does not establish
that every group is an independently verified physical module.

**Training.** Every arm uses ImageNet-initialised encoders, 50 epochs, four
training samples per original cell per epoch on average, batch size 8
(dropping incomplete batches), and AdamW with initial learning rate
0.0001, weight decay 0.01, and cosine decay. Fixed recipes use online
flips and right-angle rotations. We use the final epoch rather than
selecting a checkpoint by validation score. The fixed objective uses
cross-entropy, foreground soft Dice, and an extra cross-entropy term for
the three fine labels corresponding to cracks and broken gridlines. The
batch's valid pixel count normalises the extra term, whose coefficient is 3.

**Teacher–student.** A fresh U-Net++/ResNet-34 teacher is trained in each
fold. All three compact students use the same MobileNetV3-Large
detail-context architecture. The standard distillation arm adds the mean
pixelwise KL divergence from the frozen teacher to the student's supervised
objective, with temperature 2 and the usual temperature-squared multiplier.
The thin-weighted arm weights each pixel's KL term by one plus four times
the teacher's combined probability for the three thin labels, computed
before temperature scaling. The average is normalised by the sum of weights.

**TopoEL-Seg.** We compare a plain ResNet-34 SolarUNet, a detail-gating
control, and a lattice-aware gate. The latter receives five channels:
row and column profiles, two residuals after profile subtraction, and
distance to the crop edge. Its training loss includes auxiliary binary
supervision for ribbons/busbars and border/frame edge (coefficient 0.2).
The parameter-matched gate control replaces the five lattice channels
with copies of the grayscale input and disables auxiliary loss. This
comparison tests the package of lattice cues plus auxiliary supervision;
it cannot attribute an effect to either in isolation.

**Adaptive EL-Seg.** The adaptive arm uses a training-only fingerprint:
class pixel prevalence, class occurrence across cells, approximate mask
width, image intensity variation and line orientation. Fixed rules
translate the fingerprint into class-weighted CE, weighted image sampling
with replacement, orientation-dependent rotations, intensity augmentation,
and training-only deep-supervision heads at selected decoder resolutions.
It is compared with its project's plain SolarUNet using the fixed objective.
This comparison tests the whole recipe; it does not isolate the value of
planning from that of the chosen augmentations, loss, or heads.

**Evaluation.** We map hard EL-29 predictions to EL-10 and pool pixel
counts across the test folds. The primary measure is the arithmetic mean
of crack and gridline F1, called *thin F1*. We also report each component,
crack F1 with a two-pixel match tolerance, and the mean IoU over the six
EL-10 defect classes with nonzero union. The structure-specific error
measure counts pixels predicted as a thin defect per 10,000 ground-truth
pixels labelled ribbon, busbar, border, or frame edge (lower is better).
Intervals are paired 95% percentile intervals from 5,000 bootstrap draws
over module groups. They reflect test-group variability for the saved
predictions, not variation from retraining. Secondary intervals are
exploratory and are not adjusted for multiple comparisons.

## 4. Results

Five-fold pooled scores, training seed 42. F1 and mIoU are shown on a 0–1
scale. FP is the structure-specific rate defined above.

| Study | Arm | Thin F1 | Crack F1 | Gridline F1 | Crack F1 (2 px) | Defect mIoU | FP |
|---|---|---:|---:|---:|---:|---:|---:|
| Teacher–student | Teacher | .5066 | .5287 | .4844 | .8287 | .4034 | 9.87 |
| Teacher–student | Supervised student | .4631 | .4527 | .4735 | .7491 | .3536 | 18.19 |
| Teacher–student | Standard distillation | .4463 | .4367 | .4560 | .7248 | .3498 | 18.57 |
| Teacher–student | Thin-weighted distillation | .4640 | .4550 | .4731 | .7564 | .3658 | 22.02 |
| Topo | Plain SolarUNet | .4971 | .4968 | .4974 | .8023 | .3848 | 11.85 |
| Topo | Gate control | .4934 | .4902 | .4966 | .7965 | .3863 | 12.31 |
| Topo | Lattice gate | .4894 | .4836 | .4952 | .7836 | .3844 | 11.54 |
| Adaptive | Plain SolarUNet | .4966 | .4980 | .4953 | .8083 | .3905 | 11.54 |
| Adaptive | Planned recipe | .4972 | .4880 | .5063 | .7947 | .3903 | 10.14 |

**Teacher–student.** Standard distillation lost 1.68 thin-F1 points versus
the supervised student (95% CI: −2.48 to −0.91). Thin weighting recovered
1.77 points relative to standard distillation and improved on it in all
five folds, but the difference relative to supervised training was
0.09 points (−0.62 to 0.52). Compared with the supervised student, thin
weighting increased structure-specific false positives by 3.84 per 10,000
pixels (0.40 to 7.27), increasing the rate in all five folds. The primary
comparison and false-positive result have the same interpretation after
excluding the misaligned masks. For this recipe, the supervised student
remains the stronger default on the reported objectives.

**TopoEL-Seg.** The lattice gate fell 0.77 thin-F1 points below plain
SolarUNet (−2.24 to 0.19) and changed the structure-specific error rate by
−0.31 per 10,000 pixels (−3.21 to 2.57). For the parameter-matched
comparison, the latter difference was −0.77 (−2.39 to 0.94).
The results do not establish that the tested lattice design improves
thin-defect segmentation or reduces false positives. This does not rule
out other ways of modelling geometry or overlapping features.

**Adaptive EL-Seg.** Thin F1 changed by 0.06 points (−0.44 to 0.71).
Gridline F1 rose 1.11 points (0.51 to 2.11) while crack F1 fell 0.99
points (−1.96 to −0.30). Each class moved in its respective direction
in all five folds. The crack drop persisted with a two-pixel tolerance
(−1.35 points, −2.85 to −0.27), so an explanation based only on exact
pixel overlap is insufficient. Excluding the 13 known misaligned masks
did not change these interpretations. The apparent drop in
structure-specific false positives (−1.40 per 10,000 pixels,
−4.09 to 1.17) is inconclusive. These results do not establish a general
gain for rare defects.

## 5. Discussion and limitations

Disaggregating thin F1 changes the interpretation: adaptive training looks
roughly unchanged in aggregate but shifts performance in opposite directions
for the two classes. Thin weighting restores the loss from standard
distillation but increases false thin calls on evaluated structures versus
supervised training. That result does not establish a cause such as excess
prediction width.

On the 682 cells with aligned masks, the saved predictions show that
Adaptive's exact crack recall fell from 59.3% to 57.2% while crack precision
was nearly unchanged (43.5% to 43.2%). The gap persisted at two pixels
(recall 77.8% to 76.0%). Gridline precision rose (44.4% to 49.8%) while
recall fell (57.0% to 52.4%). The planner produced similar recipes in every
fold: ordinary crack cross-entropy weights ranged from 2.92 to 3.48 and
gridline weights from 2.35 to 2.50, versus an effective 4× at those pixels
in the fixed recipe. Sampling, augmentation and supervision also changed,
so the lower weights are a hypothesis for the recall drop, not an established
cause. The similar plans do not demonstrate a benefit from adapting to
different data.

The two plain SolarUNet controls were trained separately under the same
nominal protocol and produced slightly different scores. All comparisons use
the corresponding within-project control. The saved-run audit found
matching configurations, data, partitions, code and recorded training
environments across those controls. Their small same-seed differences are
consistent with GPU nondeterminism, not a measure of seed-to-seed variation.
These completed experiments use one seed, one labelled benchmark,
and conservative rather than verified module IDs. The evaluation also
weights groups through their contributions to pooled pixel counts; it is
not an average over equally weighted cells or defect instances. The results
do not establish transfer to another camera or factory, and the
single-label masks cannot validate true crack–metallisation overlap.

## 6. Conclusion

None of the three tested interventions clearly improved the primary thin-F1
measure over its supervised or fixed-recipe baseline. The secondary results
show why that alone is insufficient: adaptive training improved gridlines
at the expense of cracks, and thin-weighted distillation increased
structure-related false positives. The planned [weight-floor ablation](README.md#adaptive-weight-floor-follow-up)
uses three seeds and validation predictions to test the class-weight
hypothesis. Any improvement suggested by this exploratory ablation needs
confirmation on independent data.

## Reproducibility

[Training protocol](README.md); [frozen folds](folds_v2.json);
implementation revision `3b956a2b`; results revision `9d318d6`.
Machine-readable scores and the misalignment sensitivity analysis:
[Teacher–Student](../../Teacher-Student/results/methods-v2/teacher_summary.json),
[Topo](../../TopoEL-Seg/results/methods-v2/topo_summary.json), and
[Adaptive](../../Adaptive%20EL-Seg/results/methods-v2/adaptive_summary.json).
The [saved-run diagnostic](../../Adaptive%20EL-Seg/results/methods-v2/adaptive_diagnostics.json)
was recorded in `38b907be`.
This is a working draft for review, separate from the existing ICIP manuscript.

## References

1. Pratt et al. *A benchmark dataset for defect detection and classification
   in electroluminescence images of PV modules using semantic segmentation.*
   Systems and Soft Computing, 2023. [Publisher](https://www.sciencedirect.com/science/article/pii/S2772941923000017).
2. Torpey, Pratt, and Klein. *A Large-scale Evaluation of Pretraining Paradigms
   for the Detection of Defects in Electroluminescence Solar Cell Images.*
   [arXiv:2402.17611](https://arxiv.org/abs/2402.17611), 2024.
3. Jha, Rawat, and Vyas. *Advancing Automatic Photovoltaic Defect Detection
   using Semi-Supervised Semantic Segmentation of Electroluminescence Images.*
   [arXiv:2404.13693](https://arxiv.org/abs/2404.13693), revised 2025.
4. Hinton, Vinyals, and Dean. *Distilling the Knowledge in a Neural Network.*
   [arXiv:1503.02531](https://arxiv.org/abs/1503.02531), 2015.
5. Liu et al. *Structured Knowledge Distillation for Dense Prediction.*
   [arXiv:1903.04197](https://arxiv.org/abs/1903.04197), revised 2020.
6. Sanghi et al. *MultiSolSegment: Multi-channel segmentation of overlapping
   features in electroluminescence images of photovoltaic cells.* Solar
   Energy, 2026. [DOI](https://doi.org/10.1016/j.solener.2026.114469).
7. Shit et al. *clDice: A Novel Topology-Preserving Loss Function for Tubular
   Structure Segmentation.* CVPR, 2021. [arXiv:2003.07311](https://arxiv.org/abs/2003.07311).
8. Kirchhoff et al. *Skeleton Recall Loss for Connectivity Conserving and
   Resource Efficient Segmentation of Thin Tubular Structures.*
   [arXiv:2404.03010](https://arxiv.org/abs/2404.03010), 2024.
9. Isensee et al. *nnU-Net: a self-configuring method for deep learning-based
   biomedical image segmentation.* Nature Methods, 2021. [DOI](https://doi.org/10.1038/s41592-020-01008-z).
