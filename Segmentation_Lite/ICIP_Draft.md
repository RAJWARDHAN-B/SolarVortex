# Beyond Module-Grouped Splits: Evaluating Solar-Cell Defect Segmentation on Unseen Electroluminescence Sources

## Abstract

Electroluminescence (EL) defect segmentation is often evaluated on cropped
solar-cell images, although several crops may come from the same photovoltaic
module or capture source. We audit 695 labelled cells from BenchmarkELimages
and evaluate four models under frozen module-grouped folds, controlled
module overlap, and three leave-one-source-out protocols. By filename
module number, 36 of 72 official test cells share a module with training.
Replacing an unrelated training cell with one cell from each eligible test
module changes pooled crack-and-gridline F1 by +0.0055 and +0.0089 for two
MobileNetV3-Large models on 198 exposed test cells, with mixed effects across
folds. The compact model scores 0.4908 on the grouped folds versus 0.5044 for
U-Net++, but leads DeepLabV3+ with the same encoder on only one of three
unseen sources. All four models score lower in the source-holdout protocol
than on the same cells in the grouped protocol. This comparison also changes
training size and augmentation, so it is not an estimate of source shift
alone. The results show why module grouping, unseen-source evaluation, and
explicit thin-defect scoring should be reported separately.

**Index terms:** photovoltaic inspection, electroluminescence, semantic
segmentation, benchmark evaluation, source generalization.

## 1. Introduction

Pixel-level segmentation locates cracks and other defects in EL images of
photovoltaic cells. A model scored on cells from familiar acquisition settings
may not perform as well when deployed on a new source. Grouping by module
reduces one form of overlap, but does not by itself test whether models
generalize to a new source. Thin structures also make exact pixel overlap
sensitive to how an annotator traces a boundary.

BenchmarkELimages provides multi-class segmentation annotations and
supervised baselines [1]. We use U-Net++ [2] and DeepLabV3+ [3] as reference
architectures and include a compact encoder-decoder with a MobileNetV3-Large
encoder [4]. Our contribution is the evaluation protocol and analysis, not a
claim of a new state-of-the-art architecture. We audit module assignments and
label alignment, measure the effect of one specific same-module substitution,
and compare thin-defect performance under module-grouped and unseen-source
tests alongside inference cost.

## 2. Data and evaluation protocol

We use the `dataset_20221008` release: 695 original 512 × 512 EL cell images
with 29-class masks. Source prefixes identify CSIR (231 cells), ARTS (194),
CFVS (187), BMRK (65), and SDLE (18). Filename module numbers identify
training overlap for 36 of 72 official test cells and 26 of 70 validation
cells. Some modules were photographed under different numbers, while some
module identifiers are missing. Merging known repeat captures and grouping
ambiguous cases conservatively raises the possible test overlap to 44 of
72 cells and yields 332 groups. These are grouping units, not a claim that
exactly 332 physical modules are known.

We inspect alignment between masks and image structures, identifying 13
misaligned masks. They and their augmented copies are not used for training.
The primary evaluation retains the original test labels; a sensitivity
analysis excludes the flagged masks without retraining.

The four models are U-Net++, Lite-MNV3-L, DeepLabV3+/ResNet-34, and
DeepLabV3+/MobileNetV3-Large. Lite uses a compact decoder, native-resolution
detail processing, and row/column context. All use ImageNet initialization,
50 epochs, batch size 8, a learning rate of 0.0001, and training seed 42.
The loss is cross-entropy plus soft Dice plus three times a focused
cross-entropy term for native crack, crack-at-ribbon-edge, and gridline
labels. We use the final epoch rather than selecting by validation loss.

1. **Module-grouped folds.** Freeze five folds of 133–153 cells, grouping
   related modules and balancing source and defect counts from labels only.
   Training includes existing augmentations of eligible training cells;
   each original cell is tested once.
2. **Controlled module overlap.** For Lite and the same-encoder DeepLabV3+
   model, select one aligned original from each eligible test module as a
   donor and exclude it from testing in both conditions. Replace one
   randomly selected training cell from the same source with the donor in
   the related condition. Each pair uses identical test cells and training
   counts by source, with no pre-made augmentations. The primary analysis
   uses the 198 aligned test cells from donor modules; a secondary analysis
   includes all 577 retained test cells.
3. **Leave-one-source-out.** Hold out every original from CSIR, ARTS, or
   CFVS in turn and train on originals from the other sources, excluding
   known misaligned labels and using no pre-made augmentations. This evaluates
   transfer within the benchmark, not independent factory validation.

We map native-label predictions to ten evaluation groups and ignore
ground-truth measurement artifacts. **Thin F1** averages crack and gridline
F1 computed from pooled pixel counts; it is neither an average of image
scores nor an average of fold scores. Tolerant crack precision and recall
count pixels within a two-pixel square neighborhood of the other mask.
For paired contrasts, 95% bootstrap intervals resample module groups from
the same predictions in both conditions (5,000 draws).

## 3. Results

**Table 1. Five grouped folds and inference cost.** Timing is eager FP32
PyTorch at 512 × 512 on an RTX PRO 4500, batch size 1.

| Model | Thin F1 | Crack F1 | Crack F1 at 2 px | Defect mIoU | Parameters (M) | GMACs | GPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net++ | **0.5044** | 0.5237 | 0.8468 | 0.4210 | 26.08 | 74.18 | 7.00 |
| DeepLabV3+/ResNet-34 | 0.4934 | 0.5035 | 0.8344 | 0.4257 | 22.44 | 31.24 | 2.62 |
| Lite-MNV3-L | 0.4908 | 0.4944 | 0.7965 | 0.3965 | 3.35 | 2.67 | 4.76 |
| DeepLabV3+/MobileNetV3-L | 0.4669 | 0.4755 | 0.7941 | 0.4036 | 4.72 | 4.71 | 2.38 |

Lite leads its same-encoder comparator by 0.0239 thin F1 (paired 95%
interval [0.0063, 0.0350]). Its strict crack F1 gain of 0.0189 falls to
0.0024 with two-pixel tolerance ([-0.0137, 0.0231]). Against U-Net++, the
thin F1 gap is -0.0136 ([-0.0397, 0.0007]), which does not establish
equivalence. Excluding the 13 misaligned masks improves thin F1 for all
models without changing their order. Lite uses about one eighth of U-Net++'s
parameters and is faster than U-Net++ here, but slower than both
DeepLabV3+ variants despite its lower operation count.

**Table 2. Controlled module overlap.** The first three score columns use
the 198 aligned exposed cells. Differences are computed before rounding.

| Model | Clean thin F1 | Related thin F1 | Change (paired 95% interval) | Change on all 577 cells |
|---|---:|---:|---:|---:|
| Lite-MNV3-L | 0.4779 | 0.4835 | +0.0055 [-0.0045, +0.0186] | +0.0004 |
| DeepLabV3+/MobileNetV3-L | 0.4193 | 0.4283 | +0.0089 [+0.0004, +0.0199] | +0.0029 |

Both models gain more than 0.05 on the exposed cells in fold 0 but decline
in fold 3. The pooled gain is smaller than the changes in individual folds.
The result measures one substitution per eligible module, not the effect of
the official split or of putting repeat photographs in both splits.

**Table 3. Thin F1 on unseen sources.**

| Model | CSIR (231) | ARTS (194) | CFVS (187) |
|---|---:|---:|---:|
| U-Net++ | **0.3359** | **0.4185** | **0.4781** |
| DeepLabV3+/ResNet-34 | 0.3241 | 0.3332 | 0.4466 |
| Lite-MNV3-L | 0.2626 | 0.3224 | 0.4179 |
| DeepLabV3+/MobileNetV3-L | 0.2964 | 0.2803 | 0.4356 |

U-Net++ leads on all three sources. Lite beats the same-encoder DeepLabV3+
only on ARTS. Compared with the grouped protocol on exactly the same test
cells, all models score lower; Lite shows the largest decrease on each
source (0.1068–0.1755). The grouped protocol uses more original training
cells and includes pre-made augmentations. We therefore report these as
differences between protocols, not as the isolated effect of source.

## 4. Discussion and limitations

Several evaluation choices can produce different conclusions. On the older
development split, the same-encoder thin F1 advantage for Lite was 0.067
with minimum-validation-loss checkpoint selection but 0.025 when validation
scores were averaged over the last ten epochs. That comparison was
retrospective and motivated fixing the scoring epoch in advance. Separately,
analysis of 3,927 cross-sections on development images found a median crack
label width of 2.5 pixels versus 4 pixels for the visible dark line. This
does not establish physical crack width or annotation error, but explains
why we report exact and tolerant scores rather than treating either one as
a complete description.

The model shortlist and recipe were selected on an older split containing
cells later used in these experiments. Some physical module identities are
unknown and conservatively merged groups can overstate overlap. The
same-module substitution matches training count and source, not defect
composition. The bootstrap intervals reflect the evaluated module groups
conditional on the saved predictions, not training-seed or donor-selection
variability. All results come from one labelled dataset. We do not claim
independent factory performance or benefits from unlabelled-data training.

## 5. Conclusion

On BenchmarkELimages, module overlap is detectable but one controlled
exposure produces only small pooled gains. Evaluation on unseen sources
reveals weaker transfer for the compact model than the grouped-fold scores
suggest, while exact and tolerant crack metrics give different estimates
of its advantage over the same-encoder baseline. Module-grouped folds,
source-holdout scores, and efficiency measurements answer different
questions and should be reported together when evaluating compact EL
segmentation models.

## References

1. L. Pratt, J. Mattheus, and R. Klein, “[A benchmark dataset for defect detection and classification in electroluminescence images of PV modules using semantic segmentation](https://www.sciencedirect.com/science/article/pii/S2772941923000017),” *Systems and Soft Computing*, 200048, 2023.
2. Z. Zhou, M. M. R. Siddiquee, N. Tajbakhsh, and J. Liang, “[UNet++: A Nested U-Net Architecture for Medical Image Segmentation](https://arxiv.org/abs/1807.10165),” 2018.
3. L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, and H. Adam, “[Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1802.02611),” 2018.
4. A. Howard et al., “[Searching for MobileNetV3](https://arxiv.org/abs/1905.02244),” 2019.
