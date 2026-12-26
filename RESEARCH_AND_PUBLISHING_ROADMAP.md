# SolarVortex: Research and Publishing Roadmap

## 1. Purpose

This document turns the SolarVortex project into a staged publication and engineering
roadmap. It covers candidate papers, implementation priorities, baseline requirements,
experimental controls, novelty claims, remote development, and publication evidence.

The project already has two largely completed system stages:

1. **Cell extraction:** module-level EL images are converted into rectified cell crops.
2. **Binary defect triage:** cell crops are classified as OK or B-grade.

Stage 3 is the highest-value new research area:

3. **Defect segmentation:** EL cells are labeled at pixel level with defect and
   structure classes.

The first iSPEC paper should not prevent further work. It can be followed by independent
papers with narrower, stronger claims.

For full details, verified URLs, class counts, overlap warnings, and download instructions
for every public and internal dataset referenced below, see
[`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md).

For venues, deadlines and the submission schedule, see
[`PUBLICATION_TARGETS.md`](./PUBLICATION_TARGETS.md).

---

## Revised direction (December 2026)

A literature check on 24 December 2026 showed that the original Paper 1 idea, a small
network with a detail branch and strip context, is not novel enough alone. This section
**replaces Paper 1's novelty claims below**. The other papers are unchanged, but need the
same check before work starts. The search was not exhaustive; repeat it before submission.

### What already exists

| Work | What it did | What it means for us |
|---|---|---|
| [Pratt et al. 2023](https://www.sciencedirect.com/science/article/pii/S2772941923000017) | Created our dataset; benchmarked U-Net, PSPNet and DeepLabV3+ | Another supervised benchmark is not new |
| [Torpey et al. 2024](https://arxiv.org/abs/2402.17611) | On an earlier version of this dataset, compared ImageNet, COCO, self-supervised and semi-supervised training | Using unlabelled EL images is not new. CCT had the best mIoU (0.550). U2PL, which uses pseudo-labels, did worse than random initialisation (0.448). |
| [PV-S3, 2025](https://arxiv.org/abs/2404.13693) | Mean-teacher semi-supervised segmentation with DeepLabV3+/ResNet-50 on UCF-EL and data related to ours | **Closest method. Must be a baseline.** |
| [MultiSolSegment, 2026](https://arxiv.org/abs/2603.13337) | Lets cracks and busbars overlap by predicting several labels per pixel | Separating cracks from busbars is not new |
| [DACN and DACN-Lite, 2026](https://github.com/wch313/MSPS-Dataset) | Segmentation on MSPS, with a lightweight version | "First lightweight EL segmentation model" would be false |
| [Distillation for solar cells, 2026](https://www.sciencedirect.com/science/article/pii/S0038092X2600811X) | Trained small **classifiers** from large teachers | Distillation alone is not new |

### Our own evidence

- **The official split leaks modules.** 36 of its 72 test cells (50%) and 26 of 70
  validation cells come from modules also used in training. No identical cells are shared.
  The effect of using that split as a whole is still unknown.
- **Filename numbers hide more leakage.** Some modules were photographed repeatedly under
  different numbers. Up to 44 of 72 official test cells, and 20 of 72 in our earlier grouped
  split, may share a module with training. See the
  [paper](Segmentation_Lite/Paper.md#hidden-module-overlap-and-five-folds).
- **One related training cell per test module gave small pooled gains.** In the
  [controlled experiment](Segmentation_Lite/Paper.md#controlled-module-overlap),
  thin F1 on 198 aligned test cells rose by 0.0055 for Lite-MNV3-L and 0.0089 for
  DeepLabV3+/MNV3-L. Both models gained in some folds and lost in others. This
  measures the specified swap, not the effect of the official split or repeated photos.
- **The model ranking depends on the test source.** In the
  [CSIR, ARTS and CFVS holdouts](Segmentation_Lite/Paper.md#unseen-source-holdouts),
  U-Net++ led on all three. Lite beat the same-encoder DeepLabV3+ on ARTS
  only. All models scored lower than in the five-fold protocol on the same
  cells. Training size and augmentation also changed, so this is a transfer
  result, not a controlled estimate of the effect of source alone.
- **False cracks are mostly on plain background.** In the focused Lite run, 19,807 of 27,530
  false crack pixels (72%) were labelled background. This weakens the idea that busbars
  and gridlines are the main problem.
- **Most false crack pixels sit beside real cracks.** Between 75% and 83% are within 3
  pixels of one, and almost none are in crack-free images. Missed cracks are the larger
  problem: even with a 3-pixel tolerance, recall is only 64-79%.
- **Lite-MNV3-L is a good compromise, not the best model.** Over three seeds, crack/gridline
  F1 was 0.490 for U-Net++, 0.472 for Lite-MNV3-L and 0.404-0.410 for DeepLabV3+. Lite has 7.8
  times fewer parameters than U-Net++ and 28 times fewer operations. See the
  [paper](Segmentation_Lite/Paper.md#three-seed-confirmation-of-pretrained-models).
- **The checkpoint rule changes conclusions.** Choosing the lowest validation loss inflated
  Lite's lead over DeepLabV3+ with the same encoder from about 0.025 to 0.067.
- **Crack labels are thinner than the visible cracks:** a median of 2.5 px against 4 px. A
  prediction just 1 px too wide on each side could score at most 0.60 F1.
- **At least 13 of 695 label masks do not line up with their image,** two of them in the old
  validation. Those two alone change which model has the best defect mIoU. See the
  [paper](Segmentation_Lite/Paper.md#misaligned-label-masks).
- **Lite is faster than U-Net++ but slower than DeepLabV3+ on our GPU:** 4.76 ms per image,
  against 7.00 and 2.38-2.62 ms.
- **Overall defect mIoU is unstable:** corrosion is in only 4 validation images. Use crack
  and gridline F1 as the main measure, and decide this before running the test set.

### Proposed paper

**Working title:** *Leakage-Free, Label-Efficient Segmentation of Solar-Cell Defects with a
Compact Network*

1. **Fair evaluation, now the strongest part.** Measure how module leakage, thin crack
   labels, misaligned masks, checkpoint selection and unseen sources change scores and
   model rankings.
2. **Method.** A small student (under 5M parameters) learns from a large teacher and the
   unlabelled EL cells. The new part is **edge-tolerant crack training**: pixels beside a
   crack are treated as uncertain, so training focuses on finding missed cracks instead
   of matching an exact outline.
3. **Deployment evidence.** Accuracy, speed and memory on our data and on MSPS.

This replaces an earlier idea, a filter that rejects whole false cracks. Our error review
showed that isolated false cracks are rare, so such a filter would have little to remove.

Edge-tolerant training is a hypothesis, not a result, and is **not new by itself**.
[Skeleton Recall Loss](https://arxiv.org/abs/2404.03010) already trains on crack centre
lines, and [SemiCurv](https://arxiv.org/abs/2205.08706) already does semi-supervised
learning for thin structures. Both must be baselines. If our version does not beat
them, contribution 1 becomes the paper.

### Experiments, in order

1. **Done: compare four models on five frozen module-grouped folds.** See the
   [verified results](Segmentation_Lite/Paper.md#segmentation-accuracy). The 13
   known misaligned masks were excluded from training. Test scores were reported
   with and without those masks; permanent corrections are still open.
2. **Done: measure module overlap at a fixed training size.** The
   [controlled experiment](Segmentation_Lite/Paper.md#controlled-module-overlap)
   uses the same test cells in both conditions. Comparing the official and grouped
   splits directly would also change which test images are evaluated.
3. **Done: test on unseen sources.** The
   [CSIR, ARTS and CFVS holdouts](Segmentation_Lite/Paper.md#unseen-source-holdouts)
   are complete. These tests use one dataset; a separate dataset such as MSPS
   is still needed for independent validation.
4. **Prepare the unlabelled images.** Remove every image from a validation or test module,
   and near-duplicates. Otherwise the leakage returns.
5. **Compare training methods on the same student:** supervised only, plain distillation,
   PV-S3-style mean teacher, CCT, and ours with and without edge tolerance.
6. **Confirm** with at least three seeds, module-level confidence intervals, MSPS, speed and
   memory. Run the held-out test once, at the end.

U-Net++ should also be a baseline. Its CE + Dice run has the best crack IoU of the runs
compared here (0.275, against 0.161 for DeepLabV3+ and 0.187 for focused Lite), although it
used batch size 4 instead of 8.

---

## 2. Recommended Paper Portfolio

## Paper 1: SolarVortex-Lite

> **Superseded in part.** The [revised direction](#revised-direction-december-2026)
> replaces this section's title, novelty and claim. The deliverables still apply.

### Working title

**SolarVortex-Lite: A Lightweight Topology-Aware Segmentation Network for EL Solar-Cell Inspection**

### Target contribution

A production-oriented segmentation model that is substantially smaller and faster than
the current segmentation baselines while maintaining competitive thin-defect accuracy.

### Candidate novelty

- A lightweight encoder with native-resolution defect-detail processing.
- Row/column strip context instead of expensive 2D global attention.
- A learned detail gate that distinguishes real defects from normal busbars, borders,
  gridlines, and surface structure.
- Optional lattice-aware position encoding for rectified EL cells.
- A deployment-focused training and evaluation protocol.

### Paper claim

Use a claim of the form:

> The proposed model achieves comparable defect segmentation accuracy to DeepLabV3+
> with fewer parameters and lower latency.

Do not claim this until measurements support it.

### Minimum deliverable

- One lightweight implementation below approximately 5 million parameters.
- Controlled comparison with U-Net, U-Net++, DeepLabV3+, SegFormer-B0, and SolarUNet.
- Batch-1, batch-32, FP32, and optionally TensorRT or torch.compile latency.
- Parameter count, GFLOPs, model-size, peak GPU-memory, and throughput measurements.
- Thin-defect analysis for cracks and gridlines.

### Likely venue framing

Industrial AI, edge AI, smart manufacturing, solar inspection, or embedded vision.

### Datasets (see [`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md))

- **Primary:** `BenchmarkELimages (dataset_20221008)` (module-grouped 29-class / derived EL-10 / defect-only EL-10).
- **External cross-domain validation:** `MSPS` (1,500 production-line monocrystalline EL cells, 1,000 train / 500 test, CC BY 4.0) to prove edge generalization outside a single lab dataset.
- **Optional pretraining / distillation:** `BenchmarkELimages (dataset_unlabelled)` (>150k unlabelled EL cells) or teacher-student distillation from a larger model.

---

## Paper 2: TopoEL-Seg

### Working title

**TopoEL-Seg: Solar-Topology-Aware Fusion for Fine-Grained Electroluminescence Defect Segmentation**

### Target contribution

An accuracy-oriented model that uses EL-specific spatial structure to distinguish
legitimate cell geometry from true defects.

### Candidate novelty

#### Native-resolution detail branch

Pass the grayscale EL image through deterministic intensity, Sobel, Laplacian, or
learned high-frequency operations and refine only a narrow feature stem at native
resolution.

This branch is useful for:

- hairline cracks
- broken gridlines
- ribbons and busbar edges
- corrosion boundaries
- small surface anomalies

#### Axial lattice context

Model expected grid structure with row and column pooling. EL cells often contain
periodic, nearly orthogonal busbars and gridlines. Strip context can provide:

- a lower-cost alternative to full self-attention
- information about row or column continuity
- distance or continuity cues for interrupted metallisation

#### Topology-conditioned detail routing

Generate per-class, per-pixel gates instead of one scalar attention weight. The gate
should decide how much native-resolution detail to add for each class at each location.

A possible residual formulation is:

```text
logits = semantic_logits + sigmoid(class_pixel_gate) * detail_logits
```

The gate can use:

- semantic features
- native-detail features
- predicted lattice or gridline confidence
- signed EL intensity or local contrast
- distance from cell boundaries

#### Solar geometry head

An auxiliary lattice/task head can predict:

- horizontal gridline confidence
- vertical busbar confidence
- cell boundary confidence
- signed-distance-to-boundary

This head is auxiliary. It must not silently become a second annotation target that
gives the model access to labels unavailable at inference.

### Paper claim

Use a claim of the form:

> Topology-aware detail routing improves thin-defect IoU and reduces false positives
> on normal metallisation compared with the matched semantic-decoder baseline.

### Controlled ablations

Use the existing SolarUNet five-way ablation pattern:

| Variant | Native detail | Axial context | Detail routing |
|---|---:|---:|---:|
| Plain | No | No | None |
| Detail | Yes | No | Fixed |
| Context | No | Yes | Fixed/none |
| Fixed | Yes | Yes | Fixed |
| Dynamic | Yes | Yes | Learned class/pixel gate |
| Topology-conditioned | Yes | Yes | Learned lattice-aware gate |

Every additional module must be compared against a parameter-matched or
compute-matched baseline. A result caused by using more parameters or more FLOPs is
not evidence of architectural novelty.

### Datasets (see [`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md))

- **Primary:** `BenchmarkELimages (dataset_20221008)` (full EL-29 + derived EL-10 + thin-defect crack/gridline breakdown).
- **External cross-domain validation:** `MSPS` (busbar breaks, black spots, cracks on factory 2-cell crops) and `UCF-EL-Defect` (independent EL segmentation benchmark).
- **Optional pretraining:** Self-supervised EL pretraining on `BenchmarkELimages (dataset_unlabelled)` (>150k cells) or box-prompted pseudo-masks from `PVEL-AD` (40,358 defect boxes).

---

## Paper 3: Adaptive EL-Seg

### Working title

**Adaptive EL-Seg: Dataset-Adaptive Training for Multi-Class Solar-Cell Defect Segmentation**

### Target contribution

A framework that adapts preprocessing, resolution, augmentations, loss weighting,
deep supervision, and cross-validation to EL segmentation data.

### Novel components

1. Dataset fingerprinting
   - class and pixel support
   - image resolution and aspect ratio
   - EL intensity distribution
   - periodicity estimates
   - thin-object class frequency
   - corruption and ignored-pixel percentage

2. Automatic patch and crop planning
   - select resolution from object size and GPU memory
   - choose native resolution for thin defects when needed
   - create boundary-aware crops
   - disable or adapt nearest-neighbour concerns across label remapping

3. EL-specific augmentation planner
   - photometric intensity shifts
   - mild gamma and contrast variation
   - Gaussian and row noise
   - elastic deformation for crack morphology
   - rotation or orientation augmentation only when physically valid
   - avoid geometric transforms that make busbars look like arbitrary texture

4. Class-aware loss planning
   - CE for frequent classes
   - Dice or Tversky for rare structures
   - boundary or Hausdorff loss for thin defects
   - calibrated class weights from training support

5. Cross-validation
   - module-grouped folds
   - augmented copies confined to training inside each fold
   - no leakage of source modules

6. Five-fold or cross-validation ensembling
   - use softmax probability averaging
   - compare ensemble accuracy with single-model deployment accuracy

### Important limitation

The existing implementation has not implemented nnU-Net-style self-configuration,
cross-validation, deep supervision, or ensembling. Do not call SolarUNet an
nnU-Net-inspired model or an adaptive model until these components exist and are
verified.

### Datasets (see [`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md))

An adaptive framework is only convincing if it adapts across **multiple** datasets with
different resolutions, aspect ratios, and class taxonomies without manual retuning:

- `BenchmarkELimages (dataset_20221008)` — 512×512, 29-class, 553 unique cells.
- `MSPS` — 640×590, binary defect segmentation, 1,500 cells.
- `UCF-EL-Defect` — distinct EL imaging setup and class scheme.
- Optional SSL stage: `BenchmarkELimages (dataset_unlabelled)` (>150k cells).

---

## Paper 4: End-to-End SolarVortex

### Working title

**SolarVortex: An End-to-End Pipeline for EL Module Orientation, Cell Triage, and Defect Segmentation**

### Target contribution

A three-stage module-to-defect system rather than another isolated segmentation
benchmark.

### Stages

```text
Module EL image
    -> oriented cell extraction
    -> rectification and canonicalization
    -> OK/B-grade triage
    -> pixel-level defect segmentation
    -> module severity and defect summary
```

### Potential first-of-a-kind contribution

The paper can claim an end-to-end chain from realistic module-level EL captures to
defect-level output, rather than assuming pre-cropped cells.

### End-to-end outputs

For a PV module, report:

- number of extracted cells
- triage OK/B-grade counts
- per-defect pixel count
- per-defect area fraction
- per-cell severity score
- whole-module severity score
- extraction, triage, and segmentation latency
- end-to-end false-negative rate

### Avoid misleading claims

Do not combine the Stage 1 private dataset, Stage 2 private or independent dataset,
and public Stage 3 data and call it one end-to-end jointly trained system unless it
was actually measured as a complete pipeline.

The stages can be modularly reported if the data sources and evaluation boundaries
are explicit.

### Datasets (see [`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md))

- **Stage 1:** Internal OBB module dataset (4,392 images) + `CWRU SDLE` for open comparison.
- **Stage 2:** Internal cell triage dataset (9,392 cells) + `ELPV` / `PVEL-AD` for public comparability.
- **Stage 3:** `BenchmarkELimages (dataset_20221008)` + `MSPS`.
- **Physics-grounded severity validation:** `SIPV-EL` (EL cell images paired with I-V curve energetic production) to validate whether segmented defect areas actually correlate with real electrical power loss.

---

## Paper 5: Stage 1 Detection Refinement

Stage 1 is already highly accurate, so its paper contribution must be more than adding
YOLO scales or detector versions.

### Candidate focus

**Geometric reliability of photovoltaic cell extraction**

Novel research questions:

- can cell polygons be estimated more accurately than OBB rectangles?
- does perspective-aware rectification improve Stage 2 and Stage 3 accuracy?
- how robust is extraction under partial modules, occlusion, glare, and tilt?
- can Stage 1 be confidence-calibrated for downstream rejection?
- can a shared model detect cells across mono, multi, half-cut, and full-module formats?

### Candidate models

- YOLO OBB as baseline
- oriented instance segmentation
- OBB plus uncertainty
- OBB plus perspective/quad refinement
- OBB-to-instance-segmentation comparison
- lightweight OBB plus geometric rectification

### Recommended metrics

- detection recall and precision
- mAP50 and mAP50-95
- oriented IoU
- quadrilateral corner error
- rectified-cell quality
- Stage 2 error attributable to Stage 1
- partial-module recall
- latency and parameter count

### Datasets (see [`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md))

- Internal Stage 1 OBB module dataset (4,392 full and partial EL modules).
- `CWRU SDLE` (`osf.io/4qrtv`) and `cwru-sdle/pvimage` as classical registration baselines.
- `UCF-EL-Defect` 72-cell fixed-grid module script as a comparison against format-agnostic OBB extraction.

---

## Paper 6: VLMs & Vision Foundation Models for PV Inspection

### Why this scope is genuinely interesting (and where naive VLM papers fail)

Off-the-shelf Vision-Language Models (e.g., Qwen2.5-VL, InternVL, LLaVA, GPT-4o, Gemini)
and zero-shot promptable foundation models (SAM / SAM2) struggle on electroluminescence
imagery for three physical reasons:

1. **Sub-patch hairline structures:** Most VLMs resize inputs or tokenize images into
   14×14 or 16×16 ViT patches, erasing 1–3 pixel cracks and broken gridlines.
2. **Metallisation confusion:** Monochrome EL busbars, ribbons, borders, and
   polycrystalline wafer grain boundaries look like scratches or cracks to natural-image
   foundation models, driving high false-positive and hallucination rates.
3. **Unverified quantitative claims:** Image-only VLMs cannot reliably measure defect
   pixel area, count cells on a 144-cell module, or localize exact coordinates without
   structured visual grounding.

Because SolarVortex already produces rectified cells (Stage 1), triage confidence
(Stage 2), and pixel-level masks (Stage 3), we can build **hybrid, grounded VLM and
foundation-model systems** rather than another prompt-engineering wrapper.

### Four concrete VLM / Foundation-Model novelty tracks

#### Track 6A — Segmentation-Grounded VLM Inspection & Auditable Reporting (SolarVortex-VLM)

- **Core idea:** Feed *both* the EL image (or overlay) **and** structured JSON/mask
  telemetry from Stages 1–3 (cell coordinates, defect classes, pixel area fractions,
  crack-to-busbar proximity, inactive-area percentage) into an open-weight VLM
  (e.g., Qwen2.5-VL-7B or InternVL2.5-8B fine-tuned with LoRA on the RTX PRO 4500).
- **Outputs:**
  - Auditable module-level and cell-level engineering inspection reports.
  - Physical failure-mechanism explanations (mechanical stress vs. moisture corrosion vs.
    solder fatigue) and maintenance/warranty priority rankings.
  - Interactive engineer Q&A grounded in actual pixel measurements rather than free-form
    hallucination.
- **Key comparison:** Ungrounded zero-shot VLM (raw image only) vs. few-shot VLM vs.
  **SolarVortex-grounded VLM** on defect accuracy, hallucination rate, quantitative
  area consistency, and severity correlation.

#### Track 6B — Topology-Prompted SAM2 & Foundation-to-Lite Distillation

- **Core idea:** Adapt SAM / SAM2 to EL imagery using lightweight adapters/LoRA and
  **topology-aware prompting**:
  - Positive prompts from coarse defect activations or `PVEL-AD` bounding boxes (40,358
    boxes across 12 defect classes).
  - Explicit **negative prompts** placed on detected busbars, ribbons, and borders so
    SAM2 does not flood-fill normal metallisation.
- **High-leverage payoff (Distillation to Edge):** Use the adapted SAM2 teacher to
  generate high-quality pseudo-masks across `PVEL-AD` (36.5k cells) and
  `BenchmarkELimages (dataset_unlabelled)` (>150k cells), then **distill** that knowledge
  into **SolarVortex-Lite (<5M params)**. This simultaneously solves the 553-cell data
  bottleneck and gives a strong accuracy-vs-latency publication story.

#### Track 6C — Open-Vocabulary & Text-Guided Long-Tail Defect Segmentation

- **Core idea:** Standard supervised segmentation fails on ultra-rare classes (7 classes
  in `BenchmarkELimages` have <0.01% pixels; 6 have zero test pixels; `PVEL-AD` has
  classes with only 3–12 examples like `scratch`, `fragment`, `corner`).
- **Mechanism:** Pair a dense visual encoder with domain-specific **text prototypes**
  (CLIP / SigLIP embeddings describing physical EL morphology, e.g. *"dark branching
  diagonal hairline fracture intersecting busbar"* vs. *"periodic vertical metallic
  ribbon"*), and evaluate specifically on **long-tail and unseen defect transfer**
  (`BenchmarkELimages` ↔ `PVEL-AD` ↔ `MSPS`).

#### Track 6D — Self-Supervised EL Foundation Encoder + Multi-Modal PV-VLM

- **EL-native pretraining:** Pretrain an EL-specific backbone (MAE or DINOv2-style) on
  the **>150,000 unlabelled EL cells** in `BenchmarkELimages (dataset_unlabelled)` +
  `PVEL-AD` (36.5k), then compare EL-SSL initialization against ImageNet RGB initialization
  across all Stage 2 and Stage 3 models.
- **Cross-modal expansion:** Extend evaluation beyond EL to **Visible (RGB) + Thermal IR
  + EL** using `DuraMAT PV-LLM`, `InfraredSolarModules`, and `PV-Multi-Defect` to test a
  unified multi-modal PV diagnostic assistant.

### Datasets (see [`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md))

- **Primary VLM benchmark:** `DuraMAT PV-LLM` (54.6 GB Visible / EL / IR benchmark).
- **Segmentation & grounding:** `BenchmarkELimages (dataset_20221008)` + `MSPS` + `PVEL-AD` (40,358 boxes for box-to-mask SAM2 and long-tail grounding).
- **Large-scale SSL / distillation:** `BenchmarkELimages (dataset_unlabelled)` (>150,000 cells).
- **Power-loss reasoning:** `SIPV-EL` (EL + I-V curves).
- **Cross-modal tests:** `ELPV`, `InfraredSolarModules`, `PV-Multi-Defect`.

### Required VLM-specific metrics

- Classification / defect identification macro-F1 (overall and rare/long-tail classes).
- **Hallucination rate:** % of reports naming a defect class absent from ground truth.
- **Grounding consistency:** agreement between VLM-reported defect area/location and
  ground-truth mask geometry.
- **Prompt sensitivity:** variance across 3–5 semantically equivalent prompt templates.
- **Cost & latency:** tokens/sec, VRAM footprint, and comparison against a lightweight
  pure-vision Stage 2/3 pipeline (answering *when* a VLM is actually worth its compute).

---

## 3. Shared Experimental Protocol

## Data splits

Use module IDs for grouping. A single source module must not occur across training,
validation, and test.

For Stage 3:

- recommended headline split: `module_grouped`, seed `42`
- official split: report separately for external comparability
- augmented copies: training only
- original val/test cells: never augmented
- save exact manifests, filename hashes, dataset hashes, and module counts

Do not search splits or training seeds to maximize test performance.

## Model selection

- Freeze the model-selection protocol before test evaluation.
- For segmentation, select by validation CE or a predeclared defect-weighted metric.
- Do not optimize test metrics.
- Run at least three training seeds, ideally five.
- Report means and standard deviations.
- Use paired comparisons where all models use the same split and seed.

## Required segmentation metrics

Report:

- EL-29 per-class IoU and Dice
- EL-29 macro IoU and macro Dice
- EL-29 GT-present macro IoU
- derived EL-10 per-class IoU and Dice
- defect-only EL-10 mean IoU
- defect-only EL-10 mean Dice
- thin-defect subset performance
- per-image metrics
- normalized confusion matrix
- missing-class and undefined-union reporting

Do not headline pixel accuracy for severe class imbalance.

## Missing-class policy

EL-29 contains rare and absent classes. Preserve every policy value in reports:

- zero union plus GT-present: null or N/A
- absent GT with false predictions: zero
- macro averages: exclude undefined unions
- GT-present macro: report alongside global macro
- dataset coverage: report ground-truth support and predictions

The grouped seed-42 test set has no corrosion pixels. The test set cannot establish
corrosion generalization. Any corrosion claim requires representative external data.

## Loss recipe

Separate architecture comparison from objective comparison:

1. Architecture CE comparison
2. CE versus CE+Dice for the same architecture
3. Thin-defect boundary/Focal/Tversky variants
4. Deep-supervision or class-weight ablations

CE and Dice must have independently visible loss components. Checkpoint selection
must follow the predeclared selection metric rather than the test set.

---

## 4. Implementation Plan

## Phase A: Establish trustworthy baselines

1. Verify the public segmentation dataset and split.
2. Complete baseline smoke tests on CUDA.
3. Train U-Net, U-Net++, DeepLabV3+, SegFormer-B0, and suitable equal-pretraining controls.
4. Generate validation and test reports.
5. Benchmark latency, memory, parameter count, and throughput.
6. Freeze one baseline table for each model family.

## Phase B: Upgrade ablations

1. Complete SolarUNet plain/detail/context/fixed/dynamic comparisons.
2. Check whether the detail branch improves thin defects.
3. Check whether axis context reduces normal-grid false positives.
4. Measure per-module and per-image variance.
5. Analyze failure cases against normal busbars and border features.

## Phase C: Build SolarVortex-Lite

### Design

- choose MobileNetV3-Small or EfficientNet-Lite as a baseline encoder
- add a residual or depthwise decoder
- use native-resolution high-frequency features only in the detail stem
- use strip context at one or two deepest scales
- keep a 1×1 semantic head
- avoid large transformer heads in the default deployment model

### Implementation sequence

1. Implement `lite-unet` with a standard decoder.
2. Add depthwise residual blocks.
3. Add native detail stem.
4. Add strip or axial context.
5. Add class/pixel detail gate.
6. Apply full-resolution and mixed-resolution outputs.
7. Export TorchScript/ONNX.
8. Benchmark eager, compiled, TensorRT, FP32, and FP16 modes.

## Phase D: Build TopoEL-Seg accuracy variant

Possible additions:

- multi-scale lattice pooling
- geometric position encoding
- learned gridline/ribbon auxiliary head
- boundary loss
- thin-defect Dice or Tversky loss
- boundary-aware skip refinement
- test-time inference with geometric tiling if needed

Do not add every feature at once. The novelty must survive one-at-a-time ablations.

## Phase E: Adaptive framework

1. Implement dataset audit and fingerprinting.
2. Implement module-grouped fold generation.
3. Add deterministic EL augmentation options.
4. Add configuration-derived patch resolution.
5. Add deep supervision.
6. Add class support-based loss weights.
7. Add cross-validation probabilities and ensemble evaluation.
8. Compare the adaptive framework against a manual fixed recipe.

## Phase F: End-to-end pipeline

1. Define confidence thresholds for Stage 1 detections.
2. Rectify all accepted oriented crops.
3. Reject or flag low-confidence or broken crops.
4. Run Stage 2 triage.
5. Run Stage 3 only for B-grade or suspicious cells.
6. Produce a module-level defect summary (and validate severity against `SIPV-EL` I-V curves).
7. Measure propagation of Stage 1 extraction errors.
8. Perform a user or manufacturing-line workflow evaluation.

## Phase G: VLM & Vision Foundation Model track

1. **Zero-shot baseline audit:** Benchmark 2–3 open-weight VLMs (e.g., Qwen2.5-VL, InternVL)
   and zero-shot SAM2 on `BenchmarkELimages` validation and `DuraMAT PV-LLM` to quantify
   baseline failure modes (metallisation false positives, hairline crack misses, hallucinations).
2. **EL self-supervised pretraining / SAM2 box-to-mask pilot:** Test MAE/DINO pretraining
   on `BenchmarkELimages (dataset_unlabelled)` and box-prompted SAM2 (with negative busbar
   prompts) on `PVEL-AD` to see whether pseudo-masks improve `SolarVortex-Lite` on
   `BenchmarkELimages` and `MSPS`.
3. **Grounded VLM reporting prototype:** Feed structured Stage 1–3 JSON + overlay images
   into a LoRA-tuned VLM; evaluate hallucination reduction and diagnostic accuracy vs.
   image-only prompting across `BenchmarkELimages`, `PVEL-AD`, and `DuraMAT PV-LLM`.
4. **Long-tail / open-vocabulary study:** Test text-prototype guided segmentation on rare
   defect classes that supervised CE/Dice models fail to learn.

---

## 5. Model and Code Organization

Recommended repository additions:

```text
Segmentation/
  models/
    baselines/
    custom/
      solar_unet.py
      solar_vortex_lite.py
      topo_el_seg.py
      adaptive_el_seg/
  training/
  evaluation/
  benchmark/
    latency.py
    export.py
  configs/
    lite/
    topo-el/
    adaptive/

Pipeline/
  stage1/
  stage2/
  stage3/
  integration/
  severity/

VLM/
  prompts/
  sam2_distill/
  grounded_reporting/
  eval/

docs/
  RESEARCH_AND_PUBLISHING_ROADMAP.md
  DATASETS_GUIDE.md
  EXPERIMENT_REGISTRY.md
  REMOTE_SETUP.md
```

Every run must save:

- git commit
- source snapshot
- configuration
- environment
- dataset audit
- split manifest
- model parameter count
- training history
- best and last checkpoints
- evaluation metrics
- timing and memory information
- prediction examples
- failure analysis

---

## 6. Experiment Registry

Keep a one-row-per-experiment CSV or SQL table with at least:

| Field | Example |
|---|---|
| Paper | TopoEL-Seg |
| Model | topo-el-dynamic |
| Variant | dynamic |
| Split | module_grouped |
| Split seed | 42 |
| Training seed | 42 |
| Init | scratch |
| Loss | CE+Dice |
| Epochs | 50 |
| Image size | 512 |
| Batch size | 4 |
| Parameters | 24.45M |
| GFLOPs | TBD |
| Latency | TBD |
| EL-29 mIoU | TBD |
| Defect EL-10 mIoU | TBD |
| Status | planned/running/completed |
| Test used | no/yes |

Never edit an old completed run to make it look like a changed run. Create a new run
name and preserve the source snapshot.

---

## 7. Falsifiable Hypotheses

### SolarVortex-Lite

**Hypothesis:** Native detail plus strip context can preserve thin-defect segmentation
at a much lower parameter count than ResNet-34-based U-Nets.

**Success criterion:** A predeclared defect-only or thin-defect metric is within a
small tolerance of the strongest baseline while parameter count or latency is
substantially better.

### TopoEL-Seg

**Hypothesis:** Axial context reduces false positives caused by normal busbars,
borders, and gridlines.

**Success criterion:** Reduced false-positive pixels on normal metallisation and
improved crack/gridline IoU, while global defect metrics do not regress.

### Adaptive EL-Seg

**Hypothesis:** EL-specific dataset planning improves rare-defect performance over a
fixed generic recipe.

**Success criterion:** Improvement over a matched fixed training plan under grouped
cross-validation, without test-based tuning.

### End-to-end pipeline

**Hypothesis:** OBB rectification plus triage plus pixel segmentation gives useful
module-level information with acceptable end-to-end latency.

**Success criterion:** A statistically validated module-level report with explicit
Stage 1/2/3 error analysis and a real end-to-end latency budget.

### VLM & Foundation-Model track

**Hypothesis 1 (Grounded Reporting):** Conditioning a VLM on SolarVortex Stage 1–3
structured masks/telemetry significantly reduces defect hallucination and improves
quantitative reporting accuracy over raw-image VLM prompting.

**Success criterion:** Measurable drop in false-defect hallucination rate and higher
macro-F1 / severity-agreement on `BenchmarkELimages` and `DuraMAT PV-LLM` across
multiple prompt templates.

**Hypothesis 2 (Foundation-to-Lite Distillation / EL-SSL):** Pretraining on >150k
unlabelled EL cells (`BenchmarkELimages`) or distilling from topology-prompted SAM2
pseudo-masks (`PVEL-AD`) improves `SolarVortex-Lite` defect-only mIoU and cross-domain
generalization (`MSPS`) without increasing inference latency.

**Success criterion:** Statistically consistent improvement across >=3 seeds on both
`BenchmarkELimages` (module-grouped) and external `MSPS` test sets at identical model
size and latency.

---

## 8. Publication Readiness Checklist

Before submitting a paper:

- [ ] Split and seed were frozen before test evaluation.
- [ ] Training, validation, and test leakage has been checked.
- [ ] Unlabelled images from validation or test modules have been removed.
- [ ] PV-S3-style and CCT semi-supervised baselines are included.
- [ ] The literature search has been repeated shortly before submission.
- [ ] Multiple seeds have been tested.
- [ ] Baseline initialization regimes are matched or explicitly disclosed.
- [ ] Pretrained and scratch models are not combined as identical controls.
- [ ] Missing and rare classes are disclosed.
- [ ] Defect-only metrics are reported.
- [ ] Parameter count and FLOPs are included.
- [ ] Real GPU latency is measured, not CPU smoke timing.
- [ ] Peak memory is measured.
- [ ] The model is exported or benchmarked for deployment.
- [ ] Failure cases are reviewed manually.
- [ ] Ablations are not overclaimed.
- [ ] Data licensing and annotation provenance are documented.
- [ ] Reproducibility commands are included.
- [ ] Test-set tuning is disclosed as absent.
- [ ] Cross-dataset overlap (`BenchmarkELimages` vs. `ELPV` / `CWRU SDLE` / Stage 1) has been audited and deduplicated before claiming external generalization.
- [ ] For VLM papers: prompt templates are frozen and reported, prompt sensitivity is measured, hallucination rate is quantified, and compute/latency is compared honestly against pure-vision models.

---

## 9. Remote Server Access with Tailscale and SSH

Yes, Tailscale should make access to the Ubuntu server from this Mac much easier. It
creates a private network for your authorized devices, so the server does not need a
public SSH port or a static public IP.

### On the Ubuntu server

Install Tailscale using its official package or package repository for Ubuntu.

```bash
sudo apt update
sudo tailscale up
```

Enable the SSH daemon if it is not already enabled:

```bash
sudo apt install openssh-server
sudo systemctl enable --now ssh
sudo systemctl status ssh
```

Useful Tailscale checks:

```bash
tailscale status
tailscale ip -4
tailscale ping <mac-device-name>
```

Tailscale SSH can be used instead of managing a local SSH server. If using ordinary
OpenSSH, configure SSH keys and disable password authentication after the key works.

Example server SSH hardening:

```text
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
```

Only make these changes after key authentication has been verified. Do not expose
port 22 publicly unless it is required and protected by a firewall and key-only SSH.

### On this Mac

Install Tailscale and sign in to the same tailnet. A convenient server address is:

```bash
ssh <server-user>@<server-tailscale-name>
```

Or use the Tailscale IPv4 address:

```bash
ssh <server-user>@<server-tailscale-ip>
```

Enable SSH key authentication on the Mac:

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
ssh-keygen -t ed25519 -C "solarvortex-mac"
cat ~/.ssh/id_ed25519.pub
```

Copy the public key into the server:

```text
~/.ssh/authorized_keys
```

Then test:

```bash
ssh -v <server-user>@<server-tailscale-name>
```

Once it works, add `~/.ssh/config`:

```sshconfig
Host solar-server
    HostName <server-tailscale-name>
    User <server-user>
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 30
    ServerAliveCountMax 6
```

Then:

```bash
ssh solar-server
```

### VS Code Remote SSH

1. Install the Remote - SSH extension.
2. Choose `Connect to Host`.
3. Use `solar-server`.
4. Open the `/home/<server-user>/SolarVortex` folder.
5. Run terminals and training commands directly on the server.

### Jupyter or notebook access

Instead of opening a public notebook port, use SSH port forwarding:

```bash
ssh -L 8888:127.0.0.1:8888 solar-server
```

Open the forwarded notebook address on this Mac. In VS Code, the Jupyter remote kernel
approach is usually more convenient.

### rsync

For source or small artifacts:

```bash
rsync -avz --progress \
  '/Users/rajwardhanbhandigare/Showcase Projects/SolarVortex/Segmentation/models' \
  solar-server:/home/<server-user>/SolarVortex/Segmentation/
```

Do not routinely synchronize generated checkpoints, the dataset, or local caches.
Use Git for source and a separate large-object backup location for checkpoints.

### tmux

Keep training sessions running across SSH disconnects:

```bash
sudo apt install tmux
tmux new -s solartrain
cd ~/SolarVortex/Segmentation
python -m training.run train --resume ...
```

Detach with `Ctrl-b d` and reconnect later:

```bash
tmux attach -t solartrain
```

### Tailscale security practice

- Use unique Tailscale accounts or an organization tailnet.
- Restrict SSH to approved Tailscale users and devices.
- Prefer Tailscale SSH or SSH keys, not passwords.
- Enable MagicDNS if the machine names are stable.
- Do not disable Tailscale ACLs or the host firewall because a device cannot connect.
- Back up checkpoints and source outside the server.
- Review Tailscale exit-node settings; no exit node is needed for this workflow.

---

## 10. Recommended Immediate Execution Order

> For Paper 1, follow the experiment order in the
> [revised direction](#revised-direction-december-2026) and the dates in
> [`PUBLICATION_TARGETS.md`](./PUBLICATION_TARGETS.md#6-schedule-to-icip). The original
> list below is kept for the later papers.

The most defensible next 8–12 weeks are:

1. Freeze the Stage 3 module-grouped test protocol on `BenchmarkELimages` and download `MSPS` for external validation (see [`DATASETS_GUIDE.md`](./DATASETS_GUIDE.md)).
2. Complete baseline models and five controlled ablations.
3. Complete real latency and memory benchmarks.
4. Build one lightweight model (`SolarVortex-Lite`) and test it against the existing baselines on both `BenchmarkELimages` and `MSPS`.
5. Add native-detail and strip-context modules one at a time.
6. Add module-level cross-validation.
7. Create SolarVortex-Lite paper tables and figures.
8. Build the accuracy-oriented `TopoEL-Seg` variant (and optionally test EL-SSL / SAM2 pseudo-mask distillation from `BenchmarkELimages (unlabelled)` + `PVEL-AD`) after the Lite ablations.
9. Implement the end-to-end Stage 1/2/3 summary, latency measurements, and `SIPV-EL` power-loss severity validation.
10. Run the VLM zero-shot failure audit and build the segmentation-grounded `SolarVortex-VLM` reporting pipeline evaluated on `BenchmarkELimages` and `DuraMAT PV-LLM`.
11. Decide whether an adaptive `Adaptive EL-Seg` framework (across `BenchmarkELimages`, `MSPS`, and `UCF-EL-Defect`) is strong enough for a separate paper.

The first paper should be deployable and narrow (`SolarVortex-Lite`). The second should be
accuracy/topology-oriented (`TopoEL-Seg`). The VLM/foundation-model track can either
boost Papers 1–2 (via EL-SSL / SAM2-to-Lite distillation) or stand on its own as Paper 6
(grounded explainable PV inspection on `DuraMAT PV-LLM` + `BenchmarkELimages`). The
combined pipeline paper should only be started after all stage-specific results are stable.
