# SolarVortex: Datasets Guide & Research Mapping

This document catalogues the public and internal datasets relevant to the SolarVortex
project across all three pipeline stages, external validation, self-supervised
pretraining, electrical power-loss modelling, and Vision-Language Model (VLM) /
foundation-model research.

Every external URL listed here corresponds to a verified public source. Before
combining any two datasets in a paper, check **Section 6 (Cross-Dataset Overlap &
Leakage Warnings)** — several EL benchmarks share source images.

---

## 1. Quick Summary Matrix

| Dataset | Modality | Granularity | Task / Annotations | Scale | Primary Role in SolarVortex | Link |
|---|---|---|---|---|---|---|
| **BenchmarkELimages (`dataset_20221008`)** | EL | Cell | 29-class pixel masks | 553 unique train (2,212 aug) / 70 val / 72 test | Primary Stage 3 multi-class segmentation benchmark | [GitHub](https://github.com/TheMakiran/BenchmarkELimages) |
| **BenchmarkELimages (`dataset_unlabelled`)** | EL | Cell (from modules) | Unlabelled | >150,000 cells from 2,573 modules | Self-supervised pretraining (MAE/DINO), semi-supervised seg, VLM distillation | [GitHub](https://github.com/TheMakiran/BenchmarkELimages) |
| **MSPS** | EL | 2-cell crops (mono) | Binary pixel masks (busbar breaks, black spots, cracks) | 1,500 images (1,000 train / 500 test, 640×590) | External cross-domain validation for Stage 3 segmentation | [Zenodo](https://zenodo.org/records/21549573) |
| **UCF-EL-Defect** | EL | Cell (+ 72-cell module script) | Pixel semantic segmentation | Cell EL corpus + train/test CSV splits | Secondary Stage 3 external benchmark & comparison | [GitHub](https://github.com/ucf-photovoltaics/UCF-EL-Defect) |
| **PVEL-AD** | EL (NIR) | Cell | 12 defect classes + anomaly-free, 40,358 bounding boxes | 36,543 images | Stage 2 multi-class triage, box-prompted SAM pseudo-masks, VLM grounding | [GitHub](https://github.com/binyisu/PVEL-AD) |
| **ELPV (ZAE Bayern)** | EL | Cell (mono/poly) | Defect probability `[0,1]` + wafer type | 2,624 images (300×300, 44 modules) | Stage 2 binary triage benchmark & VLM classification | [GitHub](https://github.com/zae-bayern/elpv-dataset) |
| **SIPV-EL** | EL + I-V | Cell (mono/poly) | EL images paired with I-V curve power output | 24.7 GB archive | Connecting Stage 3 defect masks to real power-loss / severity scoring | [Zenodo](https://zenodo.org/records/14439369) |
| **CWRU SDLE EL + `pvimage`** | EL | Module & cell | Lab/field EL imagery + registration tools | Multi-exposure EL corpus | Stage 1 rectification comparison & degradation studies | [OSF](https://osf.io/4qrtv/) / [pvimage](https://github.com/cwru-sdle/pvimage) |
| **DuraMAT PV-LLM Database** | Visible, EL, IR | Module & cell | Curated multi-modal PV fault labels for LLM/VLM eval | 54.6 GB archive | Primary VLM / MLLM zero-shot, few-shot, and grounded-reporting benchmark | [Zenodo](https://zenodo.org/records/15930823) / [GitHub](https://github.com/DuraMAT/PV-LLM) |
| **InfraredSolarModules (Raptor Maps)** | Thermal IR | Module (UAV) | 12 classes (11 anomaly types + No-Anomaly) | 20,000 images (24×40 px) | Cross-modal VLM evaluation & farm-scale IR vs. EL triage comparison | [GitHub](https://github.com/RaptorMaps/InfraredSolarModules) |
| **PV-Multi-Defect** | Visible (RGB) | Panel surface | 5 surface defect classes (detection) | Surface defect corpus | Multi-modal RGB+EL VLM prompting & domain-shift experiments | [GitHub](https://github.com/CCNUZFW/PV-Multi-Defect) |
| **SolarVortex Internal Stage 1** | EL | Module (full & partial) | Oriented bounding boxes (OBB) | 4,392 images (ARTS, SDLE, BMRK) | Stage 1 extraction & End-to-End pipeline (held outside repo) | Internal |
| **SolarVortex Internal Stage 2** | EL | Cell | Binary OK / B-grade | 9,392 cells | Stage 2 binary triage (held outside repo) | Internal |

---

## 2. Stage 3 — Pixel-Level EL Defect Segmentation Datasets

### 2.1 BenchmarkELimages (`dataset_20221008`) — Primary Multi-Class Benchmark

- **URL:** <https://github.com/TheMakiran/BenchmarkELimages>
- **Authors / Provenance:** Pratt et al. (CSIR Energy Centre, South Africa), combining
  images from three private sources (CSIR, CFV Labs, ARTsolar) and two public sources
  (CWRU SDLE Research Center and ZAE Bayern).
- **Contents:**
  - `dataset_20221008` (recommended newest/corrected release): **29 classes** (13 intrinsic
    wafer/module features + 16 extrinsic defects), 512×512 **RGBA** images and single-channel
    **L** indexed masks (`0..28`).
  - Train: 2,212 PNGs (**553 unique cells** × 4 baked-in flips/rotations); Val: 70 PNGs;
    Test: 72 PNGs.
- **How we use it in SolarVortex:**
  - Core training and ablation benchmark for **SolarVortex-Lite**, **TopoEL-Seg**,
    **SolarUNet**, **CA-FUNet**, and **Adaptive EL-Seg**.
  - Evaluated under both `--split module_grouped` (leakage-free headline numbers) and
    `--split official` (Pratt et al. comparability), reporting EL-29, derived EL-10, and
    defect-only EL-10 metrics.
- **Known caveats (already documented in [`Segmentation/README.md`](./Segmentation/README.md)):**
  - Load images with `.convert("L")`; resize masks with nearest-neighbour only.
  - Official split leaks physical modules across train/val/test.
  - Small test set (72 images); 6 EL-29 classes have zero test pixels in official split,
    and `module_grouped` seed 42 has zero corrosion pixels in test and zero `belt_mark` in train.
- **Setup command:**
  ```bash
  cd Segmentation/data
  git clone --filter=blob:none --sparse --depth 1 \
      https://github.com/TheMakiran/BenchmarkELimages.git BenchmarkELimages
  cd BenchmarkELimages
  git sparse-checkout set dataset_20221008
  ```

### 2.2 BenchmarkELimages (`dataset_unlabelled`) — Large-Scale Pretraining Corpus

- **URL:** <https://github.com/TheMakiran/BenchmarkELimages> (see `dataset_unlabelled/` folder)
- **Contents:** External Dropbox link to **>150,000 unlabelled cell-level EL images**
  cropped from **2,573 module-level EL images** (>2,000 from a 911 kWp DC CSIR rooftop
  installation).
- **How we use it in SolarVortex:**
  - **Self-supervised pretraining (MAE / DINOv2 / SimCLR)** to learn EL-native encoders
    instead of relying solely on ImageNet RGB weights — directly tackling the 553-cell
    data-scarcity bottleneck.
  - **Semi-supervised segmentation** (teacher-student pseudo-labelling / consistency
    regularization) to train **SolarVortex-Lite** from a stronger teacher ensemble.
  - **Foundation model / VLM domain adaptation** (unsupervised visual representation
    alignment on real EL cell distributions).
- **Already used in published work:** Torpey et al.
  ([arXiv:2402.17611](https://arxiv.org/abs/2402.17611)) used 64,000 unlabelled EL images
  and planned to release 22,000. Training on unlabelled EL images is not new by itself.
- **Leakage risk:** these cells may come from the same modules as our labelled validation
  and test cells. Remove those modules and near-duplicates before any training.
- **Limited variety:** over 2,000 of the 2,573 modules came from one supplier, so the
  images may not represent other factories.

### 2.3 MSPS — External Production-Line Segmentation Validation

- **URL:** <https://zenodo.org/records/21549573>
- **License:** CC BY 4.0 (released 2026 by Zhao et al.)
- **Published contents:** **1,500 production-line EL images** (640×590 px) of
  monocrystalline silicon PV cells (two-cell string crops), with a reported
  **1,000 train / 500 test** split. The v1 ZIP directory instead lists
  **1,004 train / 503 test image entries**. Do not drop the extra files or
  score the split until the difference is understood.
  Binary pixel-level defect masks covering **busbar breaks, black spots, and cracks**,
  independently annotated by two experts with a third expert adjudicating disagreements.
- **How we use it in SolarVortex:**
  - **External validation / cross-dataset generalization** for **SolarVortex-Lite** and
    **TopoEL-Seg**. Demonstrating strong performance on both `BenchmarkELimages`
    (multi-class, mixed mono/poly, 553 cells) and `MSPS` (production-line binary defect
    segmentation, 1,500 cells) eliminates the single-dataset criticism common in PV papers.
  - Testing zero-shot / few-shot fine-tuning transfer of models pretrained on
    `BenchmarkELimages` (or unlabelled EL) to an unseen factory camera and cell layout.
- **Limits:** defects cover only about 0.05% of pixels, with a mean size of 128 pixels.
  Labels are defect/no defect, so our classes must be merged before testing, and the
  merging rule fixed in advance. Report results without and with MSPS fine-tuning
  separately.
- **Audit first:** run `bash ServerTerminalRun/temp.txt msps-audit` from the
  server repo root. It verifies the pinned ZIP's checksum, pairs the images
  with both binary mask formats, and flags shared filename capture keys and
  exact or near image matches. It screens MSPS's left and right cell crops
  against the 695 original BenchmarkELimages cells. A capture key is not a
  verified physical module ID, and a hash screen can miss overlaps. Review
  the flagged pairs before choosing a test split or claiming independence.
- **Local audit of v1:** all 1,507 crops have matching binary masks, but 81
  test crops share 73 filename capture keys with training. The image screen
  found no exact decoded matches across the MSPS split or candidate matches
  against BenchmarkELimages. It flagged many similar crops within MSPS;
  these hash matches do not show that those crops repeat.
- **Published reference:** the authors report 87.4% mIoU for DACN-Lite and 89.3% for DACN
  ([dataset page](https://github.com/wch313/MSPS-Dataset)). They are not comparable with
  our EL-10 defect mIoU, which covers different classes and data.

### 2.4 UCF-EL-Defect — Secondary Multi-Class EL Segmentation Benchmark

- **URL:** <https://github.com/ucf-photovoltaics/UCF-EL-Defect>
- **Paper:** Fioresi et al., *Automated Defect Detection and Localization in Photovoltaic
  Cells Using Semantic Segmentation of Electroluminescence Images*, IEEE JPV
  (<https://ieeexplore.ieee.org/document/9650542>).
- **Contents:** Cell-level EL images, polygon/pixel annotations (`annotations.csv`),
  official `train_images.csv` / `test_images.csv` splits, and a 72-cell (6×12) module
  splitting utility.
- **How we use it in SolarVortex:**
  - Additional public benchmark for cross-dataset generalization and baseline comparison
    in **TopoEL-Seg** and **Adaptive EL-Seg**.
  - Baseline reference for fixed-grid (6×12) classical extraction vs. SolarVortex's
    format-agnostic YOLOv8-OBB extraction in **Paper 4 / Paper 5**.

---

## 3. Stage 2, Weak Supervision & Power-Loss Datasets

### 3.1 PVEL-AD (Photovoltaic Electroluminescence Anomaly Detection)

- **URL:** <https://github.com/binyisu/PVEL-AD>
- **Contents:** **36,543 near-infrared EL solar cell images** containing 1 anomaly-free
  class and **12 defect classes** with **40,358 bounding-box annotations**:
  - Frequent: `finger` (22,638 boxes), `black_core` (3,877), `crack` (2,797),
    `horizontal_dislocation` (1,582), `thick_line` (1,585), `short_circuit` (1,215).
  - Long-tail / rare: `vertical_dislocation` (271), `star_crack` (83), `printing_error` (48),
    `corner` (12), `fragment` (5), `scratch` (3).
- **How we use it in SolarVortex:**
  - **Box-prompted SAM / SAM2 pseudo-mask generation:** Prompt a foundation segmentation
    model (SAM2) with the 40,358 ground-truth defect boxes to generate a large-scale
    pseudo-segmentation corpus for pretraining or distilling **SolarVortex-Lite** and
    **TopoEL-Seg**.
  - **Stage 2 external benchmark:** Test binary and 12-class triage models (ConvNeXt-T,
    MobileNetV3, DenseNet-121) on a 36k-image public dataset.
  - **VLM grounding & long-tail evaluation:** Benchmark VLM defect recognition and
    open-vocabulary detection on rare classes (`star_crack`, `printing_error`, `corner`,
    `fragment`, `scratch`).

### 3.2 ELPV Dataset (ZAE Bayern)

- **URL:** <https://github.com/zae-bayern/elpv-dataset>
- **Paper:** Deitsch et al., *Automatic classification of defective photovoltaic module
  cells in electroluminescence images*, Solar Energy, 2019 (and EU PVSEC 2018).
- **Contents:** **2,624 grayscale cell-level EL images** (300×300 px) extracted from **44
  solar modules** (both monocrystalline and polycrystalline), annotated with continuous
  defect probability (`0.0`, `0.33`, `0.67`, `1.0`) and module technology (`mono`/`poly`).
- **How we use it in SolarVortex:**
  - Canonical public benchmark for **Stage 2 binary/graded triage** comparability with
    prior literature.
  - Zero-shot / few-shot **VLM classification** baseline (comparing VLM prompting vs.
    supervised ConvNeXt-T).
- **Overlap warning:** A subset of ZAE Bayern images is included inside `BenchmarkELimages`.
  Do not treat `ELPV` and `BenchmarkELimages` as strictly independent without deduplicating.

### 3.3 SIPV-EL (EL Images Paired with I-V Curve Power Production)

- **URL:** <https://zenodo.org/records/14439369>
- **Contents:** **24.7 GB** dataset of monocrystalline and polycrystalline silicon PV
  cell EL images paired with **energetic production computed from I-V curves**.
- **How we use it in SolarVortex:**
  - **Physics-grounded severity scoring (Paper 4 — End-to-End SolarVortex):** Most
    segmentation papers stop at pixel mIoU. Using SIPV-EL, we can run Stage 3 segmentation
    (predicted crack / inactive / gridline area fractions) and test whether segmented
    defect geometry predicts actual **I-V power degradation** — turning pixel masks into
    physically validated severity scores.
  - **VLM diagnostic reasoning:** Evaluate whether a segmentation-grounded VLM can
    estimate power-loss impact more accurately than an image-only VLM.

---

## 4. Stage 1 — Module-Level EL Extraction & Preprocessing Resources

### 4.1 CWRU SDLE Research Center EL Dataset & `pvimage`

- **Dataset URL:** <https://osf.io/4qrtv/>
- **Code / Preprocessing URL:** <https://github.com/cwru-sdle/pvimage>
- **Contents:** Lab and field PV module EL images collected under accelerated and outdoor
  exposure protocols, alongside the `pvimage` Python library for lens-distortion removal,
  module orientation normalization, and registration.
- **How we use it in SolarVortex:**
  - Reference baseline for classical module registration vs. YOLOv8-OBB extraction (**Paper 5**).
  - Source attribution and overlap verification for `SDLE_*` samples in Stage 1 and Stage 3.

### 4.2 SolarVortex Internal Stage 1 & Stage 2 Datasets (Held Outside Repository)

Documented in [`README.md`](./README.md) and [`Raj_Paper/solarvortexpaperv2.md`](./Raj_Paper/solarvortexpaperv2.md):

- **Stage 1 (Module-level EL, OBB-annotated):** 4,392 images aggregated across ARTS,
  SDLE, and BMRK sources (full 144-/208-cell modules and partial captures).
- **Stage 2 (Cell-level EL, binary OK / B-grade):** 9,392 cells.
- **Publication rule:** Clearly distinguish private/internal datasets from public
  datasets in every table, and run a cross-stage module-ID audit before publishing any
  joint end-to-end numbers.

---

## 5. Multi-Modal & VLM / MLLM Evaluation Datasets

### 5.1 DuraMAT PV-LLM Multi-Modal Image Database

- **Zenodo Archive (54.6 GB):** <https://zenodo.org/records/15930823>
- **GitHub Repository:** <https://github.com/DuraMAT/PV-LLM>
- **DuraMAT DataHub:** <https://datahub.duramat.org/dataset/llm-pv-image>
- **Contents:** Curated benchmark of labeled PV images across **three modalities** —
  **Visible (RGB)**, **Electroluminescence (EL)**, and **Infrared (IR)** — specifically
  designed to evaluate multimodal LLMs / VLMs on zero-shot and few-shot PV fault
  classification and degradation analysis.
- **How we use it in SolarVortex:**
  - **Primary VLM benchmark (Paper 6):** Evaluate open-weight VLMs (e.g., Qwen2.5-VL,
    InternVL, LLaVA) and segmentation-grounded SolarVortex-VLM pipelines on EL, IR, and
    Visible PV tasks using an established community benchmark.
  - Measure hallucination rates, calibration, and accuracy gains from supplying Stage 1–3
    structured predictions as visual/textual context to the VLM.

### 5.2 InfraredSolarModules (Raptor Maps)

- **URL:** <https://github.com/RaptorMaps/InfraredSolarModules>
- **Paper:** Millendorf et al., ICLR 2020 Workshop on AI for Earth Sciences.
- **Contents:** **20,000 real-world UAV thermal IR images** (24×40 px) of solar modules
  across **12 classes**: `No-Anomaly` (10,000) and 11 anomaly classes (`Cell` single hot
  spot 1,877, `Cell-Multi` 1,288, `Cracking` 941, `Hot-Spot` thin-film, `Hot-Spot-Multi`,
  `Shadowing` 1,056, `Diode` 1,499, `Diode-Multi`, `Vegetation` 1,639, `Soiling` 205,
  `Offline-Module` 828).
- **How we use it in SolarVortex:**
  - **Cross-modal VLM paper (Paper 6):** Test whether a single unified PV-VLM or adapter
    generalizes from high-resolution lab/factory EL imagery to low-resolution UAV thermal
    IR imagery.
  - **Multi-stage fleet triage framing:** Farm-level UAV IR flags suspect modules ->
    EL SolarVortex inspects flagged modules at cell/pixel resolution.

### 5.3 PV-Multi-Defect (Surface RGB Defect Detection)

- **URL:** <https://github.com/CCNUZFW/PV-Multi-Defect>
- **Contents:** Visible-spectrum PV panel surface defect detection dataset covering 5
  classes (broken areas, bright spots, black/gray border areas, scratched areas,
  non-electricity/black areas).
- **How we use it in SolarVortex:**
  - Optional RGB modality benchmark for **Paper 6 (Multi-Modal PV-VLM)** to contrast
    visible surface defects against subsurface EL defects (cracks, inactive cells,
    finger interruptions invisible in RGB).

---

## 6. Cross-Dataset Overlap & Data Hygiene Rules

1. **Known nested provenance:**
   - `BenchmarkELimages` explicitly includes selected cells from **CWRU SDLE** (`osf.io/4qrtv`)
     and **ZAE Bayern ELPV** (`zae-bayern/elpv-dataset`), plus private CSIR/CFV/ARTsolar data.
   - SolarVortex Stage 1 cites `ARTS`, `SDLE`, and `BMRK` (`pratt2023benchmark`).
   - **Rule:** Never evaluate a model trained on `BenchmarkELimages` on `ELPV` or `CWRU SDLE`
     as an "independent test set" without running perceptual-hash (pHash / dHash) and
     module-ID deduplication first.
   - **Candidate external EL segmentation benchmarks:** `MSPS` and `UCF-EL-Defect`.
     Check both cross-dataset overlap and each dataset's own split. The
     [MSPS audit](#23-msps--external-production-line-segmentation-validation)
     is required before treating its official split as independent.

2. **Module-level grouping:**
   - Always split by **physical module ID** (e.g., `SOURCE_MODULE` prefix), never randomly
     by cell filename. Cells from the same module share camera gain, illumination, wafer
     batch, and degradation history.
   - **Measured leakage in the official `dataset_20221008` split:** 36 of 72 test cells and
     26 of 70 validation cells come from modules also in training, judged by filename
     number. Report official-split results separately.
   - **Filename numbers are not reliable module IDs.** Some CFVS and ARTS modules were
     photographed several times under different numbers, SDLE panels are named later in the
     filename, and BMRK cells do not name a module. Use `module_group` in
     [`folds.py`](Segmentation/datasets/folds.py), not the filename number.
   - **Labelled cells by source prefix:** CSIR 231, ARTS 194, CFVS 187, BMRK 65, SDLE 18.
     The three largest can each be held out to test on an unseen source.
   - **Misaligned masks:** at least 13 of the 695 cells have label masks that do not line up
     with the image. The list is in [`folds.py`](Segmentation/datasets/folds.py).

3. **No test-time leakage from pre-baked augmentations:**
   - In `BenchmarkELimages`, `flip_180_`, `mirror_180_`, and `rotate_180_` files belong
     strictly to the training fold of their parent original image.

4. **Explicit missing-class disclosure:**
   - Document absent classes per split (e.g., no `corrosion` in `module_grouped` seed-42
     test; no `belt_mark` in train). Use `PVEL-AD` or `MSPS` when making broader defect
     recall claims.

5. **License & citation verification before submission:**
   - Verify each dataset's current license (`CC BY 4.0` for MSPS, repository license for
     GitHub/Zenodo assets, institutional permissions for private Stage 1/2 images) and
     cite the primary dataset papers accurately.

---

## 7. Dataset-to-Paper Mapping

| Paper Track (see [`RESEARCH_AND_PUBLISHING_ROADMAP.md`](./RESEARCH_AND_PUBLISHING_ROADMAP.md)) | Primary Training / Eval Datasets | External Validation / Pretraining Datasets |
|---|---|---|
| **Paper 1 — SolarVortex-Lite** | `BenchmarkELimages (dataset_20221008)` | `MSPS` (external seg validation), `BenchmarkELimages (unlabelled)` (optional SSL/distillation) |
| **Paper 2 — TopoEL-Seg** | `BenchmarkELimages (dataset_20221008)` | `MSPS`, `UCF-EL-Defect` (cross-domain seg), `PVEL-AD` (box-to-mask pretraining study) |
| **Paper 3 — Adaptive EL-Seg** | `BenchmarkELimages (dataset_20221008)`, `MSPS`, `UCF-EL-Defect` | `BenchmarkELimages (unlabelled)` (SSL ablation across 3 distinct EL seg datasets) |
| **Paper 4 — End-to-End SolarVortex** | Internal Stage 1 + Internal Stage 2 + `BenchmarkELimages` | `SIPV-EL` (linking defect masks to I-V curve power loss / severity scoring) |
| **Paper 5 — Stage 1 Geometric Extraction** | Internal Stage 1 OBB + `CWRU SDLE` | `UCF-EL-Defect` (fixed 6×12 baseline vs. OBB) |
| **Paper 6 — VLMs & Foundation Models for PV Inspection** | `BenchmarkELimages`, `PVEL-AD`, `DuraMAT PV-LLM` | `MSPS`, `ELPV`, `InfraredSolarModules`, `PV-Multi-Defect`, `SIPV-EL` |
