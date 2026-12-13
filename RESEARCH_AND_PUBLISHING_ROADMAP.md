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

---

## 2. Recommended Paper Portfolio

## Paper 1: SolarVortex-Lite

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
6. Produce a module-level defect summary.
7. Measure propagation of Stage 1 extraction errors.
8. Perform a user or manufacturing-line workflow evaluation.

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

docs/
  RESEARCH_AND_PUBLISHING_ROADMAP.md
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

---

## 8. Publication Readiness Checklist

Before submitting a paper:

- [ ] Split and seed were frozen before test evaluation.
- [ ] Training, validation, and test leakage has been checked.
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

The most defensible next 8–12 weeks are:

1. Freeze the Stage 3 module-grouped test protocol.
2. Complete baseline models and five controlled ablations.
3. Complete real latency and memory benchmarks.
4. Build one lightweight model and test it against the existing baselines.
5. Add native-detail and strip-context modules one at a time.
6. Add module-level cross-validation.
7. Create SolarVortex-Lite paper tables and figures.
8. Build the accuracy-oriented TopoEL-Seg variant only after the Lite ablations.
9. Implement the end-to-end Stage 1/2/3 summary and latency measurements.
10. Decide whether an adaptive EL-Seg framework is strong enough for a separate paper.

The first paper should be deployable and narrow. The second should be
accuracy/topology-oriented. The combined pipeline paper should only be started after
all stage-specific results are stable.
