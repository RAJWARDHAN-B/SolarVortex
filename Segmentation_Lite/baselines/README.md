# Segmentation Lite Baselines

## 1. Dataset and split status

The primary dataset is [BenchmarkELimages](https://github.com/TheMakiran/BenchmarkELimages),
version `dataset_20221008`. Its files are present on the development Mac. A local
audit of `module_grouped`, split seed `42`, completed successfully and found no
module-ID overlap:

| Split | Original cells | Samples including augmentations | Source modules |
|---|---:|---:|---:|
| Train | 549 | 1,863 | 363 |
| Validation | 74 | 74 | 45 |
| Test | 72 | 72 | 45 |

Augmented copies are restricted to training. This checks grouping according to
the dataset's source-module identifiers; it does not establish independence from
other datasets. The training split has no native `belt_mark` pixels, and the test
split has no corrosion pixels. Corrosion recall is undefined on this test split;
false-positive corrosion predictions can still be counted.

Keep the split for initial exploration. For stronger corrosion evidence, first
audit how many distinct development modules contain corrosion. If sufficient,
plan a separate module-grouped cross-validation study using development data;
the shared runner does not currently implement that workflow. Alternatively,
obtain independent annotated corrosion data and verify provenance and compatible
labels before using it for external evaluation. Do not pick a new test seed based
on test results, and disclose any changes to the evaluation protocol.

The dataset and split are ready **locally**, but the server's dataset, environment,
and CUDA have not been verified from this workspace. Run the audit there before
training and compare the saved manifest and content hashes with the local audit.
The [previous saved audit](../../Segmentation/results/runs/audits/20261025T175237247532Z/dataset_audit.json)
has the same split counts and content hashes as the local audit.
Also confirm whether this test split has previously influenced model or protocol
choices before treating it as an untouched final test.

## 2. Initial comparison

Start new runs; do not overwrite or delete previous experiments. The first
three models are supported by the shared runner:

| Model | Runner name | Purpose |
|---|---|---|
| U-Net with ResNet-34 | `unet-resnet34` | Encoder-decoder reference |
| DeepLabV3+ with ResNet-34 | `deeplabv3plus` | CNN reference |
| SegFormer-B0 | `segformer-b0` | Compact transformer reference |
| MobileNet-based segmenter | Not yet supported | Lightweight reference; add before the final comparison |

The commands below are an initial, scratch-initialized exploration using the
same grouped split, native 29-class targets, cross-entropy, batch size, and
training budget. Learning rates differ by model as in the shared run guide and
are recorded explicitly. Fifty epochs is an initial budget, not proof of
convergence. Use validation to assess training and choose a final protocol;
repeat final comparisons with multiple training seeds.

EL-10 results are derived by summing native-class probabilities into ten groups
before argmax; this is **not** a model trained directly on ten labels. Report
per-class EL-29 metrics, derived EL-10 and defect-only EL-10 IoU/Dice, support,
and missing classes. Ground-truth `meas_artifact` pixels are ignored for EL-10
evaluation. See [the segmentation guide](../../Segmentation/README.md) for the
taxonomy and metric policies.

## 3. Prepare the server and audit

From the server's `SolarVortex/Segmentation` directory, activate the existing
Python environment. The data directory should contain
`BenchmarkELimages/dataset_20221008`; use `--data-root <path>` on commands if it
is elsewhere. If it is missing, follow the download instructions in the
[server run guide](../../Segmentation/how_to_run.md).

```bash
python -m training.run audit --split module_grouped --split-seed 42
python -m unittest evaluation.test_metrics training.test_run training.test_models -v
```

Check the audit's split manifest, module overlap, class coverage and dataset
hashes. Each training run also saves its own audit and split. Stop and investigate
if the expected data or grouping does not match; do not choose a different seed
to improve test scores.

Verify CUDA and run one training/validation batch per model:

```bash
nvidia-smi
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print((torch.ones(2, 2, device='cuda') @ torch.ones(2, 2, device='cuda')).cpu())"
python -m training.run smoke --model unet-resnet34 --init scratch --batch-size 2 --device cuda
python -m training.run smoke --model deeplabv3plus --init scratch --batch-size 2 --device cuda
python -m training.run smoke --model segformer-b0 --init scratch --batch-size 2 --device cuda
```

Smoke tests are not benchmark results and do not save trained checkpoints. Resolve
failures before training; use the same batch size where feasible.

### JupyterLab

Use JupyterLab for checks and graphs, with an existing conda environment selected
as the notebook kernel. JupyterLab and Jupyter Notebook are already installed on
the server; neither is a separate training pipeline. In a notebook cell, verify
the selected interpreter and an actual GPU operation:

```python
import sys
import torch

print("Python:", sys.executable)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda"))
```

If CUDA is unavailable or the operation fails, resolve the environment or GPU
issue before training. Python and Jupyter being installed alone do not establish
that the selected kernel has the required dependencies or working CUDA.

The
[Jupyter section of the server guide](../../Segmentation/how_to_run.md#10-run-from-jupyter-instead)
shows how to call the same runner from a notebook. For remote access, bind
JupyterLab to `127.0.0.1`, use SSH port forwarding and retain its authentication
token.

For long training runs, use a server terminal inside `tmux` so they can continue
after a browser or SSH disconnect. For example, after verifying `tmux` is
available:

```bash
tmux new -s segmentation-lite
conda activate <environment-name>
cd /path/to/SolarVortex/Segmentation
```

Run the commands below there. Detach with `Ctrl-b` followed by `d`, and later
reconnect with `tmux attach -t segmentation-lite`. Use the same verified
environment as the notebook kernel.

## 4. Train fresh exploratory baselines

Run sequentially from `SolarVortex/Segmentation`:

```bash
python -m training.run train --model unet-resnet34 --init scratch --loss ce --split module_grouped --split-seed 42 --epochs 50 --batch-size 4 --learning-rate 0.0001 --seed 42 --device cuda --run-name lite-explore-ce-seed42
python -m training.run train --model deeplabv3plus --init scratch --loss ce --split module_grouped --split-seed 42 --epochs 50 --batch-size 4 --learning-rate 0.0001 --seed 42 --device cuda --run-name lite-explore-ce-seed42
python -m training.run train --model segformer-b0 --init scratch --loss ce --split module_grouped --split-seed 42 --epochs 50 --batch-size 4 --learning-rate 0.00005 --seed 42 --device cuda --run-name lite-explore-ce-seed42
```

Each model has its own directory under `results/runs/<model>/<run-name>/`.
Choose a new run name if it already exists or any setting changes. The runner
selects the best checkpoint by **minimum validation cross-entropy**, not
defect-only IoU. It does not evaluate the test set during training.

## 5. Review validation results

```bash
python -m training.run evaluate --run-dir results/runs/unet-resnet34/lite-explore-ce-seed42 --eval-split val --figures 20
python -m training.run evaluate --run-dir results/runs/deeplabv3plus/lite-explore-ce-seed42 --eval-split val --figures 20
python -m training.run evaluate --run-dir results/runs/segformer-b0/lite-explore-ce-seed42 --eval-split val --figures 20
```

Compare defect-class IoU/Dice, confusion matrices, and prediction panels,
especially missed cracks and errors on normal structures. Check the saved
configurations, split hashes, class support, and loss curves before interpreting
differences. Record findings and links in [Paper.md](../Paper.md).

## 6. Complete the benchmark

1. Implement and smoke-test a MobileNet-based segmenter with the same runner
   and evaluation protocol; compare it with the other baselines.
2. Decide the training budget and settings from validation, then run multiple
   training seeds with distinct names. Keep the split fixed unless a separately
   specified grouped cross-validation protocol is used.
3. Measure batch-1 GPU latency, throughput, peak memory, and parameters under
   the same resolution, precision, hardware, warm-up, and timing methodology.
   The existing evaluation duration is not a dedicated latency benchmark.
4. Freeze model choices and the evaluation protocol before held-out testing.
   Report missing-class support and retain all run artifacts. Investigate MSPS
   separately for external testing only after checking provenance and label
   compatibility.

The runner saves configuration, source snapshot, split, dataset audit, history,
plots, checkpoints and evaluation reports under `Segmentation/results/runs/`.
See the [server run guide](../../Segmentation/how_to_run.md) for artifact layout,
evaluation and resume instructions.
