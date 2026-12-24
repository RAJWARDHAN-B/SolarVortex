"""Compare crack widths in the labels, the EL images and saved validation predictions.

Kept outside Segmentation/evaluation because server launchers verify that folder's source.
Run from Segmentation/ without changing the project environment:

uv run --no-project --python 3.11 --with numpy,scipy,scikit-image,pillow,matplotlib \
    python ../Segmentation_Lite/analysis/crack_label_width.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, map_coordinates
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data/BenchmarkELimages/dataset_20221008")
RUNS = {
    "Lite-MNV3-S pretrained": "solar-vortex-lite-mnv3s/capacity-pretrained-focus-b8-seed42",
    "Lite-MNV3-L pretrained": "solar-vortex-lite-mnv3l/capacity-pretrained-focus-b8-seed42",
    "DeepLabV3+/MNV3-L pretrained": "deeplabv3plus-mnv3l/capacity-pretrained-focus-b8-seed42",
    "DeepLabV3+/R34 pretrained": "deeplabv3plus/capacity-pretrained-focus-b8-seed42",
    "DeepLabV3+/R34 scratch CE+Dice": "deeplabv3plus/lite-explore-cedice-b8-seed42",
    "U-Net++ scratch CE+Dice": "unetpp/ce-dice-seed42",
}
OUTPUT = Path(__file__).resolve().parent / "crack_label_width"
CRACK = (10, 14)  # native crack_rbn_edge and crack, merged as in EL-10
IGNORED = 23
MISALIGNED = {"CSIR_00092_r12_c5.png", "CSIR_00094_r16_c5.png"}  # see label_alignment.py
OFFSETS = np.arange(-14, 14.01, 0.5)
CENTRE = len(OFFSETS) // 2


def read(path):
    return np.array(Image.open(path))


def files(folder):
    return {path.name: path for path in Path(folder).rglob("*.png")}


def straight_points(mask):
    """Centre-line points and unit normals, skipping junctions and sharp bends."""
    points = np.argwhere(skeletonize(mask))
    if len(points) < 12:
        return np.empty((0, 4))
    tree, rows = cKDTree(points), []
    for point in points:
        near = points[tree.query_ball_point(point, 6)]
        if len(near) < 8:
            continue
        centred = near - near.mean(0)
        values, vectors = np.linalg.eigh(centred.T @ centred)
        if values[0] / values[1] <= 0.05:
            rows.append((*point, *vectors[:, 0]))
    return np.array(rows).reshape(-1, 4)


def sample(array, lines, order):
    y = lines[:, 0, None] + lines[:, 2, None] * OFFSETS
    x = lines[:, 1, None] + lines[:, 3, None] * OFFSETS
    return map_coordinates(array.astype(float), [y, x], order=order, mode="constant", cval=np.nan if order else 0)


def smooth_along(lines, profiles):
    tree, result = cKDTree(lines[:, :2]), np.empty_like(profiles)
    for index, line in enumerate(lines):
        near = tree.query_ball_point(line[:2], 4)
        group = profiles[near].copy()
        flipped = lines[near, 2:] @ line[2:] < 0
        group[flipped] = group[flipped][:, ::-1]
        result[index] = group.mean(0)
    return result


def run_width(values, centre):
    hits = [i for i in range(centre - 6, centre + 7) if 0 <= i < len(values) and values[i]]
    if not hits:
        return np.nan
    first = last = min(hits, key=lambda i: abs(i - centre))
    while first > 0 and values[first - 1]:
        first -= 1
    while last < len(values) - 1 and values[last + 1]:
        last += 1
    return (last - first + 1) * 0.5


def dark_line(profile):
    """Return whether a dark line is visible, its depth, background and half-depth width."""
    ends = np.r_[profile[:7], profile[-7:]]
    background = np.median(ends)
    lowest = CENTRE - 8 + int(np.argmin(profile[CENTRE - 8:CENTRE + 9]))
    depth = background - profile[lowest]
    visible = depth > max(3 * ends.std(), 6)
    width = run_width(profile < background - depth / 2, lowest) if visible else np.nan
    return visible, depth, background, width


def quartiles(values):
    return [round(float(value), 2) for value in np.nanpercentile(values, (25, 50, 75))]


def tolerant_scores(pairs, radius):
    window = np.ones((2 * radius + 1,) * 2, bool)
    grow = (lambda mask: binary_dilation(mask, window)) if radius else (lambda mask: mask)
    hit = predicted = found = labelled = 0
    for truth, prediction in pairs:
        hit += (prediction & grow(truth)).sum()
        found += (truth & grow(prediction)).sum()
        predicted += prediction.sum()
        labelled += truth.sum()
    precision, recall = hit / predicted, found / labelled
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4)}


def main():
    masks, images = {}, {}
    for split in ("train", "val", "test"):
        masks |= files(DATA / f"el_masks_{split}")
        images |= files(DATA / f"el_images_{split}")
    reports = {name: files(sorted(Path("results/runs", run, "evaluation").glob("val-*/predictions"))[-1])
               for name, run in RUNS.items()}
    names = sorted(next(iter(reports.values())))
    assert len(names) == 74 and all(sorted(report) == names for report in reports.values())
    names = [name for name in names if name not in MISALIGNED]
    rng = np.random.default_rng(0)
    pairs = {name: [] for name in RUNS}
    truths, points, control = [], [], {1: [], 2: [], 3: [], 4: []}
    area = {name: [0, 0] for name in ("Label", *RUNS)}
    for name in names:
        native = read(masks[name])
        truth, valid = np.isin(native, CRACK), native != IGNORED
        predictions = {key: np.isin(read(report[name]), CRACK) & valid for key, report in reports.items()}
        truths.append(truth)
        for key, prediction in predictions.items():
            pairs[key].append((truth, prediction))
        for key, mask in {"Label": truth, **predictions}.items():
            area[key][0] += int(mask.sum())
            area[key][1] += int(skeletonize(mask).sum())
        lines = straight_points(truth)
        if not len(lines):
            continue
        image = np.array(Image.open(images[name]).convert("L")).astype(float)
        profiles = sample(image, lines, 1)
        clear = (sample(truth | (native == 0), lines, 0) > 0.5).all(1) & np.isfinite(profiles).all(1)
        lines, profiles = lines[clear], profiles[clear]
        if not len(lines):
            continue
        smoothed = smooth_along(lines, profiles)
        label = sample(truth, lines, 0) > 0.5
        predicted = {key: sample(mask, lines, 0) > 0.5 for key, mask in predictions.items()}
        for i, profile in enumerate(smoothed):
            points.append((name, *dark_line(profile), run_width(label[i], CENTRE),
                           {key: run_width(value[i], CENTRE) for key, value in predicted.items()}))
        # Control: sharp synthetic cracks of known width on the same centre-lines, with noise.
        canvas = np.zeros(truth.shape, bool)
        canvas[skeletonize(truth)] = True
        for width in control:
            shape = np.zeros((3, 3), bool) if width == 1 else np.ones((width, width), bool)
            mask = canvas if width == 1 else binary_dilation(canvas, shape)
            fake = 120 - 30 * mask + rng.normal(0, 4, truth.shape)
            control[width] += [dark_line(profile)[3] for profile in smooth_along(lines, sample(fake, lines, 1))]

    source = np.array([row[0] for row in points])
    visible = np.array([row[1] for row in points])
    depth, background, dark, label = (np.array([row[i] for row in points], float) for i in (2, 3, 4, 5))
    result = {
        "scope": "72 validation images (2 with misaligned masks excluded), native crack and crack_rbn_edge; cross-sections use straight, isolated cracks",
        "cross_sections": len(points), "images_with_cross_sections": len(set(source)),
        "visible_dark_line_fraction": round(float(visible.mean()), 3),
        "label_width_px_quartiles": quartiles(label[visible]),
        "image_dark_line_width_px_quartiles": quartiles(dark[visible]),
        "control_known_to_measured_median_px": {str(k): quartiles(v)[1] for k, v in control.items()},
        "mean_width_area_over_length_px": {key: round(a / max(l, 1), 2) for key, (a, l) in area.items()},
        "by_source": {}, "models": {}, "ideal_wider_prediction": {},
    }
    for prefix in sorted({name.split("_")[0] for name in source}):
        chosen = np.array([name.startswith(prefix) for name in source])
        result["by_source"][prefix] = {
            "images": len(set(source[chosen])), "points": int(chosen.sum()),
            "label_median_px": quartiles(label[chosen & visible])[1], "image_median_px": quartiles(dark[chosen & visible])[1]}
    for key in RUNS:
        width = np.array([row[6][key] for row in points])
        found = np.isfinite(width)
        result["models"][key] = {
            "predicted_width_px_quartiles": quartiles(width[found & visible]),
            "contrast_found": round(float(np.median(depth[found] / background[found])), 3),
            "contrast_missed": round(float(np.median(depth[~found] / background[~found])), 3),
            "visible_fraction_missed": round(float(visible[~found].mean()), 3),
            "scores": {f"{radius}px": tolerant_scores(pairs[key], radius) for radius in (0, 1, 2, 3)}}
    for extra in (1, 2):
        wider = [(truth, binary_dilation(truth, np.ones((2 * extra + 1,) * 2, bool))) for truth in truths]
        result["ideal_wider_prediction"][f"{extra}px_each_side"] = tolerant_scores(wider, 0)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

    # Example crops: the most crack-dense window from one image of each main source.
    examples = {}
    for name, truth in zip(names, truths):
        prefix = name.split("_")[0]
        if prefix in ("ARTS", "CFVS", "CSIR") and name in set(source) and truth.sum() > examples.get(prefix, (0,))[0]:
            examples[prefix] = (truth.sum(), name, truth)
    figure, axes = plt.subplots(3, 3, figsize=(9, 9))
    for row, (_, name, truth) in zip(axes, examples.values()):
        size, best = 64, (-1, 0, 0)
        for y in range(0, truth.shape[0] - size + 1, 16):
            for x in range(0, truth.shape[1] - size + 1, 16):
                best = max(best, (int(truth[y:y + size, x:x + size].sum()), y, x))
        window = np.s_[best[1]:best[1] + size, best[2]:best[2] + size]
        image = np.array(Image.open(images[name]).convert("L"))[window]
        prediction = np.isin(read(reports["Lite-MNV3-L pretrained"][name]), CRACK)[window]
        for axis, mask, colour, title in zip(row, (None, truth[window], prediction), (None, "red", "cyan"),
                                             (name, "Label", "Lite-MNV3-L")):
            axis.imshow(image, cmap="gray", interpolation="nearest")
            if mask is not None and mask.any():
                axis.contour(mask, levels=[0.5], colors=colour, linewidths=1)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUTPUT / "examples.png", dpi=150)


if __name__ == "__main__":
    main()
