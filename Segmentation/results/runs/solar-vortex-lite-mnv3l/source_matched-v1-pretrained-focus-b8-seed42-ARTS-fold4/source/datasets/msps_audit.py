"""Audit the pinned MSPS release without extracting files or scoring models."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from datasets.folds import _pairs

URL = "https://zenodo.org/api/records/21549573/files/MSPS.zip/content"
MD5 = "25d8fdaa8c9f2f7cf114d9c1f44c0bce"
DATA = Path(__file__).resolve().parents[1] / "data"
DOCUMENTED_COUNTS = {"train": 1000, "test": 500}
SIZE = (640, 590)
NEAR_DISTANCE = 10
TRANSFORMS = (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM, Image.Transpose.ROTATE_180)


def verify_archive(path: Path) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != MD5:
        raise ValueError(f"MSPS ZIP checksum mismatch for {path}: {digest}; expected {MD5}")


def ensure_archive(path: Path, download: bool) -> None:
    if path.exists() or not download:
        verify_archive(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the 360 MB MSPS release to {path}", flush=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        with urlopen(URL, timeout=60) as response:
            shutil.copyfileobj(response, tmp)
        tmp.flush()
        verify_archive(Path(tmp.name))
        path.hardlink_to(tmp.name)


def members(archive: ZipFile, split: str) -> list[str]:
    files = archive.namelist()
    if len(files) != len(set(files)):
        raise ValueError("MSPS archive contains duplicate member paths")
    folders = ("images", "labels01", "labels")
    names = [
        {Path(n).name for n in files if n.endswith(".png") and Path(n).parent.as_posix() == f"MSPS/{split}/{folder}"}
        for folder in folders
    ]
    if not names[0] or any(names[0] != group for group in names[1:]):
        raise ValueError(f"MSPS {split} images and the two mask encodings do not pair by filename")
    return sorted(names[0])


def mask_pixels(archive: ZipFile, prefix: str, name: str) -> int:
    masks = []
    for directory, foreground in (("labels01", 1), ("labels", 255)):
        path = f"{prefix}/{directory}/{name}"
        with Image.open(BytesIO(archive.read(path))) as image:
            values = np.asarray(image)
            if image.size != SIZE or values.ndim != 2 or not np.isin(values, (0, foreground)).all():
                raise ValueError(f"Invalid binary mask (expected 0/{foreground} at {SIZE}): {path}")
            masks.append(values != 0)
    compact, display = masks
    if not np.array_equal(compact, display):
        raise ValueError(f"MSPS mask encodings disagree: {prefix}/{name}")
    return int(compact.sum())


def difference_hash(image: Image.Image) -> int:
    small = np.asarray(image.resize((9, 9), Image.Resampling.LANCZOS))
    horizontal = small[:8, 1:] > small[:8, :-1]
    vertical = small[1:, :8] > small[:-1, :8]
    return int.from_bytes(np.packbits(np.concatenate((horizontal.ravel(), vertical.ravel()))).tobytes(), "big")


@dataclass(frozen=True)
class Fingerprint:
    pixels: str
    hashes: tuple[int, ...]


def fingerprint(gray: Image.Image, *, variants: bool = False) -> Fingerprint:
    digest = hashlib.sha256(f"{gray.width}x{gray.height}:".encode() + gray.tobytes()).hexdigest()
    hashes = (difference_hash(gray),)
    if variants:
        hashes += tuple(difference_hash(gray.transpose(transform)) for transform in TRANSFORMS)
    return Fingerprint(digest, hashes)


def screen(queries: dict[str, Fingerprint], references: dict[str, Fingerprint]) -> dict:
    by_pixels: dict[str, list[str]] = defaultdict(list)
    for name, ref in references.items():
        by_pixels[ref.pixels].append(name)
    reference_hashes = [(name, value) for name, fp in sorted(references.items()) for value in fp.hashes]
    exact, nearest = {}, {}
    for name, fp in sorted(queries.items()):
        if fp.pixels in by_pixels:
            exact[name] = sorted(by_pixels[fp.pixels])
        hashed = fp.hashes[0]
        distance, match = min(((hashed ^ value).bit_count(), ref) for ref, value in reference_hashes)
        if distance <= NEAR_DISTANCE:
            nearest[name] = {"reference": match, "distance": distance}
    return {"queries": len(queries), "references": len(references),
            "exact_decoded_matches": exact, "nearest_hash_candidates": nearest}


def capture_keys(names: list[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = defaultdict(list)
    for name in names:
        key, separator, crop = Path(name).stem.rpartition("_")
        timestamp = key.rsplit("_", 1)[-1]
        if not separator or not crop.isdecimal() or len(timestamp) != 14 or not timestamp.isdecimal():
            raise ValueError(f"Unexpected MSPS capture filename: {name}")
        result[key].append(name)
    return result


def audit(archive: ZipFile, benchmark_root: Path) -> dict:
    originals, _ = _pairs(benchmark_root)
    if len(originals) != 695:
        raise ValueError(f"Expected 695 original BenchmarkELimages cells; found {len(originals)}")
    benchmark = {}
    for name, (path, _) in sorted(originals.items()):
        with Image.open(path) as image:
            benchmark[name] = fingerprint(image.convert("L"), variants=True)

    whole, halves, captures, stats = {}, {}, {}, {}
    for split, documented in DOCUMENTED_COUNTS.items():
        filenames = members(archive, split)
        captures[split] = capture_keys(filenames)
        whole[split], halves[split] = {}, {}
        defects: Counter[str] = Counter()
        prefix = f"MSPS/{split}"
        for name in filenames:
            with Image.open(BytesIO(archive.read(f"{prefix}/images/{name}"))) as image:
                if image.size != SIZE:
                    raise ValueError(f"Unexpected MSPS image size {image.size}: {prefix}/{name}")
                gray = image.convert("L")
            whole[split][name] = fingerprint(gray, variants=split == "train")
            middle = gray.width // 2
            for side, bounds in (("left", (0, middle)), ("right", (middle, gray.width))):
                crop = gray.crop((bounds[0], 0, bounds[1], gray.height))
                halves[split][f"{name}:{side}"] = fingerprint(crop, variants=split == "train")
            pixels = mask_pixels(archive, prefix, name)
            defects["positive_patches"] += int(pixels > 0)
            defects["foreground_pixels"] += pixels
        stats[split] = {"documented_patches": documented, "archive_patches": len(filenames),
                        "capture_keys": len(captures[split]), **defects}
        print(f"{split}: {len(filenames)} paired crops (release description: {documented})", flush=True)

    shared = {key: {split: captures[split][key] for split in DOCUMENTED_COUNTS}
              for key in sorted(captures["train"].keys() & captures["test"].keys())}
    comparisons = {
        "msps_test_vs_train_full": screen(whole["test"], whole["train"]),
        "msps_test_vs_train_halves": screen(halves["test"], halves["train"]),
        **{f"msps_{split}_halves_vs_benchmark": screen(halves[split], benchmark) for split in DOCUMENTED_COUNTS},
    }
    warnings = []
    if any(s["archive_patches"] != s["documented_patches"] for s in stats.values()):
        warnings.append("Archive and published split counts differ; confirm the intended split before scoring.")
    if shared:
        warnings.append("The split shares filename capture keys; these are candidates, not verified module IDs.")
    if any(item["exact_decoded_matches"] or item["nearest_hash_candidates"] for item in comparisons.values()):
        warnings.append("Review flagged image matches; perceptual hash matches alone do not establish overlap.")
    return {"release": "10.5281/zenodo.21549573", "archive_md5": MD5, "license": "CC BY 4.0",
            "splits": stats, "shared_capture_key_count": len(shared),
            "test_patches_sharing_capture_key": sum(len(pair["test"]) for pair in shared.values()),
            "shared_capture_keys": shared, "benchmark_original_cells": len(benchmark),
            "screen": {"space": "grayscale", "hash_bits": 128, "max_hamming_distance": NEAR_DISTANCE,
                       "reference_transforms": ["identity", "horizontal flip", "vertical flip", "180 degrees"],
                       "comparisons": comparisons}, "warnings": warnings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA / "MSPS/MSPS.zip")
    parser.add_argument("--benchmark", type=Path, default=DATA / "BenchmarkELimages/dataset_20221008")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download the pinned ZIP if not already present")
    args = parser.parse_args()
    if not args.benchmark.is_dir():
        raise FileNotFoundError(f"BenchmarkELimages data not found: {args.benchmark}")
    ensure_archive(args.archive, args.download)
    with ZipFile(args.archive) as archive:
        result = audit(archive, args.benchmark)
    if args.output.exists():
        if json.loads(args.output.read_text()) != result:
            raise ValueError(f"Refusing to overwrite a different audit: {args.output}")
    else:
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(f"{result['shared_capture_key_count']} shared filename capture keys "
          f"({result['test_patches_sharing_capture_key']} test crops)")
    for name, values in result["screen"]["comparisons"].items():
        print(f"{name}: {len(values['exact_decoded_matches'])} exact decoded matches; "
              f"{len(values['nearest_hash_candidates'])} nearest hash candidates")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    print(f"Saved audit: {args.output.resolve()}")


if __name__ == "__main__":
    main()
