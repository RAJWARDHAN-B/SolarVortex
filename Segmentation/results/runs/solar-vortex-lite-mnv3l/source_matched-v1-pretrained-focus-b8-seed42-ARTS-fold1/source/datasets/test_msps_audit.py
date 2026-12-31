import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from datasets.msps_audit import SIZE, capture_keys, ensure_archive, fingerprint, mask_pixels, members, screen


def png(pixels: np.ndarray) -> bytes:
    with BytesIO() as stream:
        Image.fromarray(pixels).save(stream, format="PNG")
        return stream.getvalue()


class MspsAuditTests(unittest.TestCase):
    def test_verified_download_is_reused_and_bad_cache_is_not_overwritten(self):
        payload = b"test archive"
        with TemporaryDirectory() as directory, \
                patch("datasets.msps_audit.MD5", hashlib.md5(payload).hexdigest()), \
                patch("datasets.msps_audit.urlopen", return_value=BytesIO(payload)) as download:
            path = Path(directory) / "data/MSPS.zip"
            ensure_archive(path, download=True)
            self.assertEqual(path.read_bytes(), payload)
            ensure_archive(path, download=True)
            path.write_bytes(b"bad cache")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                ensure_archive(path, download=True)
            self.assertEqual(path.read_bytes(), b"bad cache")
            download.assert_called_once()

    def test_archive_pairs_masks_and_detects_disagreement(self):
        first = "First_101_20210705143317_5.png"
        second = "First_101_20210705143317_6.png"
        mask = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
        mask[5, 10] = 1
        with ZipFile(BytesIO(), "w") as archive:
            for name in (first, second):
                archive.writestr(f"MSPS/test/images/{name}", png(mask))
                archive.writestr(f"MSPS/test/labels01/{name}", png(mask))
            archive.writestr(f"MSPS/test/labels/{first}", png(mask * 255))
            with self.assertRaisesRegex(ValueError, "do not pair"):
                members(archive, "test")
            archive.writestr(f"MSPS/test/labels/{second}", png(np.zeros_like(mask)))

            names = members(archive, "test")
            self.assertEqual(capture_keys(names), {"First_101_20210705143317": [first, second]})
            self.assertEqual(mask_pixels(archive, "MSPS/test", first), 1)
            with self.assertRaisesRegex(ValueError, "mask encodings disagree"):
                mask_pixels(archive, "MSPS/test", second)

    def test_screen_distinguishes_exact_pixels_from_flipped_hash_match(self):
        rng = np.random.default_rng(42)
        reference = Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8))
        unrelated = Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8))
        queries = {
            "exact": fingerprint(reference),
            "flipped": fingerprint(reference.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
            "unrelated": fingerprint(unrelated),
        }
        report = screen(queries, {"original": fingerprint(reference, variants=True)})
        self.assertEqual(report["exact_decoded_matches"], {"exact": ["original"]})
        self.assertEqual(report["nearest_hash_candidates"],
                         {key: {"reference": "original", "distance": 0} for key in ("exact", "flipped")})
