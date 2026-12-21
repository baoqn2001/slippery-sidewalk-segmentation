"""Synthetic unit tests for anonymize.py (offline, no model download).

From code/, with the misis-cv environment active:
    python data_prep/tests/test_anonymize.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anonymize as an  # noqa: E402


class TestAnonymizeLogic(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = an.Config()

    def test_burst_grouping(self) -> None:
        names = [
            "V01_S000_K01_n+6.jpg",
            "V01_S000_K01.jpg",
            "V01_S000_K01_n-6.jpg",
            "V01_S000_K01_n-3.jpg",
            "V01_S000_K01_n+3.jpg",
            "standalone.jpg",
        ]
        bursts = an.group_bursts([Path(n) for n in names])
        self.assertEqual(len(bursts), 2)
        self.assertEqual([off for off, _ in bursts[0]], [-6, -3, 0, 3, 6])
        self.assertEqual([off for off, _ in bursts[1]], [0])

    def test_face_size_and_consensus_filters(self) -> None:
        H = 1080
        # Normal face caught by one detector passes.
        small = an.Detection("face", 500, 100, 560, 175, 0.72, "yunet")
        # Giant snowbank hallucination (> 30% H) is rejected even at high score.
        giant = an.Detection("face", 100, 300, 750, 1000, 0.90, "y8")
        # Oversized single-detector box (> 14% H = 151 px) without consensus is rejected.
        oversized_fp = an.Detection("face", 800, 400, 990, 610, 0.82, "yunet")
        # Oversized real close-up face agreed by both detectors passes.
        closeup_yn = an.Detection("face", 200, 150, 380, 350, 0.88, "yunet")
        closeup_y8 = an.Detection("face", 205, 155, 378, 348, 0.79, "y8")

        primary, secondary = an.filter_faces(
            [small, oversized_fp, closeup_yn],
            [giant, closeup_y8],
            H,
            self.cfg,
        )
        self.assertEqual(len(primary), 2)
        self.assertEqual(len(secondary), 0)
        centers = sorted(round(d.cx) for d in primary)
        self.assertEqual(centers, [290, 530])

    def test_plate_geometry_filter(self) -> None:
        W, H = 1920, 1080
        real_plate = an.Detection("plate", 400, 300, 520, 335, 0.65, "lp")
        square_plate = an.Detection("plate", 250, 350, 340, 435, 0.80, "lp")
        vertical_pole = an.Detection("plate", 100, 200, 158, 641, 0.45, "lp")
        huge_billboard = an.Detection("plate", 100, 50, 440, 460, 0.50, "lp")
        giant_crosswalk = an.Detection("plate", 798, 0, 1463, 234, 0.48, "lp")

        primary, _ = an.filter_plates(
            [real_plate, square_plate, vertical_pole, huge_billboard, giant_crosswalk], W, H, self.cfg
        )
        self.assertEqual(len(primary), 2)

    def test_temporal_hysteresis_and_bracket_interpolation(self) -> None:
        # Frame 0 & 1 confirm a plate, frame 2 has a low-score secondary dip, frame 3 drops out,
        # frame 4 confirms again -> frame 2 promoted via hysteresis, frame 3 bridged by interpolation.
        p0 = [an.Detection("plate", 1600, 400, 1800, 455, 0.85, "lp")]
        p1 = [an.Detection("plate", 1640, 410, 1840, 465, 0.88, "lp")]
        p2: list[an.Detection] = []
        s2 = [an.Detection("plate", 1678, 420, 1885, 475, 0.21, "lp")]
        p3: list[an.Detection] = []
        p4 = [an.Detection("plate", 1745, 425, 1915, 480, 0.78, "lp")]

        out = an.reconcile_burst([p0, p1, p2, p3, p4], [[], [], s2, [], []])
        self.assertEqual([len(x) for x in out], [1, 1, 1, 1, 1])
        self.assertIn("hyst", out[2][0].source)
        self.assertEqual(out[3][0].source, "interp")
        self.assertAlmostEqual(out[3][0].cx, 0.5 * (out[2][0].cx + out[4][0].cx), delta=2.0)

    def test_irreversible_blur_and_no_outside_leakage(self) -> None:
        # High-frequency checkerboard inside box and elsewhere; blur must destroy inside, leave outside exact.
        H, W = 540, 960
        yy, xx = np.mgrid[0:H, 0:W]
        img = np.stack([
            (((xx // 4) + (yy // 4)) % 2 * 220 + 20).astype(np.uint8),
            (((xx // 6) + (yy // 3)) % 2 * 200 + 30).astype(np.uint8),
            (((xx // 3) + (yy // 5)) % 2 * 180 + 40).astype(np.uint8),
        ], axis=2)
        det = an.Detection("plate", 300, 200, 450, 250, 0.90, "lp")
        redacted = an.blur_regions(img, [det], self.cfg)

        # High-frequency variance inside the core box collapses dramatically.
        lap_before = cv2.Laplacian(cv2.cvtColor(img[200:250, 300:450], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        lap_after = cv2.Laplacian(cv2.cvtColor(redacted[200:250, 300:450], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        self.assertGreater(lap_before, 1000.0)
        self.assertLess(lap_after, lap_before * 0.02)

        # Pixels outside expanded box are bit-for-bit untouched.
        x1, y1, x2, y2 = an.expand_box(det, W, H, self.cfg)
        mask = np.ones((H, W), dtype=bool)
        mask[y1:y2, x1:x2] = False
        self.assertTrue(np.array_equal(img[mask], redacted[mask]))

    def test_atomic_jpeg_has_no_exif(self) -> None:
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "sample.jpg"
            an.write_jpeg_atomic(dst, img, quality=95)
            self.assertTrue(dst.is_file())
            self.assertFalse(dst.with_suffix(".part").exists())
            raw = dst.read_bytes()
            self.assertNotIn(b"Exif", raw[:256])
            decoded = cv2.imread(str(dst))
            self.assertEqual(decoded.shape, (64, 64, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
