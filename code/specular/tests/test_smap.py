"""Synthetic checks of smap.py with a known camera motion and a known highlight.

From code/: python specular/tests/test_smap.py

A flat textured ground is seen from five viewpoints related by known
homographies. A bright spot is added at a position that does not follow the
ground, which is what a mirror reflection does. Exits with an error if a check fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smap  # noqa: E402

W, H = smap.WIDTH, smap.HEIGHT
SPOT = (600, 420)                         # highlight centre in the key frame


def true_homography(j: int) -> np.ndarray:
    """Neighbour j -> key: forward walk (zoom about the horizon), sway and a little roll."""
    zoom, roll = 1 - 0.006 * j, np.deg2rad(0.15 * j)
    c, s = np.cos(roll) * zoom, np.sin(roll) * zoom
    cx, cy = W / 2, H * 0.2
    M = np.array([[c, -s, cx - c * cx + s * cy + 1.3 * j], [s, c, cy - s * cx - c * cy + 0.7 * j], [0, 0, 1.0]])
    M[2, :2] = (1e-6 * j, 4e-6 * j)
    return M / M[2, 2]


def texture(kind: str) -> np.ndarray:
    rng = np.random.default_rng(1)
    if kind == "blank":
        return np.full((H, W), 0.6, np.float32)
    octaves = (2, 6, 20) if kind == "asphalt" else (40, 90)   # "smooth": large blobs and a faint grain, like snow
    out = np.zeros((H, W), np.float32)
    for sigma in octaves:
        noise = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), sigma)
        out += noise / noise.std()
    if kind == "asphalt":
        return np.clip(0.4 + 0.08 * out, 0.02, 0.98)
    grain = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 6)
    return np.clip(0.4 + 0.06 * out + 0.01 * grain / grain.std(), 0.02, 0.98)


def scene(kind: str, spot: bool, gains=(1.0, 1.0, 1.0, 1.0), noise: float = 0.004):
    """Key frame and neighbours; the spot moves by (5, 2) px per frame relative to the ground."""
    rng = np.random.default_rng(2)
    ground = texture(kind)

    def add_spot(L, x, y):
        yy, xx = np.mgrid[0:H, 0:W]
        return L + 0.45 * np.exp(-(((xx - x) / 22.0) ** 2 + ((yy - y) / 40.0) ** 2)).astype(np.float32)

    def finish(L, gain):
        L = np.clip(L * gain + noise * rng.standard_normal(L.shape), 0, 1)
        return np.round(L * 255).astype(np.uint8).astype(np.float32) / 255

    key = finish(add_spot(ground, *SPOT) if spot else ground, 1.0)
    others, truth = [], []
    for j, gain in zip(smap.OFFSETS, gains):
        G = true_homography(j)
        view = cv2.warpPerspective(ground, np.linalg.inv(G), (W, H), borderMode=cv2.BORDER_REFLECT)
        if spot:
            x, y = cv2.perspectiveTransform(np.float32([[SPOT]]), np.linalg.inv(G))[0, 0]
            view = add_spot(view, x + 5 * j, y + 2 * j)
        others.append(finish(view, gain))
        truth.append(G)
    return key, others, truth


def corner_error(est: np.ndarray, true: np.ndarray) -> float:
    grid = np.float32([[[x, y]] for x in (50, W // 2, W - 50) for y in (int(H * 0.45), int(H * 0.7), H - 30)])
    return float(np.abs(cv2.perspectiveTransform(grid, est) - cv2.perspectiveTransform(grid, true)).max())


def regions() -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot((xx - SPOT[0]) / 60.0, (yy - SPOT[1]) / 60.0)
    ground = (yy > H * 0.45) & (yy < H * 0.9) & (xx > 80) & (xx < W - 80)
    return ground & (d < 0.7), ground & (d > 2.5)


failures = 0


def check(name: str, ok: bool, detail: str) -> None:
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")


def main() -> int:
    near, far = regions()

    key, others, truth = scene("asphalt", spot=True, gains=(0.8, 0.9, 1.1, 1.25))
    r = smap.specular_map(key, others)
    errors = [corner_error(a.H, t) if a.H is not None else np.inf for a, t in zip(r.alignments, truth)]
    check("SIFT recovers the ground homography", all(a.method == "sift" for a in r.alignments) and max(errors) < 1.0,
          f"max error {max(errors):.2f} px, inliers {[a.inliers for a in r.alignments]}")
    check("highlight stands out, exposure change of -20..+25 % is cancelled", r.S[near].mean() > 5 * r.S[far].mean(),
          f"S near {r.S[near].mean():.3f}, diffuse {r.S[far].mean():.3f}")

    flat = smap.specular_map(key, others, aligned=False)
    ratio, ratio_flat = (x.S[near].mean() / x.S[far].mean() for x in (r, flat))
    check("H = I is worse than aligned", ratio > 2 * ratio_flat, f"contrast aligned {ratio:.1f}, H = I {ratio_flat:.1f}")

    plain = smap.specular_map(*scene("asphalt", spot=False)[:2])
    check("a purely diffuse ground has a low raw S", plain.p99 < 0.35 * r.p99,
          f"99th percentile of raw S: diffuse {plain.p99:.4f}, with highlight {r.p99:.4f}")

    p = smap.Params(n_features=1, min_inliers=30)     # SIFT cannot work, ECC has to
    key, others, truth = scene("smooth", spot=False, noise=0.002)
    r = smap.specular_map(key, others, p)
    errors = [corner_error(a.H, t) if a.H is not None else np.inf for a, t in zip(r.alignments, truth)]
    check("ECC takes over when SIFT fails", all(a.method == "ecc" for a in r.alignments) and max(errors) < 1.5,
          f"methods {[a.method for a in r.alignments]}, max error {max(errors):.2f} px")

    r = smap.specular_map(*scene("blank", spot=False)[:2])
    check("no texture: flagged, S = 0", not r.ok and not r.S.any(), f"methods {[a.method for a in r.alignments]}")

    key, others, _ = scene("asphalt", spot=False)
    others = [np.roll(o[::-1, ::-1], 137, axis=1) for o in others]       # textured, but another place
    r = smap.specular_map(key, others)
    check("neighbours that show another place are rejected", not r.ok and not r.S.any(),
          f"methods {[a.method for a in r.alignments]}, agreement {[round(a.agreement, 3) for a in r.alignments]}")

    key, others, _ = scene("asphalt", spot=True)
    others[0] = others[1] = np.full_like(key, 0.5)
    r = smap.specular_map(key, others)
    check("two usable neighbours are enough", r.ok and sum(a.H is not None for a in r.alignments) == 2,
          f"methods {[a.method for a in r.alignments]}")
    others[2] = np.full_like(key, 0.5)
    r = smap.specular_map(key, others)
    check("one usable neighbour is not", not r.ok and not r.S.any(), f"methods {[a.method for a in r.alignments]}")

    print("FAILED" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
