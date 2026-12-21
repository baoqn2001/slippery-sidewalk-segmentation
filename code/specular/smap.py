"""Specular reflection map S from a key frame and its neighbours.

Core functions only, no file access, so the same code serves the batch script
(compute_smaps.py), the speed test and inference on a whole video.

For a key frame I_t and neighbours I_{t+j}, j in {-6, -3, +3, +6}:
  1. H_j, the homography of the ground plane, maps neighbour pixels to key-frame
     pixels. SIFT matches inside the lower 60 % of the picture + RANSAC (MAGSAC);
     if that model is weak, ECC competes with it. A model is kept only if points
     tracked by Lucas-Kanade confirm it, otherwise the neighbour is dropped.
  2. The neighbour is warped onto the key frame and its luma is multiplied by
     median(L_t) / median(L_j), both taken over the ground pixels they share.
  3. S = std_j(L_j) / (mean_j(L_j) + alpha * |grad L_t| + eps), then a Gaussian
     blur and a 1st-99th percentile stretch to [0, 1].
A diffuse surface looks the same in every aligned frame, so S is small there. A
mirror-like highlight moves over the surface with the viewpoint, so S is large.

Luma is in [0, 1]. All pixel units refer to the working size WIDTH x HEIGHT.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

OFFSETS = (-6, -3, 3, 6)          # neighbour frames, counted at 30 fps
WIDTH, HEIGHT = 1024, 576         # working and output size = training size (long side 1024)
GROUND_FROM = 0.4                 # the ground is searched in the lower 60 % of the picture


@dataclass(frozen=True)
class Params:
    alpha: float = 2.0            # px; weight of |grad L_t|, fixed on val (tune_alpha.py)
    eps: float = 1.0              # luma, fixed on val; a small value divides the bright highlights away
    sigma: float = 2.0            # px; final Gaussian blur
    min_neighbours: int = 2       # fewer aligned neighbours than this: S = 0, frame flagged
    # alignment
    n_features: int = 4000
    contrast: float = 0.01        # low SIFT contrast threshold: snow and wet asphalt are weakly textured
    ratio: float = 0.75
    ransac_px: float = 2.0
    min_inliers: int = 30
    min_coverage: float = 0.15    # share of the 8 x 4 ground grid cells that contain an inlier
    max_shift: float = 0.35       # of WIDTH; largest believable move of a ground corner in 0.2 s
    agree_px: float = 1.5         # a tracked ground point confirms H if it is left within this distance
    min_agreement: float = 0.15   # lowest share of confirming points; H = I gives 0.00-0.03 on walking video


@dataclass
class Alignment:
    """Result for one neighbour. H maps neighbour pixels to key-frame pixels."""
    method: str = "fail"          # sift | ecc | identity | fail
    H: np.ndarray | None = None
    matches: int = 0
    inliers: int = 0
    coverage: float = 0.0
    ecc: float = float("nan")     # ECC correlation, if ECC was tried
    reason: str = ""              # why the SIFT model is weak
    agreement: float = 0.0        # see agreement()
    residual: float = float("nan")


@dataclass
class Result:
    S: np.ndarray                 # float32 in [0, 1], HEIGHT x WIDTH
    ok: bool
    alignments: list[Alignment] = field(default_factory=list)
    p01: float = 0.0              # raw S = S * (p99 - p01) + p01, up to clipping
    p99: float = 0.0


def luma(bgr: np.ndarray) -> np.ndarray:
    """Luma at the working size, float32 in [0, 1]."""
    if bgr.shape[:2] != (HEIGHT, WIDTH):
        bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def ground_mask() -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    mask[int(HEIGHT * GROUND_FROM):] = 255
    return mask


# ---------------------------------------------------------------- alignment

def to_u8(L: np.ndarray) -> np.ndarray:
    return np.clip(L * 255.0 + 0.5, 0, 255).astype(np.uint8)


def features(L: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray | None]:
    sift = cv2.SIFT_create(p.n_features, contrastThreshold=p.contrast)
    points, desc = sift.detectAndCompute(to_u8(L), ground_mask())
    return np.float32([k.pt for k in points]).reshape(-1, 2), desc


def coverage(points: np.ndarray) -> float:
    """Share of the 8 x 4 ground grid that holds at least one point."""
    top = HEIGHT * GROUND_FROM
    col = np.clip(points[:, 0] / WIDTH * 8, 0, 7).astype(int)
    row = np.clip((points[:, 1] - top) / (HEIGHT - top) * 4, 0, 3).astype(int)
    return len(set(zip(row.tolist(), col.tolist()))) / 32.0


def plausible(H: np.ndarray | None, p: Params) -> bool:
    """Reject folded, mirrored or wildly moving homographies, judged on the ground corners."""
    if H is None or not np.isfinite(H).all():
        return False
    top = HEIGHT * GROUND_FROM
    corners = np.float32([[0, top], [WIDTH, top], [WIDTH, HEIGHT], [0, HEIGHT]])
    w = np.c_[corners, np.ones(4)] @ H[2]
    if (w <= 0.1).any():
        return False
    moved = cv2.perspectiveTransform(corners[None], H)[0]
    if not cv2.isContourConvex(moved) or cv2.contourArea(moved, True) * cv2.contourArea(corners, True) <= 0:
        return False
    return float(np.abs(moved - corners).max()) <= p.max_shift * WIDTH


def align_sift(key: tuple, other: tuple, p: Params) -> Alignment:
    """SIFT + RANSAC model; `reason` is set when the model is missing or weak."""
    out = Alignment()
    (key_pts, key_desc), (pts, desc) = key, other
    if key_desc is None or desc is None or len(key_desc) < 2 or len(desc) < 2:
        out.reason = "no_features"
        return out
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, key_desc, k=2)
    good = [a for a, b in (q for q in pairs if len(q) == 2) if a.distance < p.ratio * b.distance]
    out.matches = len(good)
    if len(good) < 8:
        out.reason = "few_matches"
        return out
    src = pts[[m.queryIdx for m in good]]
    dst = key_pts[[m.trainIdx for m in good]]
    cv2.setRNGSeed(0)
    H, inlier = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, p.ransac_px, maxIters=5000, confidence=0.999)
    if H is None:
        out.reason = "no_model"
        return out
    keep = inlier.reshape(-1) == 1
    out.H, out.inliers, out.coverage = H, int(keep.sum()), coverage(dst[keep]) if keep.any() else 0.0
    if out.inliers < p.min_inliers:
        out.reason = "few_inliers"
    elif out.coverage < p.min_coverage:
        out.reason = "low_coverage"
    elif not plausible(H, p):
        out.reason = "implausible"
    return out


def align_ecc(key: np.ndarray, other: np.ndarray, start: np.ndarray | None, p: Params) -> tuple[np.ndarray | None, float]:
    """Photometric alignment at half size, started from the weak SIFT model and from identity."""
    half = np.diag([0.5, 0.5, 1.0])
    size = (WIDTH // 2, HEIGHT // 2)
    a = cv2.resize(key, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(other, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(ground_mask(), size, interpolation=cv2.INTER_NEAREST)
    stop = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-5)
    best, best_cc = None, -1.0
    for H0 in ([start] if plausible(start, p) else []) + [np.eye(3)]:
        # ECC estimates key -> neighbour, the inverse of H
        warp = np.linalg.inv(half @ H0 @ np.linalg.inv(half))
        warp = (warp / warp[2, 2]).astype(np.float32)
        try:
            # the mask belongs to the neighbour picture; its ground is also the lower 60 %
            cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_HOMOGRAPHY, stop, mask, 5)
        except cv2.error:             # did not converge
            continue
        H = np.linalg.inv(half) @ np.linalg.inv(warp.astype(np.float64)) @ half
        H /= H[2, 2]
        if cc > best_cc and plausible(H, p):
            best, best_cc = H, float(cc)
    return best, best_cc


def agreement(key: np.ndarray, other: np.ndarray, H: np.ndarray, p: Params) -> tuple[float, float]:
    """Share of trackable ground points left within agree_px after warping, and their median offset in px.

    Lucas-Kanade does not use the SIFT matches, so it is an independent check of H.
    The share is a better judge than the median: pedestrians, cars and poles do not
    follow the ground plane and can hold half of the points of a correct alignment.
    Points that Lucas-Kanade gives up on lie on texture-free ground and say nothing
    about H, so they are not counted.
    """
    moved, inside = warp(other, H)
    mask = cv2.erode(np.where(inside, ground_mask(), 0).astype(np.uint8), np.ones((21, 21), np.uint8))
    a, b = to_u8(key), to_u8(moved)
    points = cv2.goodFeaturesToTrack(a, 400, 0.01, 8, mask=mask, blockSize=7)
    if points is None:
        return 0.0, float("nan")
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(21, 21), maxLevel=3)
    good = status.reshape(-1) == 1
    if good.sum() < 15:
        return 0.0, float("nan")
    offset = np.linalg.norm((tracked - points).reshape(-1, 2)[good], axis=1)
    return float((offset < p.agree_px).mean()), float(np.median(offset))


def align(key: np.ndarray, others: list[np.ndarray], p: Params) -> list[Alignment]:
    """One Alignment per neighbour. Every model has to pass agreement(); H is None if none does."""
    key_features = features(key, p)
    out = []
    for other in others:
        a = align_sift(key_features, features(other, p), p)
        H_sift = a.H if plausible(a.H, p) else None
        models = []
        if H_sift is not None:
            models.append(("sift", H_sift, *agreement(key, other, H_sift, p)))
        if a.reason or not models or models[0][2] < p.min_agreement:
            H, a.ecc = align_ecc(key, other, H_sift, p)      # weak or no SIFT model: let ECC compete
            if H is not None:
                models.append(("ecc", H, *agreement(key, other, H, p)))
        a.method, a.H = "fail", None
        if models:
            method, H, a.agreement, a.residual = max(models, key=lambda m: m[2])
            if a.agreement >= p.min_agreement:
                a.method, a.H = method, H
        out.append(a)
    return out


# ---------------------------------------------------------------- map

def warp(L: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Neighbour luma in key-frame coordinates and the pixels it really covers."""
    moved = cv2.warpPerspective(L, H, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpPerspective(np.full((HEIGHT, WIDTH), 255, np.uint8), H, (WIDTH, HEIGHT),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return moved, inside == 255


def compensate(key: np.ndarray, moved: np.ndarray, inside: np.ndarray, ground: np.ndarray) -> np.ndarray:
    shared = inside & ground
    if not shared.any():
        return moved
    return moved * (float(np.median(key[shared])) / max(float(np.median(moved[shared])), 1e-3))


def gradient(L: np.ndarray) -> np.ndarray:
    """|grad L| in luma per pixel, at the scale where small misalignments matter."""
    smooth = cv2.GaussianBlur(L, (0, 0), 1.0)
    return cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125),
                         cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125))


def raw_map(key: np.ndarray, others: list[np.ndarray], Hs: list[np.ndarray], p: Params) -> tuple[np.ndarray, np.ndarray]:
    """S before normalisation, and the pixels seen by at least min_neighbours neighbours."""
    ground = ground_mask() > 0
    count = np.ones_like(key)
    total, square = key.copy(), key * key
    for other, H in zip(others, Hs):
        moved, inside = warp(other, H)
        moved = compensate(key, moved, inside, ground) * inside
        count += inside
        total += moved
        square += moved * moved
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean * mean, 0.0))
    valid = count >= p.min_neighbours + 1
    S = std / (mean + p.alpha * gradient(key) + p.eps)
    S[~valid] = 0.0
    # normalised blur: pixels without a value neither contribute nor darken their surroundings
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), p.sigma)
    S = cv2.GaussianBlur(S, (0, 0), p.sigma) / np.maximum(weight, 1e-3)
    S[~valid] = 0.0
    return S, valid


def normalise(S: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Stretch the 1st-99th percentile of the ground to [0, 1]."""
    area = valid & (ground_mask() > 0)
    if not area.any():
        return np.zeros_like(S), 0.0, 0.0
    low, high = (float(v) for v in np.percentile(S[area], (1, 99)))
    out = np.clip((S - low) / max(high - low, 1e-6), 0.0, 1.0)
    out[~valid] = 0.0
    return out.astype(np.float32), low, high


def specular_map(key: np.ndarray, others: list[np.ndarray], p: Params = Params(),
                 aligned: bool = True, alignments: list[Alignment] | None = None) -> Result:
    """S for luma pictures at the working size (see luma()).

    aligned=False is the ablation with H = I. Pass `alignments` to reuse
    homographies that are already known.
    """
    if not aligned:
        alignments = [Alignment(method="identity", H=np.eye(3)) for _ in others]
    elif alignments is None:
        alignments = align(key, others, p)
    used = [(o, a.H) for o, a in zip(others, alignments) if a.H is not None]
    if len(used) < p.min_neighbours:
        return Result(np.zeros((HEIGHT, WIDTH), np.float32), False, alignments)
    S, valid = raw_map(key, [o for o, _ in used], [H for _, H in used], p)
    S, low, high = normalise(S, valid)
    return Result(S, True, alignments, low, high)
