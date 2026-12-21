"""Blur human faces and vehicle license plates in extracted frames.

From code/, with the misis-cv environment active:
    python data_prep/anonymize.py                  # anonymise all frames in data/raw/frames/
    python data_prep/anonymize.py --dry-run        # detect and print stats without writing images
    python data_prep/anonymize.py --only V02 V08   # process only matching frame prefixes
    python data_prep/anonymize.py --force          # re-process frames already in data/frames/

Reads private frames from data/raw/frames/ and writes anonymised JPEG copies with
identical filenames (and no EXIF metadata) to data/frames/. Summary statistics go to
data/anonymize_report.md; box coordinates and before/after inspection sheets stay
inside data/raw/ because they reference unblurred source images.

Detection pipeline (CPU ONNX Runtime + OpenCV, no external weights in the repo):
  1. Faces: union of OpenCV Zoo YuNet (1280 px wide) and YOLOv8n-face (1280 px wide),
     with a size cap and dual-detector consensus for oversized candidates (> 14 % of
     frame height) to reject snowbank/wheel false positives.
  2. License plates: YOLOv9-s-608 end-to-end plate detector run on the full frame plus
     three overlapping upper-frame tiles (native-resolution coverage of small/distant
     plates), filtered by aspect ratio and maximum size.
  3. 5-frame burst consistency: keyframes and their neighbours (_n-6, _n-3, _n+3, _n+6)
     are grouped so lower-confidence detections near an adjacent confirmed box are
     promoted (hysteresis) and single-frame blur dropouts between two bracketing frames
     are bridged by linear box interpolation.
  4. Irreversible redaction: each padded region is downsampled to a coarse grid,
     upsampled, smoothed with a Gaussian kernel, and blended with full opacity over the
     detected box.

Model weights (~41 MB total) are cached in ~/.cache/misis-cv/anonymize/ and checked
against pinned SHA-256 hashes. Requires opencv-python, numpy, and onnxruntime.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import onnxruntime as ort

MSK = ZoneInfo("Europe/Moscow")
BURST_RE = re.compile(r"^(.+?)(?:_n([+-]\d+))?\.jpg$", re.IGNORECASE)
BOX_COLUMNS = ["filename", "frame_id", "offset", "kind", "source", "score", "x1", "y1", "x2", "y2"]


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str


MODELS: dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        filename="face_detection_yunet_2023mar.onnx",
        url="https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "y8_face": ModelSpec(
        filename="yolov8n-face.onnx",
        url="https://huggingface.co/deepghs/yolo-face/resolve/main/yolov8n-face/model.onnx",
        sha256="fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046",
    ),
    "lp": ModelSpec(
        filename="yolo-v9-s-608-license-plates-end2end.onnx",
        url="https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-s-608-license-plates-end2end.onnx",
        sha256="2b878b38d9aa07b6ddc3ea75c4ffcb39869bc5c218e0a14002f60ab2f7b0be9a",
    ),
}


@dataclass(frozen=True)
class Config:
    face_width: int = 1280
    yunet_conf: float = 0.56
    yunet_low: float = 0.35
    y8_conf: float = 0.40
    y8_low: float = 0.20
    face_max_frac_h: float = 0.30          # reject giant snow/curb hallucinations
    face_consensus_frac_h: float = 0.14    # large face boxes must be confirmed by both face detectors
    face_consensus_min_score: float = 0.50
    face_consensus_iou: float = 0.25
    plate_size: int = 608
    plate_conf: float = 0.25
    plate_low: float = 0.12
    plate_min_aspect: float = 0.65         # reject vertical signs / storefront reflections
    plate_max_frac_w: float = 0.22
    plate_max_frac_h: float = 0.18
    tile_top_frac: float = 0.67            # tiled high-res plate search covers top 2/3 of frame
    face_pad_x: float = 0.25
    face_pad_y: float = 0.25
    plate_pad_x: float = 0.20
    plate_pad_y: float = 0.25
    min_pad_px: int = 6
    jpeg_quality: int = 95


@dataclass(frozen=True)
class Detection:
    kind: str       # "face" or "plate"
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    source: str     # "yunet", "y8", "lp", "hysteresis", "interp", "manual"

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def area(self) -> float:
        return self.w * self.h


# ---------------------------------------------------------------- model cache

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_models(cache_dir: Path, allow_download: bool = True) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, spec in MODELS.items():
        dst = cache_dir / spec.filename
        if dst.is_file():
            got = sha256_file(dst)
            if got != spec.sha256:
                if not allow_download:
                    raise RuntimeError(f"Checksum mismatch for {dst}: got {got}, expected {spec.sha256}")
                dst.unlink()
        if not dst.is_file():
            if not allow_download:
                raise FileNotFoundError(f"Missing cached model {dst} (--no-download is set)")
            print(f"Downloading {spec.filename} -> {dst} ...", flush=True)
            req = urllib.request.Request(spec.url, headers={"User-Agent": "misis-cv-anonymize/1.0"})
            part = dst.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            got = sha256_file(part)
            if got != spec.sha256:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded {spec.filename} failed SHA-256 check ({got} != {spec.sha256})")
            os.replace(part, dst)
        paths[key] = dst
    return paths


# ---------------------------------------------------------------- geometry & filtering

def box_iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    denom = a.area + b.area - inter
    return inter / denom if denom > 0.0 else 0.0


def nms_detections(dets: list[Detection], iou_thr: float) -> list[Detection]:
    if len(dets) <= 1:
        return list(dets)
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        if all(box_iou(cand, prev) < iou_thr for prev in kept):
            kept.append(cand)
    return kept


def filter_faces(
    yunet_raw: list[Detection],
    y8_raw: list[Detection],
    height: int,
    cfg: Config,
) -> tuple[list[Detection], list[Detection]]:
    """Split raw YuNet + YOLOv8 face detections into (primary, secondary) lists."""
    max_dim = cfg.face_max_frac_h * height
    consensus_dim = cfg.face_consensus_frac_h * height

    yn_primary = [d for d in yunet_raw if d.score >= cfg.yunet_conf and max(d.w, d.h) <= max_dim]
    y8_primary = [d for d in y8_raw if d.score >= cfg.y8_conf and max(d.w, d.h) <= max_dim]

    primary_raw: list[Detection] = []
    for det, others in ((d, y8_raw) for d in yn_primary):
        if max(det.w, det.h) > consensus_dim:
            if not any(
                o.score >= cfg.face_consensus_min_score and box_iou(det, o) >= cfg.face_consensus_iou
                for o in others
            ):
                continue
        primary_raw.append(det)
    for det, others in ((d, yunet_raw) for d in y8_primary):
        if max(det.w, det.h) > consensus_dim:
            if not any(
                o.score >= cfg.face_consensus_min_score and box_iou(det, o) >= cfg.face_consensus_iou
                for o in others
            ):
                continue
        primary_raw.append(det)

    primary = nms_detections(primary_raw, iou_thr=0.40)

    sec_raw = [
        d for d in yunet_raw
        if cfg.yunet_low <= d.score < cfg.yunet_conf and max(d.w, d.h) <= consensus_dim
    ] + [
        d for d in y8_raw
        if cfg.y8_low <= d.score < cfg.y8_conf and max(d.w, d.h) <= consensus_dim
    ]
    secondary = [
        d for d in nms_detections(sec_raw, iou_thr=0.40)
        if all(box_iou(d, p) < 0.30 for p in primary)
    ]
    return primary, secondary


def valid_plate_box(det: Detection, width: int, height: int, cfg: Config) -> bool:
    if det.w <= 1.0 or det.h <= 1.0:
        return False
    if det.w / det.h < cfg.plate_min_aspect:
        return False
    if det.w > cfg.plate_max_frac_w * width or det.h > cfg.plate_max_frac_h * height:
        return False
    return True


def filter_plates(
    lp_raw: list[Detection],
    width: int,
    height: int,
    cfg: Config,
) -> tuple[list[Detection], list[Detection]]:
    """Split raw plate detections into (primary, secondary) lists."""
    valid = [d for d in lp_raw if valid_plate_box(d, width, height, cfg)]
    primary = nms_detections([d for d in valid if d.score >= cfg.plate_conf], iou_thr=0.45)
    sec_raw = [d for d in valid if cfg.plate_low <= d.score < cfg.plate_conf]
    secondary = [
        d for d in nms_detections(sec_raw, iou_thr=0.45)
        if all(box_iou(d, p) < 0.30 for p in primary)
    ]
    return primary, secondary


# ---------------------------------------------------------------- 5-frame burst consistency

def parse_burst_key(filename: str) -> tuple[str, int]:
    """Return (keyframe_id, offset) for burst grouping; standalone files get offset 0."""
    match = BURST_RE.match(filename)
    if not match:
        return Path(filename).stem, 0
    return match.group(1), int(match.group(2)) if match.group(2) is not None else 0


def group_bursts(paths: list[Path]) -> list[list[tuple[int, Path]]]:
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for path in paths:
        fid, offset = parse_burst_key(path.name)
        groups[fid].append((offset, path))
    return [sorted(groups[fid], key=lambda item: item[0]) for fid in sorted(groups)]


def _boxes_temporally_compatible(a: Detection, b: Detection, max_shift_floor: float, shift_mult: float) -> bool:
    scale_ref = max(a.w, a.h, b.w, b.h, 1.0)
    dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
    if dist > max(max_shift_floor, shift_mult * scale_ref):
        return False
    area_ratio = max(a.area, 1.0) / max(b.area, 1.0)
    return 0.33 <= area_ratio <= 3.0


def reconcile_burst(
    primary_seq: list[list[Detection]],
    secondary_seq: list[list[Detection]],
) -> list[list[Detection]]:
    """Apply adjacent-frame hysteresis and bracket interpolation over a sorted burst."""
    n = len(primary_seq)
    confirmed = [list(frame_dets) for frame_dets in primary_seq]
    if n <= 1:
        return confirmed

    # 1. Iterative hysteresis: promote secondary candidates near a confirmed neighbour of the same class.
    remaining = [list(frame_dets) for frame_dets in secondary_seq]
    for _ in range(n):
        changed = False
        for i in range(n):
            neighbours: list[Detection] = []
            if i > 0:
                neighbours.extend(confirmed[i - 1])
            if i + 1 < n:
                neighbours.extend(confirmed[i + 1])
            if not neighbours or not remaining[i]:
                continue
            still_left: list[Detection] = []
            for cand in remaining[i]:
                matched = any(
                    nb.kind == cand.kind and _boxes_temporally_compatible(cand, nb, 140.0, 1.8)
                    for nb in neighbours
                )
                if matched:
                    promoted = Detection(
                        cand.kind, cand.x1, cand.y1, cand.x2, cand.y2, cand.score, f"{cand.source}+hyst"
                    )
                    if all(box_iou(promoted, cur) < 0.35 for cur in confirmed[i] if cur.kind == promoted.kind):
                        confirmed[i].append(promoted)
                        changed = True
                else:
                    still_left.append(cand)
            remaining[i] = still_left
        if not changed:
            break

    # 2. Bracket interpolation: bridge a single-frame dropout when both adjacent frames confirm the box.
    for i in range(1, n - 1):
        prev_dets = confirmed[i - 1]
        next_dets = confirmed[i + 1]
        for a in prev_dets:
            best_b: Detection | None = None
            best_dist = float("inf")
            for b in next_dets:
                if b.kind != a.kind:
                    continue
                if not _boxes_temporally_compatible(a, b, 220.0, 2.5):
                    continue
                dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
                if dist < best_dist:
                    best_dist = dist
                    best_b = b
            if best_b is None:
                continue
            mx1 = 0.5 * (a.x1 + best_b.x1)
            my1 = 0.5 * (a.y1 + best_b.y1)
            mx2 = 0.5 * (a.x2 + best_b.x2)
            my2 = 0.5 * (a.y2 + best_b.y2)
            mw, mh = mx2 - mx1, my2 - my1
            # Slightly expand interpolated box to cover small non-linear hand shake.
            interp = Detection(
                a.kind,
                mx1 - 0.15 * mw,
                my1 - 0.15 * mh,
                mx2 + 0.15 * mw,
                my2 + 0.15 * mh,
                min(a.score, best_b.score),
                "interp",
            )
            already = any(
                cur.kind == interp.kind and (
                    box_iou(cur, interp) >= 0.15
                    or math.hypot(cur.cx - interp.cx, cur.cy - interp.cy) <= max(60.0, 0.8 * max(mw, mh))
                )
                for cur in confirmed[i]
            )
            if not already:
                confirmed[i].append(interp)

    return confirmed


# ---------------------------------------------------------------- ONNX detectors

def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    h, w = image.shape[:2]
    ratio = min(size / w, size / h)
    nw, nh = int(round(w * ratio)), int(round(h * ratio))
    dw, dh = (size - nw) // 2, (size - nh) // 2
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[dh:dh + nh, dw:dw + nw] = resized
    return canvas, ratio, dw, dh


def compute_plate_tiles(width: int, height: int, cfg: Config) -> list[tuple[int, int, int, int]]:
    """Return full-frame + overlapping upper tiles (x0, y0, x1, y1) for small-plate recall."""
    tiles = [(0, 0, width, height)]
    top_h = min(height, max(cfg.plate_size, int(round(height * cfg.tile_top_frac))))
    if width <= cfg.plate_size:
        return tiles
    tile_w = min(width, top_h)
    n_tiles = max(2, math.ceil((width - tile_w * 0.2) / (tile_w * 0.8)))
    if n_tiles == 1:
        xs = [0]
    else:
        step = (width - tile_w) / (n_tiles - 1)
        xs = [int(round(i * step)) for i in range(n_tiles)]
    for ox in xs:
        tiles.append((ox, 0, min(width, ox + tile_w), top_h))
    return tiles


class DetectorBundle:
    """Thread-local YuNet + YOLOv8n-face + YOLOv9-s-608 license plate sessions."""

    def __init__(self, model_paths: dict[str, Path], cfg: Config):
        self.cfg = cfg
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.yunet = cv2.FaceDetectorYN.create(
            str(model_paths["yunet"]), "", (cfg.face_width, 720), cfg.yunet_low, 0.3, 5000
        )
        self.y8 = ort.InferenceSession(str(model_paths["y8_face"]), opts, providers=["CPUExecutionProvider"])
        self.y8_in = self.y8.get_inputs()[0].name
        self.lp = ort.InferenceSession(str(model_paths["lp"]), opts, providers=["CPUExecutionProvider"])
        self.lp_in = self.lp.get_inputs()[0].name

    def detect_frame(self, image: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """Return (primary_detections, secondary_detections) across faces and plates."""
        H, W = image.shape[:2]
        cfg = self.cfg

        # 1. YuNet face detector
        yn_raw: list[Detection] = []
        scale = min(1.0, cfg.face_width / W)
        nw, nh = max(32, int(round(W * scale))), max(32, int(round(H * scale)))
        small = image if scale >= 0.999 else cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        self.yunet.setInputSize((nw, nh))
        self.yunet.setScoreThreshold(cfg.yunet_low)
        _, raw = self.yunet.detect(small)
        if raw is not None:
            sx, sy = W / nw, H / nh
            for row in raw:
                x, y, bw, bh, score = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[14])
                yn_raw.append(Detection("face", x * sx, y * sy, (x + bw) * sx, (y + bh) * sy, score, "yunet"))

        # 2. YOLOv8n-face detector (dynamic stride-32 input)
        y8_raw: list[Detection] = []
        nw2 = max(64, int(round(min(W, cfg.face_width) / 32) * 32))
        nh2 = max(64, int(round(H * (nw2 / W) / 32) * 32))
        sx2, sy2 = W / nw2, H / nh2
        resized = cv2.resize(image, (nw2, nh2), interpolation=cv2.INTER_LINEAR)
        inp_y8 = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
        pred = self.y8.run(None, {self.y8_in: inp_y8})[0][0]  # (5, N)
        keep = pred[4] >= cfg.y8_low
        if keep.any():
            sub = pred[:, keep]
            cx, cy, bw, bh, sc = sub[0], sub[1], sub[2], sub[3], sub[4]
            x1, y1 = (cx - 0.5 * bw) * sx2, (cy - 0.5 * bh) * sy2
            x2, y2 = (cx + 0.5 * bw) * sx2, (cy + 0.5 * bh) * sy2
            cands = [
                Detection("face", float(a), float(b), float(c), float(d), float(s), "y8")
                for a, b, c, d, s in zip(x1, y1, x2, y2, sc)
            ]
            y8_raw = nms_detections(cands, iou_thr=0.45)

        # 3. YOLOv9-s-608 end-to-end license plate detector (full + upper tiles)
        lp_raw: list[Detection] = []
        for tx0, ty0, tx1, ty1 in compute_plate_tiles(W, H, cfg):
            crop = image[ty0:ty1, tx0:tx1]
            canvas, ratio, dw, dh = letterbox(crop, cfg.plate_size)
            inp_lp = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
            out = self.lp.run(None, {self.lp_in: inp_lp})[0]
            for row in out:
                score = float(row[6])
                if score < cfg.plate_low:
                    continue
                x1 = (float(row[1]) - dw) / ratio + tx0
                y1 = (float(row[2]) - dh) / ratio + ty0
                x2 = (float(row[3]) - dw) / ratio + tx0
                y2 = (float(row[4]) - dh) / ratio + ty0
                lp_raw.append(Detection("plate", x1, y1, x2, y2, score, "lp"))

        faces_p, faces_s = filter_faces(yn_raw, y8_raw, H, cfg)
        plates_p, plates_s = filter_plates(lp_raw, W, H, cfg)
        return faces_p + plates_p, faces_s + plates_s


# ---------------------------------------------------------------- irreversible blurring

def expand_box(det: Detection, width: int, height: int, cfg: Config) -> tuple[int, int, int, int]:
    px_frac = cfg.face_pad_x if det.kind == "face" else cfg.plate_pad_x
    py_frac = cfg.face_pad_y if det.kind == "face" else cfg.plate_pad_y
    pad_x = max(cfg.min_pad_px, int(round(det.w * px_frac)))
    pad_y = max(cfg.min_pad_px, int(round(det.h * py_frac)))
    x1 = max(0, int(math.floor(det.x1)) - pad_x)
    y1 = max(0, int(math.floor(det.y1)) - pad_y)
    x2 = min(width, int(math.ceil(det.x2)) + pad_x)
    y2 = min(height, int(math.ceil(det.y2)) + pad_y)
    return x1, y1, x2, y2


def blur_regions(image: np.ndarray, detections: list[Detection], cfg: Config) -> np.ndarray:
    """Return a copy of image with every detected face/plate irreversibly blurred."""
    out = image.copy()
    H, W = out.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = expand_box(det, W, H, cfg)
        rw, rh = x2 - x1, y2 - y1
        if rw <= 1 or rh <= 1:
            continue
        roi = out[y1:y2, x1:x2]

        # Step 1: coarse downsample -> upsample destroys character/identity information irreversibly.
        if det.kind == "face":
            gw = max(2, min(6, rw // 6))
            gh = max(2, min(6, rh // 6))
        else:
            gw = max(2, min(6, rw // 8))
            gh = max(2, min(3, rh // 6))
        tiny = cv2.resize(roi, (gw, gh), interpolation=cv2.INTER_AREA)
        blurred = cv2.resize(tiny, (rw, rh), interpolation=cv2.INTER_LINEAR)

        # Step 2: Gaussian smoothing removes blocky pixel-grid edges.
        k = max(15, min(51, (min(rw, rh) // 2) | 1))
        blurred = cv2.GaussianBlur(blurred, (k, k), 0)

        # Step 3: build mask with opacity = 1.0 over the entire detected box, soft feather in padding.
        mask = np.zeros((rh, rw), dtype=np.float32)
        cx1 = max(0, int(math.floor(det.x1)) - x1)
        cy1 = max(0, int(math.floor(det.y1)) - y1)
        cx2 = min(rw, int(math.ceil(det.x2)) - x1)
        cy2 = min(rh, int(math.ceil(det.y2)) - y1)
        if det.kind == "face":
            cv2.ellipse(mask, (rw // 2, rh // 2), (max(1, rw // 2 - 2), max(1, rh // 2 - 2)), 0, 0, 360, 1.0, -1)
            mask[cy1:cy2, cx1:cx2] = 1.0
        else:
            mx1 = max(0, cx1 - max(1, (cx1) // 2))
            my1 = max(0, cy1 - max(1, (cy1) // 2))
            mx2 = min(rw, cx2 + max(1, (rw - cx2) // 2))
            my2 = min(rh, cy2 + max(1, (rh - cy2) // 2))
            mask[my1:my2, mx1:mx2] = 1.0
        fk = max(3, min(15, (min(rw, rh) // 6) | 1))
        mask = cv2.GaussianBlur(mask, (fk, fk), 0)
        mask[cy1:cy2, cx1:cx2] = 1.0  # guarantee zero bleed-through on the core box

        alpha = mask[:, :, None]
        blended = blurred.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        out[y1:y2, x1:x2] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return out


def write_jpeg_atomic(path: Path, image: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"Failed to encode JPEG: {path}")
    part = path.with_suffix(".part")
    part.write_bytes(buf.tobytes())
    os.replace(part, path)


# ---------------------------------------------------------------- overrides

def load_overrides(path: Path | None) -> tuple[dict[str, list[Detection]], dict[str, list[tuple[float, float, float, float]]]]:
    """Optional JSON: {"add": {filename: [{kind, x1, y1, x2, y2}]}, "exclude": {filename: [[x1,y1,x2,y2]]}}."""
    if path is None or not path.is_file():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    adds: dict[str, list[Detection]] = {}
    for fname, items in (data.get("add") or {}).items():
        adds[fname] = [
            Detection(str(it["kind"]), float(it["x1"]), float(it["y1"]), float(it["x2"]), float(it["y2"]), 1.0, "manual")
            for it in items
        ]
    excludes: dict[str, list[tuple[float, float, float, float]]] = {}
    for fname, items in (data.get("exclude") or {}).items():
        excludes[fname] = [tuple(float(v) for v in box) for box in items]
    return adds, excludes


# ---------------------------------------------------------------- preview & report

def caption_bar(tile: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(tile, (0, 0), (min(tile.shape[1], 14 + 10 * len(text)), 28), (0, 0, 0), -1)
    cv2.putText(tile, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def make_preview_sheets(
    input_dir: Path,
    output_dir: Path,
    boxes_by_file: dict[str, list[Detection]],
    preview_dir: Path,
    max_rows: int = 8,
) -> list[Path]:
    """Generate private before/after comparison sheets (full frames + zoomed crops)."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    # Pick only keyframes (offset == 0), spread across different videos first.
    keyframes = [fn for fn in sorted(boxes_by_file) if parse_burst_key(fn)[1] == 0]

    for kind, out_name in (("face", "faces_before_after.jpg"), ("plate", "plates_before_after.jpg")):
        cands = []
        for fn in keyframes:
            ks = [d for d in boxes_by_file[fn] if d.kind == kind]
            if ks:
                biggest = max(ks, key=lambda d: d.area)
                cands.append((fn, ks, biggest))
        if not cands:
            continue
        # Pick up to one highest-area example per video first, then fill by area.
        by_vid: dict[str, tuple[str, list[Detection], Detection]] = {}
        for item in cands:
            vid = item[0].split("_")[0]
            if vid not in by_vid or item[2].area > by_vid[vid][2].area:
                by_vid[vid] = item
        chosen = sorted(by_vid.values(), key=lambda it: -it[2].area)[:max_rows]
        chosen_names = {it[0] for it in chosen}
        if len(chosen) < max_rows:
            rest = sorted((it for it in cands if it[0] not in chosen_names), key=lambda it: -it[2].area)
            chosen.extend(rest[: max_rows - len(chosen)])
        chosen.sort(key=lambda it: it[0])

        rows = []
        for fn, dets, biggest in chosen:
            before = cv2.imread(str(input_dir / fn))
            after = cv2.imread(str(output_dir / fn))
            if before is None or after is None:
                continue
            H, W = before.shape[:2]
            # Full-frame panels (540x304) + zoomed before/after crop panels (304x304)
            b_small = caption_bar(cv2.resize(before, (540, 304), interpolation=cv2.INTER_AREA), f"{fn[:-4]} BEFORE")
            a_small = caption_bar(
                cv2.resize(after, (540, 304), interpolation=cv2.INTER_AREA),
                f"AFTER ({len(dets)} {kind}{'s' if len(dets) != 1 else ''})",
            )
            pad = max(biggest.w, biggest.h) * 1.1 + 24
            cx1, cy1 = max(0, int(biggest.x1 - pad)), max(0, int(biggest.y1 - pad))
            cx2, cy2 = min(W, int(biggest.x2 + pad)), min(H, int(biggest.y2 + pad))
            zb = caption_bar(cv2.resize(before[cy1:cy2, cx1:cx2], (304, 304), interpolation=cv2.INTER_CUBIC), "ZOOM BEFORE")
            za = caption_bar(cv2.resize(after[cy1:cy2, cx1:cx2], (304, 304), interpolation=cv2.INTER_CUBIC), "ZOOM AFTER")
            rows.append(np.hstack([b_small, a_small, zb, za]))

        if rows:
            dst = preview_dir / out_name
            write_jpeg_atomic(dst, np.vstack(rows), quality=92)
            written.append(dst)
    return written


def write_report(
    report_path: Path,
    boxes_by_file: dict[str, list[Detection]],
    elapsed_s: float,
    cfg: Config,
) -> None:
    by_vid: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    for fn, dets in sorted(boxes_by_file.items()):
        vid = fn.split("_")[0]
        is_key = parse_burst_key(fn)[1] == 0
        by_vid[vid]["frames"] += 1
        totals["frames"] += 1
        if is_key:
            by_vid[vid]["keys"] += 1
            totals["keys"] += 1
        n_f = sum(d.kind == "face" for d in dets)
        n_p = sum(d.kind == "plate" for d in dets)
        n_h = sum("+hyst" in d.source for d in dets)
        n_i = sum(d.source == "interp" for d in dets)
        by_vid[vid]["faces"] += n_f
        by_vid[vid]["plates"] += n_p
        by_vid[vid]["frames_blurred"] += int(bool(dets))
        totals["faces"] += n_f
        totals["plates"] += n_p
        totals["frames_blurred"] += int(bool(dets))
        totals["hyst"] += n_h
        totals["interp"] += n_i
        if is_key:
            totals["key_faces"] += n_f
            totals["key_plates"] += n_p
            totals["keys_blurred"] += int(bool(dets))

    lines = [
        f"# Anonymisation report of anonymize.py ({datetime.now(MSK):%Y-%m-%d %H:%M})",
        "",
        f"- Frames processed: **{totals['frames']}** ({totals['keys']} keyframes + {totals['frames'] - totals['keys']} neighbours)",
        f"- Frames with blurred regions: **{totals['frames_blurred']}** ({totals['keys_blurred']} keyframes)",
        f"- Blurred regions: **{totals['faces']}** faces ({totals['key_faces']} in keyframes), "
        f"**{totals['plates']}** license plates ({totals['key_plates']} in keyframes)",
        f"- Added by 5-frame burst consistency: {totals['hyst']} regions above the lower threshold (hysteresis), "
        f"{totals['interp']} regions interpolated between two adjacent frames",
        f"- Run time: {elapsed_s:.1f} s ({elapsed_s / max(1, totals['frames']) * 1000:.1f} ms per frame)",
        f"- Parameters: YuNet ≥ {cfg.yunet_conf} (hyst {cfg.yunet_low}), YOLOv8n-face ≥ {cfg.y8_conf} (hyst {cfg.y8_low}), "
        f"YOLOv9-s-608 LP ≥ {cfg.plate_conf} (hyst {cfg.plate_low}, full + top tiles), JPEG q{cfg.jpeg_quality}",
        "",
        "## By video",
        "",
        "| Video | Frames | Keyframes | Blurred frames | Faces | License plates |",
        "|---|---|---|---|---|---|",
    ]
    for vid in sorted(by_vid):
        s = by_vid[vid]
        lines.append(
            f"| {vid} | {s['frames']} | {s['keys']} | {s['frames_blurred']} | {s['faces']} | {s['plates']} |"
        )
    lines.append(
        f"| **Total** | **{totals['frames']}** | **{totals['keys']}** | **{totals['frames_blurred']}** | "
        f"**{totals['faces']}** | **{totals['plates']}** |"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    part = report_path.with_suffix(".part")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(part, report_path)


def write_boxes_csv(csv_path: Path, boxes_by_file: dict[str, list[Detection]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    part = csv_path.with_suffix(".part")
    with part.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=BOX_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for fn in sorted(boxes_by_file):
            fid, offset = parse_burst_key(fn)
            for d in boxes_by_file[fn]:
                writer.writerow({
                    "filename": fn,
                    "frame_id": fid,
                    "offset": offset,
                    "kind": d.kind,
                    "source": d.source,
                    "score": f"{d.score:.4f}",
                    "x1": f"{d.x1:.1f}",
                    "y1": f"{d.y1:.1f}",
                    "x2": f"{d.x2:.1f}",
                    "y2": f"{d.y2:.1f}",
                })
    os.replace(part, csv_path)


# ---------------------------------------------------------------- CLI entry point

def main() -> int:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=root / "data")
    parser.add_argument("--input", type=Path, default=None, help="Input directory (default: <data-root>/raw/frames)")
    parser.add_argument("--output", type=Path, default=None, help="Output directory (default: <data-root>/frames)")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/misis-cv/anonymize")
    parser.add_argument("--report", type=Path, default=None, help="Report path (default: <data-root>/anonymize_report.md)")
    parser.add_argument("--boxes-csv", type=Path, default=None, help="Boxes CSV path (default: <data-root>/raw/anonymize_boxes.csv)")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Before/after preview directory (default: <data-root>/raw/anonymize_check)")
    parser.add_argument("--preview", type=int, default=8, help="Max rows per before/after inspection sheet (0 to skip)")
    parser.add_argument("--overrides", type=Path, default=None, help="Optional JSON with manual add/exclude boxes")
    parser.add_argument("--only", nargs="+", default=None, help="Only process files starting with these prefixes (e.g. V02 V08_S000_K21)")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--dry-run", action="store_true", help="Run detection and print summary without writing frames")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files in output directory")
    parser.add_argument("--no-download", action="store_true", help="Fail instead of downloading missing ONNX models")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    input_dir = (args.input or data_root / "raw" / "frames").resolve()
    output_dir = (args.output or data_root / "frames").resolve()
    report_path = (args.report or data_root / "anonymize_report.md").resolve()
    boxes_csv = (args.boxes_csv or data_root / "raw" / "anonymize_boxes.csv").resolve()
    preview_dir = (args.preview_dir or data_root / "raw" / "anonymize_check").resolve()

    if not input_dir.is_dir():
        parser.error(f"Input directory not found: {input_dir}")

    all_paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
    if args.only:
        prefixes = tuple(args.only)
        all_paths = [p for p in all_paths if p.name.startswith(prefixes)]
    if not all_paths:
        print(f"No JPEG files matched in {input_dir}")
        return 0

    bursts = group_bursts(all_paths)
    if not args.force and not args.dry_run:
        pending_bursts = [b for b in bursts if any(not (output_dir / p.name).is_file() for _, p in b)]
    else:
        pending_bursts = bursts

    if not pending_bursts:
        print(f"All {len(all_paths)} frames already exist in {output_dir} (use --force to rewrite).")
        return 0

    cfg = Config(jpeg_quality=args.jpeg_quality)
    model_paths = ensure_models(args.cache, allow_download=not args.no_download)
    adds, excludes = load_overrides(args.overrides)

    cv2.setNumThreads(1)
    tls = threading.local()

    def get_bundle() -> DetectorBundle:
        if not hasattr(tls, "bundle"):
            tls.bundle = DetectorBundle(model_paths, cfg)
        return tls.bundle

    def process_burst(burst: list[tuple[int, Path]]) -> dict[str, list[Detection]]:
        bundle = get_bundle()
        images: list[np.ndarray] = []
        primaries: list[list[Detection]] = []
        secondaries: list[list[Detection]] = []
        for _, path in burst:
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(f"Unreadable image: {path}")
            images.append(img)
            p_dets, s_dets = bundle.detect_frame(img)
            primaries.append(p_dets)
            secondaries.append(s_dets)

        final_seq = reconcile_burst(primaries, secondaries)
        out_boxes: dict[str, list[Detection]] = {}
        for (_, path), img, dets in zip(burst, images, final_seq):
            # Apply optional manual overrides
            excl = excludes.get(path.name, [])
            if excl:
                dets = [
                    d for d in dets
                    if all(box_iou(d, Detection(d.kind, *ex, 1.0, "excl")) < 0.30 for ex in excl)
                ]
            if path.name in adds:
                dets = dets + adds[path.name]
            out_boxes[path.name] = dets
            if not args.dry_run:
                dst = output_dir / path.name
                if args.force or not dst.is_file():
                    redacted = blur_regions(img, dets, cfg) if dets else img
                    write_jpeg_atomic(dst, redacted, quality=cfg.jpeg_quality)
        return out_boxes

    total_frames = sum(len(b) for b in pending_bursts)
    print(
        f"Processing {len(pending_bursts)} bursts ({total_frames} frames) "
        f"with {max(1, args.workers)} worker(s)...",
        flush=True,
    )
    t0 = time.perf_counter()
    boxes_by_file: dict[str, list[Detection]] = {}
    done_bursts = 0
    done_frames = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for res in pool.map(process_burst, pending_bursts):
            boxes_by_file.update(res)
            done_bursts += 1
            done_frames += len(res)
            if done_bursts % 25 == 0 or done_bursts == len(pending_bursts):
                elapsed = time.perf_counter() - t0
                rate = done_frames / max(elapsed, 1e-6)
                eta = (total_frames - done_frames) / max(rate, 1e-6)
                print(
                    f"  {done_bursts}/{len(pending_bursts)} bursts "
                    f"({done_frames}/{total_frames} frames, {elapsed:.1f}s elapsed, ETA {eta:.0f}s)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    n_faces = sum(sum(d.kind == "face" for d in ds) for ds in boxes_by_file.values())
    n_plates = sum(sum(d.kind == "plate" for d in ds) for ds in boxes_by_file.values())
    n_blurred = sum(bool(ds) for ds in boxes_by_file.values())
    print(
        f"Done in {elapsed:.1f}s: {len(boxes_by_file)} frames processed, "
        f"{n_blurred} with redactions ({n_faces} faces, {n_plates} plates)."
    )

    if not args.dry_run and not args.only:
        write_boxes_csv(boxes_csv, boxes_by_file)
        write_report(report_path, boxes_by_file, elapsed, cfg)
        print(f"Report: {report_path}")
        print(f"Boxes : {boxes_csv}")
        if args.preview > 0:
            sheets = make_preview_sheets(input_dir, output_dir, boxes_by_file, preview_dir, max_rows=args.preview)
            for s in sheets:
                print(f"Preview (PRIVATE): {s}")
    elif not args.dry_run and args.preview > 0:
        sheets = make_preview_sheets(input_dir, output_dir, boxes_by_file, preview_dir, max_rows=args.preview)
        for s in sheets:
            print(f"Preview (PRIVATE): {s}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
