"""Reviewed keyframes and paired spatial transforms for RGB, S and masks."""

import csv
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ("background", "bare", "glossy", "snow", "slush")
IGNORE = 255
SPLITS = ("train", "val", "test")
VARIANTS = {"rgb": None, "rgb_s": "specular", "rgb_s_noalign": "specular_noalign"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class Frame:
    frame_id: str
    video_id: str
    time_of_day: str
    source: str


def index_csv(path: Path, key: str = "frame_id") -> dict:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row[key]
            if not name or name in rows:
                raise ValueError(f"{path}: missing or duplicate {key} {name!r}")
            rows[name] = row
    return rows


def inspect_split(root: Path, split: str) -> tuple[list[Frame], dict]:
    """Check the split lists against the exported labels before opening any image."""
    meta = index_csv(root / "keyframes.csv")
    walks = index_csv(root / "walks.csv", "walk_id")
    sources = index_csv(root / "labels/label_source.csv")
    video_groups = {}
    for r in meta.values():
        group = r["walk_id"]
        if (walks[group]["split"] != r["split"] or r["split"] not in SPLITS
                or video_groups.setdefault(r["video_id"], group) != group):
            raise ValueError(f"Conflicting split or video group for {r['frame_id']}")

    def ids(name):
        path = root / "splits" / f"{name}.txt"
        lines = path.read_text(encoding="utf-8").split()
        if len(set(lines)) != len(lines):
            raise ValueError(f"Duplicate frame in {path}")
        return lines

    selected = ids(f"to_label_{split}")
    allowed = set(ids(split))
    expected = {k for k, r in meta.items() if r["split"] == split and r["to_label"] == "1"}
    if set(selected) != expected or not expected <= allowed:
        raise ValueError(f"{split}: inconsistent to_label list, split or keyframes.csv")
    frames = []
    counts = dict(selected=len(selected), bad=0, draft=0, pending=0)
    for name in selected:
        r = meta[name]
        if (Path(name).name != name or not name.startswith(r["video_id"] + "_")
                or r["status"] != "ok" or r["xsplit_dup"] not in ("", "0")
                or r["time_of_day"] not in ("day", "twilight", "evening")):
            raise ValueError(f"Ineligible keyframe {name}")
        path = root / "labels/json" / split / f"{name}.json"
        label = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        flags = label.get("flags") or {}
        counts["draft"] += int(bool(flags.get("draft")))
        if flags.get("bad"):
            counts["bad"] += 1
            continue
        # A stale CSV row or PNG must never override a draft or an empty JSON.
        source = sources.get(name)
        if flags.get("draft") or not label.get("shapes") or not source:
            counts["pending"] += 1
            continue
        if (source["split"] != split or source["source"] not in ("manual", "prelabel_corrected")
                or int(source["n_shapes"]) != len(label["shapes"])):
            raise ValueError(f"{name}: inconsistent label_source.csv, rerun labels_to_masks.py")
        frames.append(Frame(name, r["video_id"], r["time_of_day"], source["source"]))
    counts.update(ready=len(frames), sources=dict(Counter(f.source for f in frames)),
                  time_of_day=dict(Counter(f.time_of_day for f in frames)),
                  videos=dict(Counter(f.video_id for f in frames)))
    return frames, counts


def read_image(path: Path, mode=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(f"Missing or unreadable image: {path}")
    return image


def to_input(bgr, mask, specular, long_side, crop=0):
    """Augment only training images. Return native-size targets for evaluation."""
    h, w = bgr.shape[:2]
    scale = long_side / max(h, w)
    size = (round(w * scale), round(h * scale))
    rgb = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
    if crop:
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST_EXACT)
        # A small per-channel gain leaves S and the targets untouched.
        rgb = np.clip(rgb * np.random.uniform(0.95, 1.05, 3).astype(np.float32), 0, 1)
    image = (rgb - MEAN) / STD
    if specular is not None:
        if specular.ndim != 2 or specular.dtype != np.uint16 or specular.shape[0] * w != specular.shape[1] * h:
            raise ValueError("S must be a 16-bit grayscale PNG with the image aspect ratio")
        s = cv2.resize(specular.astype(np.float32) / 65535, size, interpolation=cv2.INTER_LINEAR)
        image = np.dstack((image, s))
    if crop:
        h, w = image.shape[:2]
        dh, dw = max(0, crop - h), max(0, crop - w)
        pad = ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2))
        image = np.pad(image, (*pad, (0, 0)))
        mask = np.pad(mask, pad, constant_values=IGNORE)
        y, x = random.randint(0, h + dh - crop), random.randint(0, w + dw - crop)
        flip = -1 if random.random() < 0.5 else 1
        image = image[y:y + crop, x:x + crop][:, ::flip]
        mask = mask[y:y + crop, x:x + crop][:, ::flip]
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
    return tensor, torch.from_numpy(mask.astype(np.int64))


class Sidewalk(Dataset):
    def __init__(self, root: Path, split: str, variant: str, long_side: int, crop: int = 0,
                 *, raw=False, audit=False):
        self.root, self.split, self.variant = root, split, variant
        self.frames_dir = root / ("raw/frames" if raw else "frames")
        self.long_side, self.crop = long_side, crop if split == "train" and not audit else 0
        self.frames, self.stats = inspect_split(root, split)
        if not audit and (not self.frames or self.stats["pending"]):
            raise ValueError(f"{split}: {self.stats}. Review labels and run labels_to_masks.py first.")
        folder = VARIANTS[variant]
        self.s_dir = root / folder if folder else None
        for f in self.frames:
            paths = [self.frames_dir / f"{f.frame_id}.jpg", root / "labels" / f"{f.frame_id}.png"]
            if self.s_dir:
                paths.append(self.s_dir / f"{f.frame_id}_S.png")
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        name = self.frames[i].frame_id
        bgr = read_image(self.frames_dir / f"{name}.jpg", cv2.IMREAD_COLOR)
        mask = read_image(self.root / "labels" / f"{name}.png")
        if (mask.shape != bgr.shape[:2] or mask.dtype != np.uint8
                or np.any((mask >= len(CLASSES)) & (mask != IGNORE)) or np.all(mask == IGNORE)):
            raise ValueError(f"{name}: invalid or entirely ignored mask")
        s = read_image(self.s_dir / f"{name}_S.png") if self.s_dir else None
        return to_input(bgr, mask, s, self.long_side, self.crop)
