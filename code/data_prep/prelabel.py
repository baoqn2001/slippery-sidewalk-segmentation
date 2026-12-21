"""Draft labelme annotations for the frames to label.

From code/, with the misis-cv environment active:
    python data_prep/prelabel.py                 # write missing drafts
    python data_prep/prelabel.py --preview DIR   # overlays only, no JSON

A prompt file (data/labels/prelabel_prompts.txt) lists, per frame, the points,
boxes or polygons and the class of every region. SAM 2.1 (the copy labelme
already uses, run locally) turns them into outlines. The result is a draft: the
JSON carries the image flag `draft`, and labels_to_masks.py ignores the frame
until a person has checked it in labelme and cleared that flag.

The split of every frame comes from data/keyframes.csv. An annotation that a
person has made or touched is never overwritten.

Prompt line:  FRAME_ID | op | op ...      coordinates on a 640x360 grid
  walk ARGS         walkable surface; every later region is clipped to it
  cut ARGS          remove from the surface (people, poles, cars)
  base LABEL        class of the surface where nothing else is drawn
  split DARK BRIGHT [t=N] [s=N] [m=1]   two classes by smoothed brightness (Otsu or threshold t)
                  m=1 smooths inside the walk area only, so dark cars, people and kerbs
                  next to the path do not leave a false dark rim along its edge
  far Y             surface above line Y becomes ignore
  LABEL ARGS        region of that class (bare, glossy, snow, slush, ignore)
  bad               unusable picture
ARGS: +x,y / -x,y SAM points, [x,y,x,y] SAM box, or P x,y x,y x,y ... polygon
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from labels_to_masks import LABELS, PRIORITY, SIZE, convert

H, W = SIZE
SPLITS = ("test", "val", "train")
GRID = 3                       # prompt grid 640x360 -> 1920x1080
MIN_AREA = 1600                # 40x40 px; smaller patches join the class around them
BLOBS = Path.home() / ".cache/osam/models/blobs"
ENCODER = BLOBS / "sha256-ce95c44082b4532c25ae01e11da3c9337dab7b04341455c09ae599dc9ae5c438"
DECODER = BLOBS / "sha256-2ad091af889b20ad2035503b4355cd8924fcf0e29fa6536924c48dc220ecdc56"
COLOURS = {"bare": (0, 150, 255), "glossy": (255, 170, 0), "snow": (60, 220, 60),
           "slush": (255, 90, 170), "ignore": (0, 0, 255)}       # BGR, as in labelme


class Sam:
    def __init__(self, cache: Path, threads: int):
        self.cache, self.threads, self.encoder = cache, threads, None
        cache.mkdir(parents=True, exist_ok=True)
        self.decoder = self._session(DECODER)

    def _session(self, path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def features(self, frame_id: str, image: np.ndarray) -> dict[str, np.ndarray]:
        path = self.cache / f"{frame_id}.npz"
        if not path.is_file():
            self.encoder = self.encoder or self._session(ENCODER)
            side = self.encoder.get_inputs()[0].shape[2]
            x = cv2.resize(image[..., ::-1], (side, side)).astype(np.float32) / 255
            x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
            a, b, c = self.encoder.run(None, {"input": x.transpose(2, 0, 1)[None]})[:3]
            temporary = path.with_name(f".{frame_id}.tmp.npz")
            np.savez(temporary, a=a[0].astype(np.float16), b=b[0].astype(np.float16), c=c[0].astype(np.float16))
            os.replace(temporary, path)
        with np.load(path) as z:
            return {k: z[k].astype(np.float32)[None] for k in "abc"}

    def mask(self, feats: dict, points: list, labels: list) -> np.ndarray:
        xy = (np.float32(points) + 0.5) * np.float32([1024 / W, 1024 / H]) - 0.5
        masks, scores, _ = self.decoder.run(None, {
            "image_embeddings": feats["a"], "high_res_features1": feats["b"], "high_res_features2": feats["c"],
            "point_coords": xy[None], "point_labels": np.float32(labels)[None],
            "mask_input": np.zeros((1, 1, 256, 256), np.float32), "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.int64([H, W])})
        return masks[0, int(np.argmax(scores))] > 0


def region(args: list[str], sam: Sam, feats: dict) -> np.ndarray:
    if args[0] == "P":
        points = np.int32([[round(float(v) * GRID) for v in a.split(",")] for a in args[1:]])
        canvas = np.zeros(SIZE, np.uint8)
        cv2.fillPoly(canvas, [points], 1)
        return canvas.astype(bool)
    points, labels = [], []
    for a in args:
        if a[0] == "[":
            x0, y0, x1, y1 = (float(v) * GRID for v in a.strip("[]").split(","))
            points += [(x0, y0), (x1, y1)]
            labels += [2, 3]
        elif a[0] in "+-":
            points.append(tuple(float(v) * GRID for v in a[1:].split(",")))
            labels.append(int(a[0] == "+"))
        else:
            raise ValueError(f"cannot parse {a!r}")
    return sam.mask(feats, points, labels)


def drop_small(mask: np.ndarray, area: int) -> np.ndarray:
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= area
    keep[0] = False
    return keep[ids]


def smooth(mask: np.ndarray, area: int = MIN_AREA) -> np.ndarray:
    mask = cv2.medianBlur(mask.astype(np.uint8) * 255, 9) > 127
    return ~drop_small(~drop_small(mask, area), area)


def draw(ops: list[list[str]], image: np.ndarray, sam: Sam, feats: dict) -> tuple[np.ndarray, bool]:
    """Class mask (values of LABELS, 0 = not walkable) and the `bad` flag."""
    walk, layers, base, split, far, bad = np.zeros(SIZE, bool), [], None, None, None, False
    for op, *args in ops:
        if op == "walk":
            walk |= region(args, sam, feats)
        elif op == "cut":
            walk &= ~region(args, sam, feats)
        elif op == "base":
            base = args[0]
        elif op == "split":
            split = args
        elif op == "far":
            far = round(float(args[0]) * GRID)
        elif op == "bad":
            bad = True
        elif op in LABELS:
            layers.append((op, region(args, sam, feats)))
        else:
            raise ValueError(f"unknown operation {op!r}")
    walk = drop_small(smooth(walk), 4 * MIN_AREA)      # SAM crumbs away from the path
    result = np.zeros(SIZE, np.uint8)
    if split:
        dark, bright = split[:2]
        option = dict(a.split("=") for a in split[2:])
        grey, sigma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), float(option.get("s", 9))
        if option.get("m"):
            inside = walk.astype(np.float32)
            weight = cv2.GaussianBlur(inside, (0, 0), sigma)
            grey = cv2.GaussianBlur(grey * inside, (0, 0), sigma) / np.maximum(weight, 1e-3)
            grey = np.clip(grey, 0, 255).astype(np.uint8)
        else:
            grey = cv2.GaussianBlur(grey, (0, 0), sigma)
        level = option.get("t") or (cv2.threshold(grey[walk], 0, 255, cv2.THRESH_OTSU)[0] if walk.any() else 0)
        light = smooth(walk & (grey > float(level)), 3 * MIN_AREA)
        result[walk] = LABELS[dark]
        result[walk & light] = LABELS[bright]
    elif base:
        result[walk] = LABELS[base]
    for label, mask in layers:                     # drawn in the order written
        result[smooth(mask & walk, MIN_AREA // 2)] = LABELS[label]
    if far is not None:
        result[:far][walk[:far]] = LABELS["ignore"]
    return result, bad


def polygons(mask: np.ndarray) -> list[list[list[float]]]:
    """Outlines of a mask. A hole is joined to its outline by a zero-width cut."""
    contours, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    result = []
    for i, outer in enumerate(contours):
        if tree[0][i][3] != -1 or cv2.contourArea(outer) < MIN_AREA / 4:
            continue
        ring = cv2.approxPolyDP(outer, 2.0, True)[:, 0]
        child = tree[0][i][2]
        while child != -1:
            if cv2.contourArea(contours[child]) >= MIN_AREA / 4:
                hole = cv2.approxPolyDP(contours[child], 2.0, True)[:, 0]
                if len(hole) >= 3:
                    d = ((ring[:, None].astype(np.int64) - hole[None]) ** 2).sum(-1)
                    a, b = np.unravel_index(int(d.argmin()), d.shape)
                    ring = np.concatenate([ring[:a + 1], np.roll(hole, -b, axis=0), hole[b:b + 1], ring[a:]])
            child = tree[0][child][0]
        if len(ring) >= 3:
            result.append([[float(x), float(y)] for x, y in ring])
    return result


def to_json(frame_id: str, split: str, result: np.ndarray, bad: bool) -> dict:
    """Lower classes also cover enclosed patches of higher ones: simpler outlines, same mask."""
    shapes, above = [], np.zeros(SIZE, bool)
    for label in reversed(PRIORITY):
        own = result == LABELS[label]
        if own.any():
            contours, _ = cv2.findContours(own.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            filled = np.zeros(SIZE, np.uint8)
            cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
            n, ids = cv2.connectedComponents(((filled > 0) & ~own).astype(np.uint8), connectivity=4)
            foreign = np.bincount(ids[~above], minlength=n)      # hole pixels that are not a higher class
            fill = foreign < 200
            fill[0] = False
            shapes += [{"label": label, "points": p, "group_id": None, "description": "", "shape_type": "polygon",
                        "flags": {}, "mask": None} for p in polygons(own | fill[ids])]
        above |= own
    return {"version": "6.3.1", "flags": {"bad": bad, "draft": True}, "shapes": shapes[::-1],
            "imagePath": f"../../../labeling/{split}/{frame_id}.jpg", "imageData": None,
            "imageHeight": H, "imageWidth": W}


def overlay(image: np.ndarray, result: np.ndarray, frame_id: str, bad: bool) -> np.ndarray:
    paint = image.copy()
    for label, colour in COLOURS.items():
        paint[result == LABELS[label]] = colour
    view = cv2.addWeighted(image, 0.62, paint, 0.38, 0)
    for label, colour in COLOURS.items():
        contours, _ = cv2.findContours((result == LABELS[label]).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(view, contours, -1, colour, 5)
    view = cv2.resize(view, (640, 360), interpolation=cv2.INTER_AREA)
    cv2.rectangle(view, (0, 0), (190, 28), (0, 0, 0), -1)
    cv2.putText(view, frame_id + (" BAD" if bad else ""), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    return view


def touched(path: Path, draft_hash: str | None) -> bool:
    """True if the JSON exists and is not the draft this script wrote: a person has worked on it."""
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != draft_hash


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[3] / "data")
    parser.add_argument("--prompts", type=Path, help="default: data/labels/prelabel_prompts.txt")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/misis-cv/sam2")
    parser.add_argument("--only", default="", help="only frames whose id starts with this text (several: separate with commas)")
    parser.add_argument("--preview", type=Path, help="only write preview images to this folder, no JSON")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    data = args.data_root.resolve()
    prompts = args.prompts or data / "labels" / "prelabel_prompts.txt"
    split_of = {r["frame_id"]: r["split"] for r in csv.DictReader((data / "keyframes.csv").open(encoding="utf-8"))}
    wanted = {x.strip() for split in SPLITS
              for x in (data / "splits" / f"to_label_{split}.txt").read_text().splitlines() if x.strip()}

    jobs: dict[str, list[list[str]]] = {}
    for number, line in enumerate(prompts.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        frame_id, *ops = (part.strip() for part in line.split("|"))
        if frame_id not in wanted or split_of.get(frame_id) not in SPLITS:
            parser.error(f"line {number}: {frame_id} is not in data/splits/to_label_*.txt")
        if frame_id in jobs:
            parser.error(f"line {number}: {frame_id} is repeated")
        jobs[frame_id] = [op.split() for op in ops]
    if args.only:
        jobs = {k: v for k, v in jobs.items() if k.startswith(tuple(args.only.split(",")))}

    sam = Sam(args.cache, args.threads)
    target = data / "labels" / "json"
    manifest_path = data / "labels" / "prelabel_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    views, written, kept, worst = [], 0, [], 0.0
    for frame_id, ops in jobs.items():
        path = target / split_of[frame_id] / f"{frame_id}.json"
        if not args.preview and touched(path, manifest.get(frame_id)):
            kept.append(frame_id)
            continue
        image = cv2.imread(str(data / "raw" / "frames" / f"{frame_id}.jpg"))
        try:
            result, bad = draw(ops, image, sam, sam.features(frame_id, image))
        except (ValueError, IndexError) as exc:
            parser.error(f"{frame_id}: {exc}")
        if args.preview:
            views.append(overlay(image, result, frame_id, bad))
            continue
        text = json.dumps(to_json(frame_id, split_of[frame_id], result, bad), ensure_ascii=False, indent=2).encode()
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(text)
        if not bad:                                # what labels_to_masks.py will read back
            back, _ = convert(temporary, drafts=True)
            worst = max(worst, float((back != result).mean()))
        if touched(path, manifest.get(frame_id)):  # saved in labelme while this frame was drawn
            temporary.unlink()
            kept.append(frame_id)
            continue
        os.replace(temporary, path)
        manifest[frame_id] = hashlib.sha256(text).hexdigest()
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        written += 1
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
        for k in range(0, len(views), 12):
            page = np.zeros((1440, 1920, 3), np.uint8)
            for j, view in enumerate(views[k:k + 12]):
                page[j // 3 * 360:j // 3 * 360 + 360, j % 3 * 640:j % 3 * 640 + 640] = view
            cv2.imwrite(str(args.preview / f"preview_{k // 12:02d}.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"Previews of {len(views)} frames written to {args.preview}")
        return 0
    print(f"{written} drafts written to {target}; largest polygon-to-mask difference: {100 * worst:.2f}% of the image")
    if kept:
        print(f"{len(kept)} frames already edited by a person, left unchanged: {', '.join(kept[:8])}{' …' if len(kept) > 8 else ''}")
    missing = sorted(wanted - {p.stem for p in target.glob('*/*.json')})
    if missing:
        print(f"{len(missing)} frames without an annotation: {', '.join(missing[:8])}{' …' if len(missing) > 8 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
