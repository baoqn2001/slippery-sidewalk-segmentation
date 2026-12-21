"""Convert labelme JSON annotations to PNG class masks.

From code/, with the misis-cv environment active:
    python data_prep/labels_to_masks.py

Reads data/labels/json/<split>/<frame_id>.json and writes
  data/labels/<frame_id>.png       8-bit mask: 0 background (unlabelled), 1 bare,
                                   2 glossy, 3 snow, 4 slush, 255 ignore
  data/labels/label_source.csv     frame_id, split, source, n_shapes, json_mtime
  data/labels/label_stats.md       pixel share of every class per split
Overlapping shapes are resolved by class priority, not drawing order:
ignore > glossy > slush > snow > bare. So the whole sidewalk can be one SAM
mask and glossy patches drawn on top later, or the other way round.
A JSON without shapes is skipped (the frame was only opened), and so is a
frame ticked with the image flag `bad` (unusable picture). A frame that still
carries the flag `draft` (prelabel.py) is skipped until a person has
checked it and cleared the flag. Masks are rewritten only when their JSON changed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

LABELS = {"bare": 1, "glossy": 2, "snow": 3, "slush": 4, "ignore": 255}
PRIORITY = ("bare", "snow", "slush", "glossy", "ignore")   # painted in this order, later wins
NAMES = {0: "background", 1: "bare", 2: "glossy", 3: "snow", 4: "slush", 255: "ignore"}
SIZE = (1080, 1920)                                       # height, width of every keyframe
SOURCE_COLUMNS = ["frame_id", "split", "source", "n_shapes", "json_mtime"]
MSK = ZoneInfo("Europe/Moscow")


def shape_mask(shape: dict, size: tuple[int, int]) -> np.ndarray:
    """Boolean mask of one labelme shape, as labelme.utils.shapes_to_label draws it."""
    kind = shape.get("shape_type") or "polygon"
    points = [tuple(p) for p in shape["points"]]
    if kind == "mask":
        if not shape.get("mask"):
            raise ValueError("mask shape without mask data")
        part = np.asarray(Image.open(io.BytesIO(base64.b64decode(shape["mask"])))).astype(bool)
        if part.ndim == 3:
            part = part.any(axis=2)
        (x1, y1), (x2, y2) = np.asarray(points).astype(int)
        full = np.zeros(size, bool)
        full[y1:y2 + 1, x1:x2 + 1] = part[:y2 - y1 + 1, :x2 - x1 + 1]
        return full
    canvas = Image.new("L", (size[1], size[0]), 0)
    draw = ImageDraw.Draw(canvas)
    if kind in ("polygon", "oriented_rectangle"):
        if len(points) < 3:
            raise ValueError(f"polygon with only {len(points)} points")
        draw.polygon(points, outline=1, fill=1)
    elif kind == "rectangle":
        (x0, y0), (x1, y1) = points
        draw.rectangle(((min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))), outline=1, fill=1)
    elif kind == "circle":
        (cx, cy), (px, py) = points
        r = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        draw.ellipse(((cx - r, cy - r), (cx + r, cy + r)), outline=1, fill=1)
    else:
        raise ValueError(f"shape type {kind!r} cannot be used for segmentation (use a polygon or AI-Mask)")
    return np.asarray(canvas, bool)


def convert(path: Path, drafts: bool = False) -> tuple[np.ndarray | None, int]:
    """Mask and number of shapes; the mask is None for a frame flagged bad."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("flags") or {}).get("draft") and not drafts:
        raise ValueError("draft not checked yet")
    if (data.get("flags") or {}).get("bad"):
        return None, len(data.get("shapes") or [])
    size = (int(data.get("imageHeight") or SIZE[0]), int(data.get("imageWidth") or SIZE[1]))
    if size != SIZE:
        raise ValueError(f"size {size[1]}x{size[0]}, expected {SIZE[1]}x{SIZE[0]}")
    shapes = data.get("shapes") or []
    unknown = sorted({s.get("label", "") for s in shapes} - set(LABELS))
    if unknown:
        raise ValueError(f"unknown labels {unknown}; use only {', '.join(LABELS)}")
    mask = np.zeros(SIZE, np.uint8)
    for label in PRIORITY:
        for number, shape in enumerate(s for s in shapes if s["label"] == label):
            try:
                mask[shape_mask(shape, SIZE)] = LABELS[label]
            except (ValueError, KeyError) as exc:
                raise ValueError(f"shape {label} #{number + 1}: {exc}") from exc
    return mask, len(shapes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[3] / "data")
    parser.add_argument("--all", action="store_true", help="rewrite every mask, even if its JSON is unchanged")
    args = parser.parse_args()
    data = args.data_root.resolve()
    labels = data / "labels"
    split_of = {r["frame_id"]: r["split"] for r in csv.DictReader((data / "keyframes.csv").open(encoding="utf-8"))}

    old = {r["frame_id"]: r for r in csv.DictReader((labels / "label_source.csv").open(encoding="utf-8"))} \
        if (labels / "label_source.csv").is_file() else {}
    rows, problems, written, skipped, bad, drafts = {}, [], 0, [], [], []
    for path in sorted((labels / "json").glob("*/*.json")):
        frame_id, folder = path.stem, path.parent.name
        if frame_id not in split_of:
            problems.append(f"{path.name}: not in keyframes.csv")
            continue
        if split_of[frame_id] != folder:
            problems.append(f"{path.name}: stored in json/{folder} but the frame belongs to {split_of[frame_id]}")
        mtime = datetime.fromtimestamp(path.stat().st_mtime, MSK).isoformat(timespec="seconds")
        target = labels / f"{frame_id}.png"
        previous = old.get(frame_id, {})
        if not args.all and target.is_file() and previous.get("json_mtime") == mtime:
            rows[frame_id] = previous
            continue
        try:
            flags = json.loads(path.read_text(encoding="utf-8")).get("flags") or {}
            if flags.get("draft"):                 # not checked by a person yet
                drafts.append(frame_id)
                target.unlink(missing_ok=True)
                continue
            mask, n_shapes = convert(path)
        except (ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
            problems.append(f"{path.name}: {exc}" + (" (old mask kept)" if previous else ""))
            if previous and target.is_file():
                rows[frame_id] = previous
            continue
        if mask is None or n_shapes == 0:
            (bad if mask is None else skipped).append(frame_id)
            target.unlink(missing_ok=True)
            continue
        Image.fromarray(mask, mode="L").save(target)
        written += 1
        rows[frame_id] = {"frame_id": frame_id, "split": split_of[frame_id],
                          "source": "prelabel_corrected" if "draft" in flags else previous.get("source") or "manual",
                          "n_shapes": str(n_shapes),
                          "json_mtime": mtime}
    for frame_id in old.keys() - rows.keys():  # JSON deleted or emptied: drop the stale mask
        (labels / f"{frame_id}.png").unlink(missing_ok=True)

    with (labels / "label_source.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))

    lines = [f"# Label statistics ({datetime.now(MSK):%Y-%m-%d %H:%M})", "",
             "Pixel share of every class (%) in the labelled frames.", "",
             "| Split | Frames | " + " | ".join(NAMES.values()) + " |", "|---|---|" + "---|" * len(NAMES)]
    for split in ("train", "val", "test"):
        ids = [k for k, r in rows.items() if r["split"] == split]
        counts: Counter = Counter()
        for frame_id in ids:
            values, n = np.unique(np.asarray(Image.open(labels / f"{frame_id}.png")), return_counts=True)
            counts.update(dict(zip(values.tolist(), n.tolist())))
        total = sum(counts.values()) or 1
        lines.append(f"| {split} | {len(ids)} | " + " | ".join(f"{100 * counts[v] / total:.1f}" for v in NAMES) + " |")
    (labels / "label_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{written} masks written, {len(rows)} labelled frames in total. Statistics: {labels / 'label_stats.md'}")
    if skipped:
        print(f"Skipped {len(skipped)} JSON files without shapes: {', '.join(skipped[:5])}{' …' if len(skipped) > 5 else ''}")
    if drafts:
        print(f"Skipped {len(drafts)} drafts not checked yet (flag draft): {', '.join(drafts[:5])}{' …' if len(drafts) > 5 else ''}")
    if bad:
        print(f"Frames flagged bad (not used): {', '.join(bad)}")
    for item in problems:
        print(f"  ! {item}", file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
