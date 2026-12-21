"""Dataset Viewer preview for the Hugging Face copy of the dataset.

Run after export_hf.py, from code/, in an environment with
datasets, Pillow and numpy (misis-cv has no `datasets`; a separate venv with
`pip install datasets` is enough):
    python data_prep/hf_preview.py

Writes <export>/preview/{train,validation,test}-00000-of-00001.parquet with the
labelled key frames: image (the published JPEG bytes), mask (palette PNG whose
pixel values are the class codes of dataset_card.md) and metadata. Then loads the
export folder the way the Hub does, through the configs of its README.md, and
checks row counts and masks against the files.
"""

from __future__ import annotations

import argparse
import csv
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
from datasets import Dataset, Features, Image, Value, load_dataset
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[3]
SPLITS = {"train": "train", "val": "validation", "test": "test"}
# Same colours as code/figures/style.py; background black.
PALETTE = {0: (0, 0, 0), 1: (0xE6, 0x9F, 0x00), 2: (0x00, 0x72, 0xB2), 3: (0x00, 0x9E, 0x73),
           4: (0xCC, 0x79, 0xA7), 255: (0x99, 0x99, 0x99)}
FEATURES = Features({
    "frame_id": Value("string"),
    "video_id": Value("string"),
    "group_id": Value("string"),
    "time_of_day": Value("string"),
    "label_source": Value("string"),
    "image": Image(),
    "mask": Image(),
})


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def palette_png(path: Path) -> bytes:
    mask = np.asarray(PILImage.open(path))
    if mask.ndim != 2 or not set(np.unique(mask).tolist()) <= set(PALETTE):
        raise ValueError(f"{path}: unexpected mask values")
    flat = [0] * 768
    for code, rgb in PALETTE.items():
        flat[3 * code:3 * code + 3] = rgb
    image = PILImage.fromarray(mask)
    image.putpalette(flat)  # mode L -> P, indices unchanged
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def build(export: Path) -> dict[str, int]:
    meta = {r["frame_id"]: r for r in read_csv(export / "keyframes.csv")}
    sources = read_csv(export / "labels" / "label_source.csv")
    target = export / "preview"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()
    counts = {}
    for split, name in SPLITS.items():
        ids = sorted(r["frame_id"] for r in sources if r["split"] == split)
        source = {r["frame_id"]: r["source"] for r in sources}
        rows = {key: [] for key in FEATURES}
        for frame_id in ids:
            m = meta[frame_id]
            rows["frame_id"].append(frame_id)
            rows["video_id"].append(m["video_id"])
            rows["group_id"].append(m["walk_id"])
            rows["time_of_day"].append(m["time_of_day"])
            rows["label_source"].append(source[frame_id])
            rows["image"].append({"bytes": (export / "frames" / f"{frame_id}.jpg").read_bytes(),
                                  "path": f"{frame_id}.jpg"})
            rows["mask"].append({"bytes": palette_png(export / "labels" / f"{frame_id}.png"),
                                 "path": f"{frame_id}.png"})
        Dataset.from_dict(rows, features=FEATURES).to_parquet(
            str(target / f"{name}-00000-of-00001.parquet"))
        counts[name] = len(ids)
    return counts


def verify(export: Path, counts: dict[str, int]) -> None:
    cache = Path(tempfile.mkdtemp(prefix="hf_preview_"))
    try:
        loaded = load_dataset(str(export), cache_dir=str(cache))
        got = {name: len(loaded[name]) for name in loaded}
        if got != counts:
            raise ValueError(f"rows {got} != {counts}")
        for name, split in loaded.items():
            row = split[0]
            original = np.asarray(PILImage.open(export / "labels" / f"{row['frame_id']}.png"))
            if not np.array_equal(np.asarray(row["mask"]), original):
                raise ValueError(f"{name}: preview mask differs from labels/{row['frame_id']}.png")
            if row["image"].size != (1920, 1080):
                raise ValueError(f"{name}: unexpected image size {row['image'].size}")
        print("verified", got, list(loaded["test"].features))
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", type=Path, default=ROOT / "data" / "hf" / "slippery-sidewalk-segmentation")
    args = ap.parse_args()
    counts = build(args.export)
    verify(args.export, counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
