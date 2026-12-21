"""Figure: key frames of the dataset and their labels by time of day.

From code/, in an environment with numpy, Pillow and matplotlib:
    python -m figures.dataset_examples
    python -m figures.dataset_examples --preview /tmp/fig   # also writes a PNG

Reads the anonymised frames (data/frames/) and the masks (data/labels/);
writes figures/dataset_examples.pdf, one column wide.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import style

# (column title, frame id): one train frame per time of day with several classes.
DEFAULT_FRAMES = (
    ("день", "V03_S001_K01"),
    ("сумерки", "V08_S000_K11"),
    ("вечер", "V10_S000_K10"),
)
ROW_TITLES = ("кадр", "разметка")
TILE = (480, 270)


def build(frames, data: Path):
    style.setup()
    n = len(frames)
    left, gap, title_h, legend_h = 0.13, 0.03, 0.15, 0.36
    w = (style.COLUMN_IN - left - gap * (n - 1)) / n
    h = w * TILE[1] / TILE[0]
    height = title_h + 2 * h + gap + legend_h
    fig = plt.figure(figsize=(style.COLUMN_IN, height))

    present: set[int] = set()
    for col, (title, frame_id) in enumerate(frames):
        rgb = style.load_rgb(data / "frames" / f"{frame_id}.jpg", TILE)
        mask = style.load_mask(data / "labels" / f"{frame_id}.png", TILE)
        present |= set(np.unique(mask).tolist())
        for row, picture in enumerate((rgb, style.overlay(rgb, mask))):
            x = left + col * (w + gap)
            y = legend_h + (1 - row) * (h + gap)
            ax = fig.add_axes((x / style.COLUMN_IN, y / height, w / style.COLUMN_IN, h / height))
            ax.imshow(picture, interpolation="none")
            style.bare_axis(ax)
            if row == 0:
                ax.set_title(title, pad=2)
            if col == 0:
                ax.set_ylabel(ROW_TITLES[row], labelpad=2)

    codes = [c for c in style.CLASS_COLORS if c in present]
    fig.legend(handles=style.legend_handles(codes), loc="lower center", ncol=3,
               frameon=False, handlelength=1.2, handleheight=0.8, handletextpad=0.4,
               columnspacing=0.9, borderaxespad=0.1)
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", nargs="+", metavar="TITLE=FRAME_ID",
                    help="override the default columns, e.g. день=V03_S001_K01")
    ap.add_argument("--data", type=Path, default=style.DATA)
    ap.add_argument("--out", type=Path, default=style.OUT)
    ap.add_argument("--preview", type=Path, help="also write a 400 dpi PNG here")
    args = ap.parse_args()
    frames = DEFAULT_FRAMES
    if args.frames:
        frames = tuple(tuple(item.split("=", 1)) for item in args.frames)
    print(style.save(build(frames, args.data), "dataset_examples", args.out, args.preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
