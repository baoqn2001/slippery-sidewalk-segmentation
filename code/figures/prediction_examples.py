"""Figure: test predictions of the five seed-42 runs next to the labels.

From code/, in an environment with numpy, Pillow and matplotlib:
    python -m figures.prediction_examples
    python -m figures.prediction_examples --preview /tmp/fig   # also writes a PNG
    python -m figures.prediction_examples --list               # only print the rows

The rows follow a rule on the labels alone, fixed before any prediction was
viewed: the day and the evening test frame with the largest share of glossy
pixels, then the test frame with the largest share of slush at any time of day
(the twilight test frames contain no glossy pixels). Ties go to the smaller
frame id. Reads the anonymised frames, the masks and the predictions/ folders
of the runs; writes figures/prediction_examples.pdf, two columns wide.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from . import style

RUNS_DIR = style.ROOT / "experiments" / "runs"
# (column title, run folder): the seed-42 runs of the five configurations.
# Inputs are named as in Table II of the article: I_t and S_t.
RUNS = (
    ("DeepLabV3+\n$I_t$", "20261221-0137_deeplabv3plus_rgb"),
    ("DeepLabV3+\n$I_t$, $S_t$", "20261221-0243_deeplabv3plus_rgb_s"),
    ("SegFormer\n$I_t$", "20261221-0204_segformer_b2_rgb"),
    ("SegFormer\n$I_t$, $S_t$", "20261221-0309_segformer_b2_rgb_s"),
    ("SegFormer\n$I_t$, $S_t$\nбез выравнивания", "20261221-0350_segformer_b2_rgb_s_noalign"),
)
TIME_RU = {"day": "день", "twilight": "сумерки", "evening": "вечер"}
SLUSH = 4
TILE = (480, 270)
BORDER = "#BBBBBB"


def test_frames(runs_dir: Path) -> list[str]:
    sets = [{p.stem for p in (runs_dir / run / "predictions").glob("*.png")} for _, run in RUNS]
    if not sets[0] or any(s != sets[0] for s in sets):
        raise ValueError("The runs must hold predictions for the same, non-empty set of frames")
    return sorted(sets[0])


def _full_mask(data: Path, frame_id: str) -> np.ndarray:
    with Image.open(data / "labels" / f"{frame_id}.png") as im:
        return np.asarray(im)


def select_rows(data: Path, runs_dir: Path) -> list[tuple[str, str]]:
    """(time of day, frame id) per row; labels only, predictions are not read."""
    with open(data / "keyframes.csv", newline="", encoding="utf-8") as f:
        time_of_day = {r["frame_id"]: r["time_of_day"] for r in csv.DictReader(f)}
    frames = test_frames(runs_dir)
    masks = {f: _full_mask(data, f) for f in frames}

    def best(code: int, pool: list[str]) -> str:
        shares = [(-(masks[f] == code).mean(), f) for f in pool]
        top = min(shares)
        if top[0] == 0:
            raise ValueError(f"No frame in the pool contains class {code}")
        return top[1]

    rows = []
    for tod in ("day", "evening"):
        frame = best(style.GLOSSY, [f for f in frames if time_of_day[f] == tod])
        rows.append((tod, frame))
    frame = best(SLUSH, frames)
    rows.append((time_of_day[frame], frame))
    return rows


def build(rows, data: Path, runs_dir: Path):
    style.setup()
    ncol = 2 + len(RUNS)
    titles = ["кадр", "разметка"] + [title for title, _ in RUNS]
    title_lines = max(t.count("\n") + 1 for t in titles)
    left, gap, legend_h = 0.16, 0.03, 0.22
    title_h = 0.11 + 0.11 * title_lines  # 0.33 in for two-line titles
    w = (style.TEXT_IN - left - gap * (ncol - 1)) / ncol
    h = w * TILE[1] / TILE[0]
    height = title_h + len(rows) * h + (len(rows) - 1) * gap + legend_h
    fig = plt.figure(figsize=(style.TEXT_IN, height))

    present: set[int] = set()
    for row, (tod, frame_id) in enumerate(rows):
        label = style.load_mask(data / "labels" / f"{frame_id}.png", TILE)
        tiles = [style.load_rgb(data / "frames" / f"{frame_id}.jpg", TILE), style.paint(label)]
        for _, run in RUNS:
            tiles.append(style.paint(style.load_mask(runs_dir / run / "predictions" / f"{frame_id}.png", TILE)))
        present |= set(np.unique(label).tolist())
        y = legend_h + (len(rows) - 1 - row) * (h + gap)
        for col, picture in enumerate(tiles):
            x = left + col * (w + gap)
            ax = fig.add_axes((x / style.TEXT_IN, y / height, w / style.TEXT_IN, h / height))
            ax.imshow(picture, interpolation="none")
            style.bare_axis(ax)
            if col > 0:  # a thin frame shows where a white (background) mask ends
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(BORDER)
                    spine.set_linewidth(0.3)
            if row == 0:
                ax.set_title(titles[col], pad=2, linespacing=1.15)
            if col == 0:
                ax.set_ylabel(TIME_RU[tod], labelpad=2)

    # All four surface classes; "excluded" only when a shown label has it.
    codes = [c for c in style.CLASS_COLORS if c != 255 or c in present]
    handles = [Patch(facecolor="white", edgecolor=BORDER, linewidth=0.3, label="фон")]
    handles += style.legend_handles(codes, alpha=1.0)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               handlelength=1.2, handleheight=0.8, handletextpad=0.4, columnspacing=1.2,
               borderaxespad=0.1)
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=style.DATA)
    ap.add_argument("--runs", type=Path, default=RUNS_DIR)
    ap.add_argument("--out", type=Path, default=style.OUT)
    ap.add_argument("--preview", type=Path, help="also write a 400 dpi PNG here")
    ap.add_argument("--list", action="store_true", help="print the selected rows and stop")
    args = ap.parse_args()
    rows = select_rows(args.data, args.runs)
    for tod, frame_id in rows:
        print(f"{tod}\t{frame_id}")
    if args.list:
        return 0
    print(style.save(build(rows, args.data, args.runs), "prediction_examples", args.out, args.preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
