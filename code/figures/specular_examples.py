"""Figure: key frame, specular map S and S without alignment (H = I).

From code/, in an environment with numpy, Pillow and matplotlib:
    python -m figures.specular_examples
    python -m figures.specular_examples --preview /tmp/fig   # also writes a PNG

Reads data/frames/, data/specular/, data/specular_noalign/ and data/labels/
(only to outline the labelled glossy surface); writes
figures/specular_examples.pdf, one column wide.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from . import style

# (row title, frame id): glossy surface at twilight and in the evening, and a day
# frame where S separates the wet asphalt poorly (limitation stated in the text).
DEFAULT_FRAMES = (
    ("сумерки", "V08_S000_K11"),
    ("вечер", "V16_S000_K03"),
    ("день", "V03_S001_K01"),
)
COL_TITLES = ("кадр $I_t$", "карта $S_t$", "$S_t$ без выравнивания")
TILE = (480, 270)
OUTLINE = "#00E5FF"


def build(frames, data: Path):
    style.setup()
    n = len(frames)
    left, gap, title_h, bottom_h = 0.13, 0.03, 0.15, 0.36
    w = (style.COLUMN_IN - left - 2 * gap) / 3
    h = w * TILE[1] / TILE[0]
    height = title_h + n * h + (n - 1) * gap + bottom_h
    fig = plt.figure(figsize=(style.COLUMN_IN, height))
    xs = np.arange(TILE[0]) + 0.5
    ys = np.arange(TILE[1]) + 0.5

    for row, (title, frame_id) in enumerate(frames):
        rgb = style.load_rgb(data / "frames" / f"{frame_id}.jpg", TILE)
        glossy = style.load_mask(data / "labels" / f"{frame_id}.png", TILE) == style.GLOSSY
        maps = (style.load_smap(data / "specular" / f"{frame_id}_S.png", TILE),
                style.load_smap(data / "specular_noalign" / f"{frame_id}_S.png", TILE))
        y = bottom_h + (n - 1 - row) * (h + gap)
        for col in range(3):
            x = left + col * (w + gap)
            ax = fig.add_axes((x / style.COLUMN_IN, y / height, w / style.COLUMN_IN, h / height))
            extent = (0, TILE[0], TILE[1], 0)
            if col == 0:
                ax.imshow(rgb, interpolation="none", extent=extent)
                ax.set_ylabel(title, labelpad=2)
            else:
                ax.imshow(maps[col - 1], cmap=style.S_CMAP, vmin=0, vmax=1,
                          interpolation="none", extent=extent)
                if glossy.any():
                    ax.contour(xs, ys, glossy.astype(np.float32), levels=[0.5],
                               colors=OUTLINE, linewidths=0.5)
            ax.set_xlim(0, TILE[0])
            ax.set_ylim(TILE[1], 0)
            style.bare_axis(ax)
            if row == 0:
                ax.set_title(COL_TITLES[col], pad=2)

    # Colour bar under the two map columns, outline key under the frame column.
    bar_x = left + w + gap
    bar = fig.add_axes((bar_x / style.COLUMN_IN, 0.20 / height,
                        (2 * w + gap) / style.COLUMN_IN, 0.06 / height))
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), cmap=style.S_CMAP), cax=bar,
                      orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.set_xticklabels(["0", "0,5", "1"])
    ticks = cb.ax.get_xticklabels()
    ticks[0].set_horizontalalignment("left")  # keep the end labels inside the column
    ticks[-1].set_horizontalalignment("right")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(pad=1)
    key = Line2D([], [], color=OUTLINE, linewidth=1.0,
                 label="граница блестящего\nпокрытия (разметка)")
    fig.legend(handles=[key], loc="lower left", bbox_to_anchor=(0.0, 0.0),
               frameon=False, handlelength=1.0, handletextpad=0.3, borderaxespad=0.0,
               borderpad=0.1)
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frames", nargs="+", metavar="TITLE=FRAME_ID",
                    help="override the default rows, e.g. вечер=V16_S000_K03")
    ap.add_argument("--data", type=Path, default=style.DATA)
    ap.add_argument("--out", type=Path, default=style.OUT)
    ap.add_argument("--preview", type=Path, help="also write a 400 dpi PNG here")
    args = ap.parse_args()
    frames = DEFAULT_FRAMES
    if args.frames:
        frames = tuple(tuple(item.split("=", 1)) for item in args.frames)
    print(style.save(build(frames, args.data), "specular_examples", args.out, args.preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
