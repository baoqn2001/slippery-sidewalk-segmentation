"""Figure: share of slippery pavement along whole test videos.

From code/, in an environment with numpy and matplotlib:
    python -m figures.route_profile <route_run> [<route_run> ...]
    python -m figures.route_profile <route_run> ... --preview /tmp/fig   # also writes a PNG

Each <route_run> is a folder written by `python -m eval.route`, for
example experiments/runs/20261221-1731_route_V04. Its route.csv holds, every
0.5 s of one video and for each of the nine SegFormer-B2 checkpoints, the
fractions of the pavement predicted as each class; keyframes.csv holds the same
fractions from the labels of the key frames. One panel per run: a row per
checkpoint (three configurations x three seeds), coloured by the share of
glossy + slush pixels on the predicted pavement, and on top a row with the
labelled key frames. Writes figures/route_profile.pdf, one column wide.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from . import style

# Row order inside a panel: configuration groups, then seeds. Seed 42 is the
# seed shared by all five configurations, so it is run 1 in the caption.
GROUPS = (
    ("rgb", "$I_t$"),
    ("rgb_s", "$I_t$, $S_t$"),
    ("rgb_s_noalign", "$I_t$, $S_t$ без\nвыравнивания"),
)
SEEDS = ("42", "1", "2")
STEP_S = 0.5  # sampling step of eval.route
KEY_W_S = 1.5  # drawn width of a labelled key frame
VMAX = 100.0
CMAP = "Blues"
NO_LABEL = "#EBEBEB"


def slippery(row: dict) -> float:
    """Glossy + slush share of the pavement, in percent."""
    return 100.0 * (float(row["glossy"]) + float(row["slush"]))


def read_run(run: Path):
    route = list(csv.DictReader(open(run / "route.csv", encoding="utf-8")))
    times = sorted({float(r["t_s"]) for r in route})
    index = {t: i for i, t in enumerate(times)}
    grid = defaultdict(lambda: np.full(len(times), np.nan))
    for r in route:
        grid[(r["variant"], r["seed"])][index[float(r["t_s"])]] = slippery(r)
    for variant, _ in GROUPS:
        for seed in SEEDS:
            values = grid.get((variant, seed))
            if values is None or np.isnan(values).any():
                raise ValueError(f"{run}: missing frames for {variant}, seed {seed}")
    keys = [(float(r["t_s"]), slippery(r))
            for r in csv.DictReader(open(run / "keyframes.csv", encoding="utf-8"))
            if r["source"] == "label"]
    if not keys:
        raise ValueError(f"{run}: keyframes.csv has no label rows")
    return np.array(times), grid, keys


def draw_panel(ax, run: Path, title: str, norm: Normalize, cmap) -> None:
    times, grid, keys = read_run(run)
    edges = np.concatenate([times - STEP_S / 2, [times[-1] + STEP_S / 2]])
    t0, t1 = edges[0], edges[-1]
    ticks, labels = [], []
    # Label row on top (y in [0, 1]); grey where a frame has no label.
    ax.add_patch(Rectangle((t0, 0), t1 - t0, 1, facecolor=NO_LABEL, edgecolor="none"))
    for t, share in keys:
        ax.add_patch(Rectangle((t - KEY_W_S / 2, 0), KEY_W_S, 1,
                               facecolor=cmap(norm(share)), edgecolor="#666666", linewidth=0.3))
    ticks.append(0.5)
    labels.append("разметка")
    y = 1.4
    for variant, name in GROUPS:
        block = np.vstack([grid[(variant, seed)] for seed in SEEDS])
        ax.pcolormesh(edges, y + np.arange(len(SEEDS) + 1), block, cmap=cmap, norm=norm,
                      shading="flat", rasterized=True)
        ticks.append(y + len(SEEDS) / 2)
        labels.append(name)
        y += len(SEEDS) + 0.4
    ax.set_xlim(t0, t1)
    ax.set_ylim(y - 0.4, 0)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0, pad=2)
    for label in ax.get_yticklabels():
        label.set_linespacing(1.0)
    ax.set_title(title, loc="left", pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="route run folders, one panel each")
    parser.add_argument("--titles", nargs="+", default=None, help="panel titles, one per run")
    parser.add_argument("--out", type=Path, default=style.OUT)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()
    titles = args.titles or [run.name for run in args.runs]
    if len(titles) != len(args.runs):
        parser.error("give one title per run")

    style.setup()
    cmap = plt.get_cmap(CMAP)
    norm = Normalize(0.0, VMAX)
    panel_h = 0.9
    fig = plt.figure(figsize=(style.COLUMN_IN, panel_h * len(args.runs) + 0.62))
    grid = fig.add_gridspec(len(args.runs) + 1, 1, height_ratios=[1] * len(args.runs) + [0.07],
                            left=0.235, right=0.965, top=0.95, bottom=0.13, hspace=0.55)
    for k, (run, title) in enumerate(zip(args.runs, titles)):
        ax = fig.add_subplot(grid[k])
        draw_panel(ax, run, title, norm, cmap)
        ax.tick_params(axis="x", pad=1)
    ax.set_xlabel("время от начала записи, с", labelpad=1)
    cax = fig.add_subplot(grid[-1])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                       orientation="horizontal")
    bar.set_label("доля скользкого покрытия, %", labelpad=1)
    bar.ax.tick_params(pad=1)
    bar.outline.set_linewidth(0.4)
    path = style.save(fig, "route_profile", args.out, args.preview)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
