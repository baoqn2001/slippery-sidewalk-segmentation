"""Shared style and image helpers for the article figures.

Only numpy, Pillow and matplotlib are needed, so the figures can be drawn
without the training stack. By default the figures read data/ next to the
repository and write to figures/ of the repository.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parents[2] / "figures"

# One column of misisarticle.cls: (21 - 2 * 1.57 - 0.635) / 2 cm.
COLUMN_IN = 8.61 / 2.54
# Both columns and the gap, for figure*: 21 - 2 * 1.57 cm.
TEXT_IN = 17.86 / 2.54
FONT_PT = 8

# Okabe-Ito colours for the label codes; 0 (background) stays unpainted.
CLASS_COLORS = {
    1: "#E69F00",  # bare
    2: "#0072B2",  # glossy
    3: "#009E73",  # snow
    4: "#CC79A7",  # slush
    255: "#999999",  # ignore
}
CLASS_NAMES_RU = {
    1: "открытое покрытие",
    2: "блестящее покрытие",
    3: "снег",
    4: "снежная каша",
    255: "исключённые",
}
GLOSSY = 2
OVERLAY_ALPHA = 0.55
S_CMAP = "inferno"


def setup() -> None:
    """Times New Roman 8 pt everywhere, TrueType fonts embedded in PDF."""
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": FONT_PT,
        "axes.titlesize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "legend.fontsize": FONT_PT,
        "xtick.labelsize": FONT_PT,
        "ytick.labelsize": FONT_PT,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.4,
        "xtick.major.width": 0.4,
        "xtick.major.size": 2,
        "savefig.pad_inches": 0.01,
    })


def load_rgb(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(size, Image.Resampling.BOX))


def load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode not in ("L", "P"):
            raise ValueError(f"{path}: expected an 8-bit mask, got mode {im.mode}")
        return np.asarray(im.resize(size, Image.Resampling.NEAREST))


def load_smap(path: Path, size: tuple[int, int]) -> np.ndarray:
    """16-bit PNG in [0, 65535] -> float32 in [0, 1]."""
    with Image.open(path) as im:
        raw = np.asarray(im, dtype=np.float32) / 65535.0
    if raw.ndim != 2:
        raise ValueError(f"{path}: expected a single-channel map")
    small = Image.fromarray(raw).resize(size, Image.Resampling.BOX)  # float32 -> mode "F"
    return np.clip(np.asarray(small), 0.0, 1.0)


def hex_rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    for code, color in CLASS_COLORS.items():
        sel = mask == code
        out[sel] = (1 - alpha) * out[sel] + alpha * hex_rgb(color)
    return out.round().astype(np.uint8)


def paint(mask: np.ndarray, background=(255, 255, 255)) -> np.ndarray:
    """Flat class colours on a plain background (class 0 keeps the background)."""
    out = np.empty(mask.shape + (3,), dtype=np.uint8)
    out[:] = background
    for code, color in CLASS_COLORS.items():
        out[mask == code] = hex_rgb(color).astype(np.uint8)
    return out


def legend_handles(codes=(1, 2, 3, 4, 255), alpha: float = OVERLAY_ALPHA) -> list[Patch]:
    return [Patch(facecolor=CLASS_COLORS[c], edgecolor="none", alpha=alpha,
                  label=CLASS_NAMES_RU[c]) for c in codes]


def bare_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def save(fig, name: str, out_dir: Path, preview_dir: Path | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.pdf"
    # Fixed metadata keeps the PDF byte-stable between runs.
    fig.savefig(target, metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                  "Creator": None})
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{name}.png", dpi=400)
    plt.close(fig)
    return target
