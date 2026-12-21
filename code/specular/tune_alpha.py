"""Choose alpha and eps of the specular map on the validation split.

From code/, after the val frames were reviewed and exported by
labels_to_masks.py, and after compute_smaps.py has written alignment.csv:
    python specular/tune_alpha.py
    python specular/tune_alpha.py --eps 0.03 0.1 0.3 1 3    # several eps as well

For every alpha and eps the map is recomputed with the stored homographies. The score is
the AUROC of S as a detector of the class `glossy` against the other ground
classes (bare, snow, slush); background and ignore are left out. Only the val split is
read: train is for the networks and test must not influence any parameter.
Nothing is written; pass the chosen values to compute_smaps.py --alpha --eps.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

import smap
from compute_smaps import load, read_alignment, read_csv

GLOSSY, OTHER_GROUND = 2, (1, 3, 4)
BINS = 2048


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Area under the ROC curve from two histograms over the same bins; ties count one half."""
    if not positive.sum() or not negative.sum():
        return float("nan")
    below = np.cumsum(negative) - negative
    return float((positive * (below + 0.5 * negative)).sum() / (positive.sum() * negative.sum()))


def histograms(S: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bins = np.minimum((S * BINS).astype(int), BINS - 1)
    return (np.bincount(bins[mask == GLOSSY], minlength=BINS).astype(float),
            np.bincount(bins[np.isin(mask, OTHER_GROUND)], minlength=BINS).astype(float))


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=root / "data")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1, 2, 4, 8])
    ap.add_argument("--eps", type=float, nargs="+", default=[smap.Params().eps])
    ap.add_argument("--min-frames", type=int, default=20, help="fewest val masks for a meaningful result")
    args = ap.parse_args()

    names = [r["frame_id"] for r in read_csv(args.data / "keyframes.csv") if r["split"] == "val" and r["status"] == "ok"]
    names = [n for n in names if (args.data / "labels" / f"{n}.png").exists()]
    if len(names) < args.min_frames:
        print(f"only {len(names)} checked val masks, at least {args.min_frames} are needed; "
              "check the val labels and run labels_to_masks.py first", file=sys.stderr)
        return 1
    known = read_alignment(args.data / "specular" / "alignment.csv")

    settings = [(name, e, a, aligned) for name, aligned in (("S", True), ("H = I", False))
                for e in args.eps for a in args.alphas]
    pooled = {s: [np.zeros(BINS), np.zeros(BINS)] for s in settings}
    single = {s: [] for s in settings}
    for name in names:
        mask = cv2.imread(str(args.data / "labels" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.resize(mask, (smap.WIDTH, smap.HEIGHT), interpolation=cv2.INTER_NEAREST)
        key, others = load(args.data / "raw" / "frames", name)
        for s in settings:
            result = smap.specular_map(key, others, replace(smap.Params(), eps=s[1], alpha=s[2]), s[3],
                                       known[name] if s[3] else None)
            if not result.ok:
                continue
            positive, negative = histograms(result.S, mask)
            pooled[s][0] += positive
            pooled[s][1] += negative
            if positive.sum() >= 500 and negative.sum() >= 500:
                single[s].append(auroc(positive, negative))
    print(f"{len(names)} val frames, {len(single[settings[0]])} with both glossy and other ground")
    print("variant     eps  alpha  AUROC pooled  AUROC mean over frames")
    for s in settings:
        mean = np.mean(single[s]) if single[s] else float("nan")
        print(f"{s[0]:7s} {s[1]:6g} {s[2]:6g}  {auroc(*pooled[s]):12.3f}  {mean:10.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
