"""Contact sheets of the specular map: key frame | S | S with H = I.

From code/, after compute_smaps.py:
    python specular/preview.py day V03_S001_K20 V02_S000_K10
    python specular/preview.py evening V08_S000_K11 V11_S001_K06

Writes data/specular/examples/<name>.jpg. The pictures are not anonymised:
internal use only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

TILE = (640, 360)


def heat(path: Path) -> np.ndarray:
    S = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if S is None:
        raise FileNotFoundError(path)
    S = cv2.resize(S, TILE, interpolation=cv2.INTER_AREA)
    return cv2.applyColorMap((S / 257).astype(np.uint8), cv2.COLORMAP_INFERNO)


def caption(tile: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(tile, (0, 0), (12 + 11 * len(text), 28), (0, 0, 0), -1)
    cv2.putText(tile, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name")
    ap.add_argument("frames", nargs="+", metavar="FRAME_ID")
    ap.add_argument("--data", type=Path, default=root / "data")
    args = ap.parse_args()
    rows = []
    for frame_id in args.frames:
        picture = cv2.imread(str(args.data / "raw" / "frames" / f"{frame_id}.jpg"))
        if picture is None:
            raise FileNotFoundError(frame_id)
        rows.append(np.hstack([
            caption(cv2.resize(picture, TILE, interpolation=cv2.INTER_AREA), frame_id),
            caption(heat(args.data / "specular" / f"{frame_id}_S.png"), "S"),
            caption(heat(args.data / "specular_noalign" / f"{frame_id}_S.png"), "S, H = I")]))
    out = args.data / "specular" / "examples"
    out.mkdir(exist_ok=True)
    target = out / f"{args.name}.jpg"
    if not cv2.imwrite(str(target), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(target)
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
