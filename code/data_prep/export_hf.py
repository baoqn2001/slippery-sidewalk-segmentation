"""Build the public Hugging Face copy of the dataset.

From code/, in the misis-cv environment:
    python data_prep/export_hf.py --repo-id USER/slippery-sidewalk-segmentation
    python data_prep/export_hf.py --repo-id USER/... --card-only   # README.md only

Writes data/hf/slippery-sidewalk-segmentation/ (outside the repository) with the
layout of data/ that the code reads, so a download can be passed as --data-root:
  frames/                       key frames and neighbours n-6, n-3, n+3, n+6 (output of anonymize.py)
  labels/                       masks (codes in dataset_card.md), json/<split>/ (labelme), label_source.csv
  specular/, specular_noalign/  S maps (16-bit PNG); specular/ also frames.csv, alignment.csv, params.json
  splits/                       split lists, to_label_* lists, segments.csv, phash_cross_split.csv
  keyframes.csv, walks.csv, videos.csv
  README.md                     dataset card: dataset_card.md with the {{...}} fields filled in
Then build the viewer preview with hf_preview.py.

Privacy, on top of anonymize.py. A face or plate box found in one frame of a five-frame
chain without a matching box in another frame of that chain is blurred in the
other frame as well, grown by a camera-motion margin. Inside every face and
plate box of a key frame both S maps are flattened, because S keeps the outline
of nearby faces. data/ itself is never modified. Not exported: raw frames,
videos, GPS, place names, pictures made from raw frames, labelling prompts,
internal reports. A private summary goes to data/hf/export_report.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anonymize import Config, Detection, blur_regions, expand_box, write_jpeg_atomic  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
NAME = "slippery-sidewalk-segmentation"
CARD = Path(__file__).resolve().parent / "dataset_card.md"
OFFSETS = (-6, -3, 0, 3, 6)
SPLITS = ("train", "val", "test")
W, H = 1920, 1080
S_W, S_H = 1024, 576
MOTION_PX = 8.0  # camera shift per frame step at 1920 px (keyframes.csv: ~20 px per 12 steps at 480 px)
ROAD = (1, 2, 3, 4)  # labelled surface classes

WALK_COLUMNS = ["walk_id", "split", "date", "time_start", "time_end", "time_of_day", "n_videos",
                "duration_min", "weather", "temp_c"]
VIDEO_COLUMNS = ["video_id", "walk_id", "duration_s", "fps", "width", "height", "rotation", "hdr"]
SOURCE_COLUMNS = ["frame_id", "split", "source", "n_shapes"]
SPLIT_FILES = [f"{s}.txt" for s in SPLITS] + [f"to_label_{s}.txt" for s in SPLITS] + [
    "segments.csv", "phash_cross_split.csv"]
SPECULAR_FILES = ["frames.csv", "alignment.csv", "params.json"]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def frame_name(key: str, offset: int) -> str:
    return key if offset == 0 else f"{key}_n{offset:+d}"


def load_chains(path: Path) -> dict[str, dict[int, list[Detection]]]:
    chains: dict[str, dict[int, list[Detection]]] = defaultdict(lambda: defaultdict(list))
    for r in read_csv(path):
        chains[r["frame_id"]][int(r["offset"])].append(Detection(
            r["kind"], float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]),
            float(r["score"]), r["source"]))
    return chains


def margin(det: Detection, step: int) -> float:
    return MOTION_PX * abs(step) + 0.25 * max(det.w, det.h)


def near(a: Detection, b: Detection, m: float) -> bool:
    return a.kind == b.kind and not (a.x2 + m < b.x1 or b.x2 + m < a.x1 or a.y2 + m < b.y1 or b.y2 + m < a.y1)


def chain_extras(chain: dict[int, list[Detection]]) -> dict[int, list[Detection]]:
    """Unmatched boxes of the other frames of a chain, grown by the motion margin."""
    extra: dict[int, list[Detection]] = defaultdict(list)
    for src, boxes in chain.items():
        for det in boxes:
            for dst in OFFSETS:
                if dst == src:
                    continue
                m = margin(det, dst - src)
                if not any(near(det, other, m) for other in chain.get(dst, [])):
                    extra[dst].append(Detection(det.kind, max(0.0, det.x1 - m), max(0.0, det.y1 - m),
                                                min(W, det.x2 + m), min(H, det.y2 + m), det.score, "chain"))
    return extra


def flatten_smap(smap: np.ndarray, boxes: list[Detection], cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Replace S inside each padded box by a bilinear 2x2 average; return map and changed mask."""
    out = smap.astype(np.float32)
    changed = np.zeros(smap.shape, dtype=bool)
    sx, sy = smap.shape[1] / W, smap.shape[0] / H
    for det in boxes:
        x1, y1, x2, y2 = expand_box(det, W, H, cfg)
        x1, y1 = int(np.floor(x1 * sx)), int(np.floor(y1 * sy))
        x2, y2 = int(np.ceil(x2 * sx)), int(np.ceil(y2 * sy))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        tiny = cv2.resize(roi, (2, 2), interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.resize(tiny, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        changed[y1:y2, x1:x2] = True
    result = np.clip(np.rint(out), 0, 65535).astype(np.uint16)
    return result, changed & (result != smap)


def fill_card(template: str, fields: dict) -> str:
    for key, value in fields.items():
        template = template.replace("{{" + key + "}}", str(value))
    if "{{" in template:
        start = template.index("{{")
        raise ValueError(f"Unfilled card field near: {template[start:start + 40]!r}")
    return template


def export(data: Path, out: Path, cfg: Config) -> dict:
    keyframes = read_csv(data / "keyframes.csv")
    ok = [r["frame_id"] for r in keyframes if r["status"] == "ok"]
    sources = read_csv(data / "labels" / "label_source.csv")
    labelled = {r["frame_id"] for r in sources}
    chains = load_chains(data / "raw" / "anonymize_boxes.csv")

    stats = defaultdict(int)
    extra_log = []
    for key in ok:
        chain = chains.get(key, {})
        extras = chain_extras(chain)
        road = road_s = None
        if key in labelled:
            mask = cv2.imread(str(data / "labels" / f"{key}.png"), cv2.IMREAD_UNCHANGED)
            road = np.isin(mask, ROAD)
            road_s = cv2.resize(road.astype(np.uint8), (S_W, S_H), interpolation=cv2.INTER_NEAREST) > 0
            stats["road_px"] += int(road.sum())
            stats["s_road_px"] += int(road_s.sum())
        for offset in OFFSETS:
            name = frame_name(key, offset)
            src, dst = data / "frames" / f"{name}.jpg", out / "frames" / f"{name}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            boxes = extras.get(offset, [])
            if not boxes:
                shutil.copyfile(src, dst)
                continue
            image = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (H, W):
                raise ValueError(f"{src}: missing or not {W}x{H}")
            blurred = blur_regions(image, boxes, cfg)
            write_jpeg_atomic(dst, blurred, cfg.jpeg_quality)
            stats["key_frames_blurred" if offset == 0 else "neighbour_frames_blurred"] += 1
            stats["extra_regions"] += len(boxes)
            extra_log += [dict(frame=name, kind=b.kind, box=[round(v) for v in (b.x1, b.y1, b.x2, b.y2)])
                          for b in boxes]
            if offset == 0 and road is not None:
                stats["road_px_changed"] += int((np.any(blurred != image, axis=2) & road).sum())

        s_boxes = list(chain.get(0, [])) + list(extras.get(0, []))
        for folder in ("specular", "specular_noalign"):
            src, dst = data / folder / f"{key}_S.png", out / folder / f"{key}_S.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not s_boxes:
                shutil.copyfile(src, dst)
                continue
            smap = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
            if smap is None or smap.dtype != np.uint16 or smap.shape != (S_H, S_W):
                raise ValueError(f"{src}: expected a {S_W}x{S_H} 16-bit map")
            flat, changed = flatten_smap(smap, s_boxes, cfg)
            if not cv2.imwrite(str(dst), flat):
                raise OSError(dst)
            stats[f"{folder}_maps_changed"] += 1
            stats[f"{folder}_px_changed"] += int(changed.sum())
            if road_s is not None and folder == "specular":
                stats["s_road_px_changed"] += int((changed & road_s).sum())
        stats["key_frames"] += 1

    (out / "labels").mkdir(parents=True, exist_ok=True)
    for key in sorted(labelled):
        shutil.copyfile(data / "labels" / f"{key}.png", out / "labels" / f"{key}.png")
    for split in SPLITS:
        for path in sorted((data / "labels" / "json" / split).glob("*.json")):
            label = json.loads(path.read_text(encoding="utf-8"))
            if label.get("imageData"):
                raise ValueError(f"{path}: embedded image data")
            label["imagePath"] = f"../../../frames/{path.stem}.jpg"
            target = out / "labels" / "json" / split / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(label, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            stats["label_json"] += 1
    write_csv(out / "labels" / "label_source.csv", sources, SOURCE_COLUMNS)

    write_csv(out / "keyframes.csv", keyframes, list(keyframes[0].keys()))
    write_csv(out / "walks.csv", read_csv(data / "walks.csv"), WALK_COLUMNS)
    write_csv(out / "videos.csv", read_csv(data / "raw" / "videos.csv"), VIDEO_COLUMNS)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    for name in SPLIT_FILES:
        shutil.copyfile(data / "splits" / name, out / "splits" / name)
    for name in SPECULAR_FILES:
        shutil.copyfile(data / "specular" / name, out / "specular" / name)

    stats["masks"] = len(labelled)
    stats["frames"] = sum(1 for _ in (out / "frames").glob("*.jpg"))
    return dict(stats=dict(stats), extra_regions=extra_log)


def card_fields(repo_id: str, stats: dict) -> dict:
    road = stats.get("road_px", 0)
    s_road = stats.get("s_road_px", 0)
    return {
        "repo_id": repo_id,
        "extra_key_frames": stats.get("key_frames_blurred", 0),
        "extra_neighbour_frames": stats.get("neighbour_frames_blurred", 0),
        "road_changed_pct": f"{100 * stats.get('road_px_changed', 0) / road:.3f}" if road else "0",
        "s_maps_changed": stats.get("specular_maps_changed", 0),
        "s_road_changed_pct": f"{100 * stats.get('s_road_px_changed', 0) / s_road:.3f}" if s_road else "0",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-id", required=True, help="USER/slippery-sidewalk-segmentation on the Hub")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, help=f"default: <data>/hf/{NAME}")
    ap.add_argument("--card-only", action="store_true", help="rewrite README.md from the last export")
    ap.add_argument("--overwrite", action="store_true", help="delete an earlier export first")
    args = ap.parse_args()
    out = args.out or args.data / "hf" / NAME
    report_path = out.parent / "export_report.json"
    cfg = Config()

    if args.card_only:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        if out.exists():
            if not args.overwrite:
                print(f"{out} exists; pass --overwrite to rebuild it", file=sys.stderr)
                return 1
            shutil.rmtree(out)
        out.mkdir(parents=True)
        report = export(args.data, out, cfg)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    card = fill_card(CARD.read_text(encoding="utf-8"), card_fields(args.repo_id, report["stats"]))
    (out / "README.md").write_text(card, encoding="utf-8")
    print(json.dumps(report["stats"], indent=1))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
