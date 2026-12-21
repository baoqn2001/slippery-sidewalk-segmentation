"""Class shares along one whole video for one or more trained checkpoints.

From code/, after the runs have been scored on test:
    python -m eval.route ../../experiments/runs/<run> [<run> ...] --video V04 --step 0.5

The video is decoded once, in order. Every `step` seconds a key frame and its neighbours
(OFFSETS of the S module, as in data_prep/process_walks.py) go through the same JPEG round trip,
resize and S computation as the keyframes used for training; S is computed once per variant and
shared by all checkpoints of that variant. Only class shares leave this script: the original video
is private and not anonymised, so no image is written.

Output: experiments/runs/<YYYYMMDD-HHMM>_route_<video>/ with config.yaml, route.csv (one row per
sampled frame and checkpoint), keyframes.csv (labelled keyframes of the video: label shares and the
shares of the masks saved by `python -m eval --save-masks`), metrics.json and notes.md.
"""

import argparse
import csv
import json
import time
from collections import deque
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch
import yaml

from train.data import CLASSES, IGNORE, MEAN, STD, VARIANTS, index_csv, read_image
from train.models import build_model
from train.runs import MSK, ROOT, choose_device, load_s_params, machine, note, outside_repo, split_hash, write_metrics
from .evaluate import predict, synchronize

ROAD = (1, 2, 3, 4)  # every class except background
SIZE = (576, 1024)  # model input size of a 1920 x 1080 frame with long side 1024 (H, W)


def shares(mask: np.ndarray) -> dict:
    """Road share of the valid pixels and each road class as a share of the road."""
    counts = np.bincount(mask[mask != IGNORE].ravel(), minlength=len(CLASSES))[:len(CLASSES)]
    road = int(counts[list(ROAD)].sum())
    out = {"road": road / max(int(counts.sum()), 1)}
    out.update({CLASSES[c]: (int(counts[c]) / road if road else 0.0) for c in ROAD})
    return out


def jpeg(bgr: np.ndarray) -> np.ndarray:
    # Keyframes and neighbours were stored as JPEG quality 95 before training.
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def rgb_input(bgr: np.ndarray) -> np.ndarray:
    """Same as train.data.to_input for evaluation, without a mask."""
    rgb = cv2.resize(bgr, SIZE[::-1], interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
    return (rgb - MEAN) / STD


def load_runs(paths: list[Path], root: Path) -> list[dict]:
    runs = []
    for path in paths:
        outside_repo(path)
        cfg = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        if metrics.get("status") != "complete" or "test" not in metrics:
            raise ValueError(f"{path.name}: expected a complete run already scored on test")
        if split_hash(root) != cfg["split_sha256"]:
            raise ValueError(f"{path.name}: split metadata or label sources changed since training")
        if cfg.get("s_params") and cfg["s_params"] != load_s_params(root):
            raise ValueError(f"{path.name}: S parameters changed since training")
        if cfg["long_side"] != SIZE[1]:
            raise ValueError(f"{path.name}: long side {cfg['long_side']} differs from {SIZE[1]}")
        runs.append(dict(path=path, name=path.name, model=cfg["model"], variant=cfg["variant"], seed=cfg["seed"],
                         best_epoch=metrics["best_epoch"], s_params=cfg.get("s_params")))
    if len({r["name"] for r in runs}) != len(runs):
        raise ValueError("A run is given twice")
    return runs


def keyframe_rows(root: Path, video: str, runs: list[dict]) -> list[dict]:
    """Shares of the labelled keyframes of this video, from labels and from the saved test masks."""
    meta = index_csv(root / "keyframes.csv")
    rows = []
    for frame_id, r in sorted(meta.items(), key=lambda kv: float(kv[1]["t_s"])):
        label = root / "labels" / f"{frame_id}.png"
        if r["video_id"] != video or r["to_label"] != "1" or not label.is_file():
            continue
        sources = [("label", label)] + [(run["name"], run["path"] / "predictions" / f"{frame_id}.png") for run in runs]
        for source, png in sources:
            if png.is_file():
                rows.append(dict(frame_id=frame_id, t_s=float(r["t_s"]), time_of_day=r["time_of_day"],
                                 source=source, **shares(read_image(png))))
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--video", required=True)
    parser.add_argument("--step", type=float, default=0.5, help="seconds between sampled frames")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "experiments/runs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--limit", type=int, help="stop after this many sampled frames (smoke test)")
    args = parser.parse_args()
    root = args.data_root.resolve()
    runs = load_runs([p.resolve() for p in args.runs], root)
    video = index_csv(root / "raw/videos.csv", "video_id")[args.video]
    fps = float(video["fps"])
    offsets = None
    if any(VARIANTS[r["variant"]] for r in runs):
        from specular import smap
        offsets = smap.OFFSETS
        params = {r["variant"]: smap.Params(**{p.name: r["s_params"][p.name] for p in fields(smap.Params)})
                  for r in runs if r["s_params"]}
    reach = max(abs(o) for o in offsets) if offsets else 0
    every = round(args.step * fps)
    # Phone videos report e.g. 29.999 fps; allow a millisecond of drift per step.
    if every < 1 or abs(every / fps - args.step) > 1e-3:
        raise ValueError(f"--step must be a whole number of frames at {fps} fps")

    device = choose_device(args.device)
    cv2.setNumThreads(1)
    for run in runs:
        model = build_model(run["model"], run["variant"])
        model.load_state_dict(torch.load(run["path"] / "best.pt", map_location="cpu", weights_only=True))
        run["net"] = model.to(device).eval()

    walk = index_csv(root / "walks.csv", "walk_id")[video["walk_id"]]
    stamp = datetime.now(MSK).strftime("%Y%m%d-%H%M")
    out = args.runs_root.resolve() / f"{stamp}_route_{args.video}"
    outside_repo(out)
    out.mkdir(parents=True, exist_ok=False)
    config = dict(video=args.video, walk=video["walk_id"], split=walk["split"], time_of_day=walk["time_of_day"],
                  duration_s=float(video["duration_s"]), fps=fps, step_s=args.step, offsets=list(offsets or []),
                  input_size=list(SIZE), limit=args.limit, data_root=str(root), split_sha256=split_hash(root),
                  sources=[{k: r[k] for k in ("name", "model", "variant", "seed", "best_epoch")} for r in runs],
                  machine=machine(device))
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    metrics = {"status": "running"}
    write_metrics(out, metrics)
    note(out, f"Started {out.name}: {len(runs)} checkpoints on {args.video}, every {args.step} s. {config['machine']}")
    print(out, flush=True)

    rows, s_ms, model_ms = [], {}, {r["name"]: [] for r in runs}
    cap = cv2.VideoCapture(str(root / video["path"]))  # applies the rotation tag, as in process_walks.py
    if not cap.isOpened():
        raise ValueError(f"OpenCV cannot open {video['path']}")
    window: deque = deque(maxlen=2 * reach + 1)
    index, done, started = -1, 0, time.perf_counter()
    try:
        while cap.grab():
            index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {index}")
            window.append((index, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, frame))
            key = index - reach
            if key < reach or key % every or len(window) < window.maxlen:
                continue
            by_index = {i: (t, f) for i, t, f in window}
            t_key, key_bgr = by_index[key]
            key_bgr = jpeg(key_bgr)
            base = rgb_input(key_bgr)
            inputs = {"rgb": base}
            if offsets:
                key_l = smap.luma(key_bgr)
                others = [smap.luma(jpeg(by_index[key + o][1])) for o in offsets]
                for variant in {r["variant"] for r in runs if VARIANTS[r["variant"]]}:
                    start = time.perf_counter()
                    S = smap.specular_map(key_l, others, params[variant], aligned=variant == "rgb_s").S
                    s_ms.setdefault(variant, []).append(1000 * (time.perf_counter() - start))
                    S = np.round(S * 65535) / 65535  # the PNG quantisation used for training
                    inputs[variant] = np.dstack((base, S.astype(np.float32)))
            for run in runs:
                x = torch.from_numpy(np.ascontiguousarray(inputs[run["variant"]].transpose(2, 0, 1))).unsqueeze(0)
                x = x.to(device)
                synchronize(device)
                start = time.perf_counter()
                pred = predict(run["net"], x, SIZE)
                synchronize(device)
                model_ms[run["name"]].append(1000 * (time.perf_counter() - start))
                rows.append(dict(t_s=round(t_key, 3), frame_index=key, run=run["name"], model=run["model"],
                                 variant=run["variant"], seed=run["seed"], **shares(pred.cpu().numpy())))
            done += 1
            if done % 20 == 0:
                print(f"{done} frames, t = {t_key:.1f} s, {time.perf_counter() - started:.0f} s elapsed", flush=True)
            if args.limit and done >= args.limit:
                break
    except BaseException as exc:
        metrics["status"] = "failed"
        note(out, f"Run failed. {type(exc).__name__} {exc}")
        write_metrics(out, metrics)
        raise
    finally:
        cap.release()

    columns = ["t_s", "frame_index", "run", "model", "variant", "seed", "road", *(CLASSES[c] for c in ROAD)]
    write_rows(out / "route.csv", columns, rows)
    keys = keyframe_rows(root, args.video, runs)
    write_rows(out / "keyframes.csv", ["frame_id", "t_s", "time_of_day", "source", "road",
                                       *(CLASSES[c] for c in ROAD)], keys)
    metrics.update(status="complete", frames=done, frames_decoded=index + 1, seconds=round(time.perf_counter() - started, 1),
                   s_ms={v: median(t) for v, t in s_ms.items()}, model_ms={k: median(t) for k, t in model_ms.items()},
                   check=consistency(rows, keys, runs, fps))
    write_metrics(out, metrics)
    note(out, f"Completed: {done} frames, {metrics['seconds']} s.")
    print(json.dumps(metrics["check"], indent=2))


def write_rows(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) and k != "t_s" else v for k, v in row.items()})


def consistency(rows: list[dict], keys: list[dict], runs: list[dict], fps: float) -> dict:
    """Route shares at the labelled keyframes against the saved test masks of the same checkpoint."""
    out = {}
    for run in runs:
        route = {r["t_s"]: r for r in rows if r["run"] == run["name"]}
        pairs = []
        for k in keys:
            if k["source"] != run["name"]:
                continue
            near = min(route, key=lambda t: abs(t - k["t_s"]), default=None)
            if near is not None and abs(near - k["t_s"]) <= 1 / fps:
                pairs.append((route[near], k))
        diff = {c: [abs(a[c] - b[c]) for a, b in pairs] for c in ("glossy", "slush", "snow", "bare")}
        out[run["name"]] = dict(keyframes=len(pairs), **{f"max_abs_diff_{c}": (max(v) if v else None) for c, v in diff.items()})
    return out


if __name__ == "__main__":
    main()
