"""Compute the specular map S for every accepted key frame.

From code/, with the misis-cv environment active:
    python specular/compute_smaps.py                  # all frames, both variants
    python specular/compute_smaps.py --reuse-alignment --alpha 4   # new alpha, same homographies
    python specular/compute_smaps.py --benchmark 30   # ms per frame, writes nothing

Reads data/keyframes.csv (status = ok) and data/raw/frames/<frame_id>[_n-6|_n-3|_n+3|_n+6].jpg.
Writes
  data/specular/<frame_id>_S.png           S, 16-bit grey, 1024 x 576, value / 65535 in [0, 1]
  data/specular_noalign/<frame_id>_S.png   ablation: the same formula with H = I
  data/specular/alignment.csv              one row per neighbour: method, inliers, H (neighbour -> key)
  data/specular/frames.csv                 one row per key frame: status, percentiles of raw S
  data/specular/params.json                parameters of the run
  data/specular/report.md                  failure rate and alignment error per video and time of day
A frame with fewer than two aligned neighbours gets S = 0 and status `failed`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

import smap

MSK = ZoneInfo("Europe/Moscow")
H_COLUMNS = [f"h{r}{c}" for r in range(3) for c in range(3)]
ALIGN_COLUMNS = ["frame_id", "offset", "method", "matches", "inliers", "coverage", "ecc", "sift_reject",
                 "agreement", "shift_px", "residual_px", *H_COLUMNS]
FRAME_COLUMNS = ["frame_id", "video_id", "split", "time_of_day", "status", "n_aligned", "s_p01", "s_p99",
                 "noalign_p01", "noalign_p99"]


def load(frames: Path, frame_id: str) -> tuple[np.ndarray, list[np.ndarray]]:
    names = [f"{frame_id}.jpg", *(f"{frame_id}_n{j:+d}.jpg" for j in smap.OFFSETS)]
    pictures = []
    for name in names:
        picture = cv2.imread(str(frames / name))
        if picture is None:
            raise FileNotFoundError(frames / name)
        pictures.append(smap.luma(picture))
    return pictures[0], pictures[1:]


def write_png(path: Path, S: np.ndarray) -> None:
    ok, data = cv2.imencode(".png", np.round(S * 65535).astype(np.uint16))
    if not ok:
        raise ValueError(f"cannot encode {path}")
    part = path.with_suffix(".part")
    part.write_bytes(data.tobytes())
    os.replace(part, path)            # an interrupted run never leaves half a file


def process(job: tuple) -> tuple[dict, list[dict]]:
    row, frames, out, out_flat, params, known = job
    cv2.setNumThreads(1)              # one core per worker process
    frame_id = row["frame_id"]
    key, others = load(frames, frame_id)
    result = smap.specular_map(key, others, params, alignments=known)
    flat = smap.specular_map(key, others, params, aligned=False)
    write_png(out / f"{frame_id}_S.png", result.S)
    write_png(out_flat / f"{frame_id}_S.png", flat.S)
    lines = []
    for j, other, a in zip(smap.OFFSETS, others, result.alignments):
        line = {"frame_id": frame_id, "offset": j, "method": a.method, "matches": a.matches, "inliers": a.inliers,
                "coverage": f"{a.coverage:.3f}", "ecc": f"{a.ecc:.4f}", "sift_reject": a.reason,
                "agreement": f"{a.agreement:.3f}", "residual_px": f"{a.residual:.3f}",
                "shift_px": f"{smap.agreement(key, other, np.eye(3), params)[1]:.3f}"}
        if a.H is not None:
            line.update({name: repr(float(v)) for name, v in zip(H_COLUMNS, a.H.reshape(-1))})
        lines.append(line)
    n = sum(a.H is not None for a in result.alignments)
    status = "failed" if not result.ok else "ok" if n == len(smap.OFFSETS) else "partial"
    summary = {**{k: row[k] for k in ("frame_id", "video_id", "split", "time_of_day")}, "status": status,
               "n_aligned": n, "s_p01": f"{result.p01:.6f}", "s_p99": f"{result.p99:.6f}",
               "noalign_p01": f"{flat.p01:.6f}", "noalign_p99": f"{flat.p99:.6f}"}
    return summary, lines


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    part = path.with_suffix(".part")
    with part.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, columns, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(part, path)


def read_alignment(path: Path) -> dict[str, list[smap.Alignment]]:
    found: dict[str, dict[int, smap.Alignment]] = defaultdict(dict)
    for r in read_csv(path):
        H = np.array([float(r[c]) for c in H_COLUMNS]).reshape(3, 3) if r["h00"] else None
        found[r["frame_id"]][int(r["offset"])] = smap.Alignment(
            r["method"], H, int(r["matches"]), int(r["inliers"]), float(r["coverage"]), float(r["ecc"]), r["sift_reject"],
            float(r["agreement"]), float(r["residual_px"]))
    return {f: [by[j] for j in smap.OFFSETS] for f, by in found.items() if len(by) == len(smap.OFFSETS)}


# ---------------------------------------------------------------- report

def report(summaries: list[dict], lines: list[dict], params: smap.Params, seconds: float) -> str:
    by_frame = {s["frame_id"]: s for s in summaries}

    def table(title: str, key) -> list[str]:
        groups = defaultdict(lambda: ([], []))
        for s in summaries:
            groups[key(s)][0].append(s)
        for a in lines:
            groups[key(by_frame[a["frame_id"]])][1].append(a)
        out = [f"## {title}", "",
               "| Group | Frames | Failed (S = 0) | Neighbours missing | SIFT pairs | ECC pairs | Failed pairs "
               "| Inliers (median) | Shift before, px | Shift after, px | Points within 1.5 px |", "|---" * 11 + "|"]
        for name in sorted(groups):
            frames, pairs = groups[name]
            before = np.array([float(a["shift_px"]) for a in pairs])
            used = [a for a in pairs if a["method"] != "fail"]
            after = np.array([float(a["residual_px"]) for a in used])
            agree = [float(a["agreement"]) for a in used]
            seen = after[np.isfinite(after)]
            count = lambda m: sum(a["method"] == m for a in pairs)
            out.append(f"| {name} | {len(frames)} | {sum(f['status'] == 'failed' for f in frames)} "
                       f"| {sum(f['status'] == 'partial' for f in frames)} | {count('sift')} | {count('ecc')} | {count('fail')} "
                       f"| {np.median([a['inliers'] for a in pairs]):.0f} "
                       f"| {np.nanmedian(before) if np.isfinite(before).any() else float('nan'):.1f} "
                       f"| {np.median(seen) if len(seen) else float('nan'):.2f} "
                       f"| {f'{100 * np.median(agree):.0f}%' if agree else '—'} |")
        return [*out, ""]

    total, failed = len(summaries), [s["frame_id"] for s in summaries if s["status"] == "failed"]
    text = ["# Specular maps: alignment report", "",
            f"Written by `code/specular/compute_smaps.py`, {datetime.now(MSK):%Y-%m-%d %H:%M}, {seconds:.0f} s.", "",
            f"- Frames: {total}; failed (fewer than {params.min_neighbours} aligned neighbours, S = 0): "
            f"{len(failed)} ({100 * len(failed) / max(total, 1):.1f}%).",
            f"- Parameters: `{json.dumps(asdict(params))}`",
            "- Shift: median displacement left on the ground, measured by Lucas-Kanade tracking (independent of the SIFT "
            f"points) at {smap.WIDTH}x{smap.HEIGHT}. Points: median share of tracked points within {params.agree_px} px. "
            f"Pairs with a share below {params.min_agreement:.0%} are dropped; the last two columns count only the pairs in use.", ""]
    text += table("All", lambda s: "all") + table("By split", lambda s: s["split"])
    text += table("By time of day", lambda s: s["time_of_day"]) + table("By video", lambda s: s["video_id"])
    if failed:
        text += ["## Failed frames", "", ", ".join(failed), ""]
    return "\n".join(text)


def benchmark(rows: list[dict], frames: Path, params: smap.Params, n: int) -> None:
    """Wall time of S per key frame, pictures already decoded, one process."""
    picks = [rows[i] for i in np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)]
    times = defaultdict(list)
    smap.specular_map(*load(frames, picks[0]["frame_id"]), params)        # warm-up
    for row in picks:
        key, others = load(frames, row["frame_id"])
        t0 = time.perf_counter()
        alignments = smap.align(key, others, params)
        t1 = time.perf_counter()
        smap.specular_map(key, others, params, alignments=alignments)
        t2 = time.perf_counter()
        times["align"].append(t1 - t0)
        times["map"].append(t2 - t1)
        times["total"].append(t2 - t0)
    print(f"{len(picks)} frames, {cv2.getNumThreads()} OpenCV threads")
    for name, values in times.items():
        ms = 1000 * np.array(values)
        print(f"  {name:5s} median {np.median(ms):7.1f} ms, p90 {np.percentile(ms, 90):7.1f} ms")


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    default = smap.Params()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=root / "data")
    ap.add_argument("--out", type=Path, help="default: <data>/specular; the maps with H = I go to <out>_noalign")
    ap.add_argument("--alpha", type=float, default=default.alpha)
    ap.add_argument("--eps", type=float, default=default.eps)
    ap.add_argument("--split", choices=("train", "val", "test"))
    ap.add_argument("--only", nargs="+", metavar="FRAME_ID")
    ap.add_argument("--reuse-alignment", action="store_true", help="take the homographies from an existing alignment.csv")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    ap.add_argument("--benchmark", type=int, metavar="N", help="only measure the speed on N frames, write nothing")
    args = ap.parse_args()

    params = replace(default, alpha=args.alpha, eps=args.eps)
    frames = args.data / "raw" / "frames"
    rows = [r for r in read_csv(args.data / "keyframes.csv") if r["status"] == "ok"
            and (not args.split or r["split"] == args.split) and (not args.only or r["frame_id"] in args.only)]
    if not rows:
        print("no matching frames", file=sys.stderr)
        return 1
    if args.benchmark:
        benchmark(rows, frames, params, args.benchmark)
        return 0
    out = args.out or args.data / "specular"
    if (args.split or args.only) and not args.out:
        print("a partial run needs --out, so that the results of a full run are not overwritten", file=sys.stderr)
        return 2
    out_flat = out.with_name(out.name + "_noalign")
    known = read_alignment(out / "alignment.csv") if args.reuse_alignment else {}
    for folder in (out, out_flat):
        folder.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    jobs = [(r, frames, out, out_flat, params, known.get(r["frame_id"])) for r in rows]
    summaries, lines = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (summary, detail) in enumerate(pool.map(process, jobs), 1):
            summaries.append(summary)
            lines += detail
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", file=sys.stderr, flush=True)
    seconds = time.perf_counter() - start
    write_csv(out / "alignment.csv", ALIGN_COLUMNS, lines)
    write_csv(out / "frames.csv", FRAME_COLUMNS, summaries)
    (out / "params.json").write_text(json.dumps(
        {**asdict(params), "width": smap.WIDTH, "height": smap.HEIGHT, "ground_from": smap.GROUND_FROM,
         "offsets": smap.OFFSETS, "opencv": cv2.__version__}, indent=2) + "\n", encoding="utf-8")
    text = report(summaries, lines, params, seconds)
    (out / "report.md").write_text(text, encoding="utf-8")
    print("\n".join(text.split("\n")[:18]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
