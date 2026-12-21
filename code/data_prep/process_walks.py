"""Turn phone videos into keyframes, neighbour frames and splits.

From code/, with the misis-cv environment active:
    python data_prep/process_walks.py --dry-run
    python data_prep/process_walks.py --set-split W01=val W02=train W03=test
    python data_prep/process_walks.py --only V02 --redo

Input: original phone videos copied unchanged to data/raw/walks/YYYY-MM-DD/.
data/ is the folder next to the repository unless --data-root is given.
Steps:
  1. Read metadata with ffprobe (start time, GPS, fps, size, rotation, HDR) into
     data/raw/videos.csv. New files get the next id Vxx. A video joins an
     existing group Wxx when it is at most 10 min from one of its videos or
     starts at most 300 m from where one of them started; otherwise it opens a
     new group. Group ids never change.
  2. Every group takes one split (train, val or test), stored in the split
     column of data/walks.csv and set with --set-split. Videos are cut into
     60 s segments (a tail shorter than 20 s joins the previous one); all
     segments of a group share its split, so no buffer is needed.
  3. Candidate keyframes every 3 s, the first 1.5 s into a segment. Each needs
     neighbours at -0.2, -0.1, +0.1 and +0.2 s (n-6, n-3, n+3, n+6 at 30 fps).
  4. Decode each new video once, in order. Candidates are rejected as edge (a
     neighbour falls outside the video), timing (no decoded frame close enough
     to the wanted time), dark, static (the camera hardly moves), blur or
     duplicate (perceptual hash close to the previous kept frame).
  5. Accepted keyframes and their neighbours go to data/raw/frames/ as JPEG.
     These images are private; anonymize.py blurs faces and plates.
  6. Write data/keyframes.csv, data/walks.csv, data/splits/ and
     data/process_report.md.
Reruns skip processed videos and never overwrite images. Requires ffprobe.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import imagehash
import numpy as np
from PIL import Image

MSK = ZoneInfo("Europe/Moscow")
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".3gp"}
MOSCOW = (55.7558, 37.6173)    # sun position fallback for videos without GPS
MAX_ALTITUDE_M = 400.0         # Moscow ground is 120-260 m; higher fixes come from GPS interference
SEGMENT_S = 60.0               # changing it renames every segment
MIN_TAIL_S = 20.0
MIN_VIDEO_S = 55.0             # shorter videos give few usable keyframes
FIRST_S = 1.5
OFFSETS = (-6, -3, 3, 6)       # neighbour offsets in frames at the 30 fps reference rate
REF_FPS = 30
REACH_S = 0.25                 # farthest neighbour (0.2 s) plus timing tolerance
WINDOW_S = 0.35                # decoded frames kept around a candidate
KEY_TOLERANCE_S = 0.1
GROUND_FROM = 0.4              # ground region: bottom 60 % of the frame
SPLITS = ("train", "val", "test")

VIDEO_COLUMNS = ["video_id", "walk_id", "path", "created_msk", "duration_s", "fps", "width", "height",
                 "rotation", "hdr", "lat", "lon", "processed", "warnings"]
WALK_AUTO = ["walk_id", "split", "date", "time_start", "time_end", "time_of_day", "n_videos", "duration_min"]
WALK_MANUAL = ["area", "weather", "temp_c", "notes"]
KEY_COLUMNS = ["frame_id", "video_id", "walk_id", "segment_id", "t_s", "time_msk", "time_of_day", "split",
               "status", "luma", "sharpness", "motion_px", "phash", "xsplit_dup", "to_label"]
SEGMENT_COLUMNS = ["segment_id", "walk_id", "video_id", "start_s", "end_s", "walk_pos", "split"]


# ---------------------------------------------------------------- data model

@dataclass
class Video:
    video_id: str
    walk_id: str
    path: str                  # relative to the data root, POSIX separators
    created: datetime          # timezone-aware start of recording
    duration: float
    fps: float
    width: int
    height: int
    rotation: int
    hdr: str
    lat: float | None
    lon: float | None
    processed: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def end(self) -> datetime:
        return self.created + timedelta(seconds=self.duration)


@dataclass
class Segment:
    segment_id: str
    video: Video
    start: float
    end: float
    walk_pos: int
    split: str


@dataclass
class Candidate:
    frame_id: str
    segment: Segment
    t: float
    status: str = ""           # empty until decided
    luma: float = math.nan
    sharpness: float = math.nan
    motion: float = math.nan
    phash: str = ""
    files: list[Path] = field(default_factory=list)


# ---------------------------------------------------------------- metadata

def _parse_time(value: str) -> datetime | None:
    value = value.strip().replace("Z", "+00:00")
    if len(value) > 5 and value[-5] in "+-" and value[-4:].isdigit():
        value = f"{value[:-2]}:{value[-2:]}"  # "+0300" -> "+03:00"
    try:
        when = datetime.fromisoformat(value)
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _parse_iso6709(value: str) -> tuple[float, float, float | None] | None:
    """Latitude, longitude and altitude (None if absent) from "+55.7558+037.6173+150.000/"."""
    match = re.match(r"\s*([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?", value or "")
    if not match:
        return None
    lat, lon = float(match.group(1)), float(match.group(2))
    altitude = float(match.group(3)) if match.group(3) else None
    return None if lat == 0 and lon == 0 else (lat, lon, altitude)


def _fraction(value: str) -> float:
    try:
        num, den = value.split("/")
        return float(num) / float(den) if float(den) else 0.0
    except (ValueError, AttributeError):
        return 0.0


def probe(path: Path, rel: str) -> Video:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    info = json.loads(out)
    fmt_tags = {k.lower(): v for k, v in info.get("format", {}).get("tags", {}).items()}
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError("no video stream")
    v_tags = {k.lower(): v for k, v in video.get("tags", {}).items()}
    warnings = []

    created = None
    for key, tags in (("com.apple.quicktime.creationdate", fmt_tags),
                      ("creation_time", fmt_tags), ("creation_time", v_tags)):
        if key in tags and (created := _parse_time(tags[key])):
            break
    if created is None:
        created = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        warnings.append("no recording time in the metadata, using the file modification time")

    gps = None
    for key in ("com.apple.quicktime.location.iso6709", "location", "location-eng"):
        if key in fmt_tags and (gps := _parse_iso6709(fmt_tags[key])):
            break
    if gps and gps[2] is not None and gps[2] > MAX_ALTITUDE_M:
        warnings.append(f"GPS interference (altitude {gps[2]:.0f} m, position {gps[0]:.4f}, {gps[1]:.4f}): "
                        "position dropped, grouped by time only")
        gps = None

    rotation = 0
    for side in video.get("side_data_list", []):
        if "rotation" in side:
            rotation = int(round(float(side["rotation"])))
    if "rotate" in v_tags:
        rotation = int(v_tags["rotate"])

    hdr = {"arib-std-b67": "HLG", "smpte2084": "PQ"}.get(video.get("color_transfer", ""), "no")
    if any("DOVI" in side.get("side_data_type", "") for side in video.get("side_data_list", [])) \
            or video.get("codec_tag_string", "") in {"dvh1", "dvhe"}:
        hdr = "DolbyVision"

    fps = _fraction(video.get("avg_frame_rate", "")) or _fraction(video.get("r_frame_rate", ""))
    duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0.0)
    clip = Video(
        video_id="", walk_id="", path=rel, created=created, duration=duration, fps=fps,
        width=int(video.get("width", 0)), height=int(video.get("height", 0)), rotation=rotation, hdr=hdr,
        lat=gps[0] if gps else None, lon=gps[1] if gps else None, warnings=warnings,
    )
    check_settings(clip)
    return clip


def check_settings(v: Video) -> None:
    """Warn when a recording differs from the intended settings: 1920x1080, 30 fps, landscape."""
    if not 29.0 <= v.fps <= 31.0 and not 59.0 <= v.fps <= 61.0:
        v.warnings.append(f"fps {v.fps:.2f} (expected 30, possibly Auto FPS)")
    if (max(v.width, v.height), min(v.width, v.height)) != (1920, 1080):
        v.warnings.append(f"resolution {v.width}x{v.height} (expected 1920x1080)")
    if (v.height > v.width) != (abs(v.rotation) % 180 == 90):
        v.warnings.append("portrait orientation (expected landscape)")
    # HDR (Dolby Vision / HLG) is accepted: the HLG base layer decodes to natural 8-bit frames.
    if v.duration < MIN_VIDEO_S:
        v.warnings.append(f"short video, {v.duration:.0f} s (at least 1 min is better)")
    if v.lat is None:
        v.warnings.append("no GPS position (central Moscow is used for the time of day)")


# ---------------------------------------------------------------- sun position

def solar_elevation_deg(when: datetime, lat: float, lon: float) -> float:
    """NOAA approximation, error well under one degree."""
    t = when.astimezone(timezone.utc)
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    hour_angle = math.radians((hour * 60 + eqtime + 4 * lon) / 4 - 180)
    lat_r = math.radians(lat)
    cos_zenith = math.sin(lat_r) * math.sin(decl) + math.cos(lat_r) * math.cos(decl) * math.cos(hour_angle)
    return 90 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))


def time_of_day(v: Video, t: float) -> str:
    lat, lon = (v.lat, v.lon) if v.lat is not None else MOSCOW
    elevation = solar_elevation_deg(v.created + timedelta(seconds=t), lat, lon)
    return "day" if elevation > 0 else "evening" if elevation < -6 else "twilight"


# ---------------------------------------------------------------- csv helpers

def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def fmt(value: float, digits: int = 2) -> str:
    return "" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def to_float(text: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


# ---------------------------------------------------------------- registration

def load_videos(raw: Path) -> list[Video]:
    videos = []
    for row in read_csv(raw / "videos.csv"):
        created = _parse_time(row["created_msk"])
        if created is None:
            raise ValueError(f"videos.csv: invalid time for {row['video_id']}")
        videos.append(Video(
            video_id=row["video_id"], walk_id=row["walk_id"], path=row["path"], created=created,
            duration=float(row["duration_s"]), fps=float(row["fps"]), width=int(row["width"]),
            height=int(row["height"]), rotation=int(row["rotation"]), hdr=row["hdr"],
            lat=float(row["lat"]) if row["lat"] else None, lon=float(row["lon"]) if row["lon"] else None,
            processed=row["processed"] == "yes", warnings=[w for w in row["warnings"].split(" | ") if w],
        ))
    return videos


def register(data_root: Path, known: list[Video], walks_dir: Path, gap_min: float,
             dist_m: float) -> tuple[list[Video], list[str]]:
    """Probe files not yet in videos.csv; give them ids in time order."""
    known_paths = {v.path for v in known}
    new, broken = [], []
    files = sorted(p for p in walks_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))
    for path in files:
        rel = path.relative_to(data_root).as_posix()
        if rel in known_paths:
            continue
        try:
            new.append(probe(path, rel))
        except subprocess.CalledProcessError:
            broken.append(f"{rel}: ffprobe cannot read it (damaged or not a video)")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            broken.append(f"{rel}: {exc}")
    next_id = 1 + max((int(v.video_id[1:]) for v in known), default=0)
    for offset, v in enumerate(sorted(new, key=lambda x: x.created)):
        v.video_id = f"V{next_id + offset:02d}"
    videos = known + new
    assign_walks(videos, gap_min, dist_m)
    return videos, broken


def distance_m(a: Video, b: Video) -> float:
    """Great-circle distance between the start points of two videos; NaN without GPS."""
    if a.lat is None or b.lat is None:
        return math.nan
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dlat, dlon = p2 - p1, math.radians(b.lon - a.lon)
    h = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(min(1.0, h)))


def assign_walks(videos: list[Video], gap_min: float, dist_m: float) -> None:
    """Group videos by time and place; existing group ids never change.

    A new video joins a group when it is at most gap_min from one of its videos
    or starts at most dist_m from where one of them started. If it matches
    groups of different ids, it joins the closest in time and gets a warning,
    because those groups may show the same place.
    """
    ordered = sorted(videos, key=lambda v: v.created)
    next_id = 1 + max((int(v.walk_id[1:]) for v in videos if v.walk_id), default=0)
    for v in ordered:
        if v.walk_id:
            continue
        matches: dict[str, float] = {}
        for other in ordered:
            if other is v or not other.walk_id:
                continue
            gap = max((v.created - other.end).total_seconds(), (other.created - v.end).total_seconds(), 0.0)
            near = distance_m(v, other) <= dist_m  # False when either has no GPS
            if gap <= gap_min * 60 or near:
                matches[other.walk_id] = min(gap, matches.get(other.walk_id, math.inf))
        if matches:
            v.walk_id = min(matches, key=matches.get)
            if len(matches) > 1:
                v.warnings.append(f"close to several groups ({', '.join(sorted(matches))}), put into {v.walk_id}; "
                                  "check that these groups share a split")
        else:
            v.walk_id = f"W{next_id:02d}"
            next_id += 1


# ---------------------------------------------------------------- planning

def segment_bounds(duration: float) -> list[tuple[float, float]]:
    full = int(duration // SEGMENT_S)
    if full == 0:
        return [(0.0, duration)] if duration > 0 else []
    bounds = [(k * SEGMENT_S, (k + 1) * SEGMENT_S) for k in range(full)]
    if duration - full * SEGMENT_S >= MIN_TAIL_S:
        bounds.append((full * SEGMENT_S, duration))
    else:
        bounds[-1] = (bounds[-1][0], duration)
    return bounds


def plan_segments(videos: list[Video], walk_split: dict[str, str]) -> list[Segment]:
    """Segments grouped by walk (group), in recording order; each takes its group's split ('' if unset)."""
    segments = []
    for walk_id in sorted({v.walk_id for v in videos}):
        position = 0
        for v in sorted((v for v in videos if v.walk_id == walk_id), key=lambda x: x.created):
            for k, (start, end) in enumerate(segment_bounds(v.duration)):
                segments.append(Segment(f"{v.video_id}_S{k:03d}", v, start, end, position,
                                        walk_split.get(walk_id, "")))
                position += 1
    return segments


def plan_candidates(segments: list[Segment], step: float) -> list[Candidate]:
    candidates = []
    for seg in segments:
        k, t = 0, seg.start + FIRST_S
        while t < seg.end:
            k += 1
            cand = Candidate(f"{seg.segment_id}_K{k:02d}", seg, round(t, 3))
            if t - REACH_S < 0 or t + REACH_S > seg.video.duration:
                cand.status = "edge"
            candidates.append(cand)
            t += step
    return candidates


def check_split_changes(old_rows: list[dict[str, str]], segments: list[Segment]) -> list[str]:
    old = {row["segment_id"]: row["split"] for row in old_rows}
    return [f"{s.segment_id}: {old[s.segment_id]} -> {s.split}"
            for s in segments if s.segment_id in old and old[s.segment_id] != s.split]


# ---------------------------------------------------------------- image measures

def ground_gray(frame: np.ndarray, width: int) -> np.ndarray:
    ground = frame[int(frame.shape[0] * GROUND_FROM):]
    height = max(1, round(ground.shape[0] * width / ground.shape[1]))
    return cv2.cvtColor(cv2.resize(ground, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def lk_motion(before: np.ndarray, after: np.ndarray) -> float:
    """Median feature displacement on the ground (px at 480 px width); NaN on bare snow."""
    points = cv2.goodFeaturesToTrack(before, maxCorners=300, qualityLevel=0.01, minDistance=6, blockSize=7)
    if points is None or len(points) < 15:
        return math.nan
    moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21), maxLevel=3)
    good = status.reshape(-1) == 1
    if good.sum() < 10:
        return math.nan
    return float(np.median(np.linalg.norm((moved - points).reshape(-1, 2)[good], axis=1)))


def nearest(times: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(times - target)))


# ---------------------------------------------------------------- decoding

def resolve(cand: Candidate, window: deque, tolerance: float, out_dir: Path, args: argparse.Namespace,
            last_time: float | None) -> None:
    """Pick key + neighbours from the decoded window, measure, write JPEGs if accepted."""
    if not window:
        cand.status = "edge" if last_time is not None else "timing"
        return
    times = np.array([t for t, _ in window])
    key = nearest(times, cand.t)
    if abs(times[key] - cand.t) > KEY_TOLERANCE_S:
        cand.status = "timing"
        return
    picks = {0: key}
    for offset in OFFSETS:
        target = times[key] + offset / REF_FPS
        index = nearest(times, target)
        if abs(times[index] - target) >= tolerance or index in picks.values():
            beyond = last_time is not None and target > last_time
            cand.status = "edge" if beyond else "timing"
            return
        picks[offset] = index

    frame = window[key][1]
    small = ground_gray(frame, 480)
    cand.luma = float(np.median(small))
    cand.motion = lk_motion(ground_gray(window[picks[-6]][1], 480), ground_gray(window[picks[6]][1], 480))
    cand.sharpness = float(cv2.Laplacian(ground_gray(frame, 960), cv2.CV_64F).var())
    if cand.luma < args.dark_luma:
        cand.status = "dark"
        return
    if math.isfinite(cand.motion) and cand.motion < args.min_motion:
        cand.status = "static"
        return
    rgb = cv2.cvtColor(cv2.resize(frame, (640, round(640 * frame.shape[0] / frame.shape[1]))), cv2.COLOR_BGR2RGB)
    cand.phash = str(imagehash.phash(Image.fromarray(rgb)))
    for offset, index in picks.items():
        name = f"{cand.frame_id}.jpg" if offset == 0 else f"{cand.frame_id}_n{offset:+d}.jpg"
        ok, buffer = cv2.imencode(".jpg", window[index][1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"cannot encode JPEG {name}")
        target = out_dir / name
        with target.open("xb") as file:  # never overwrite
            cand.files.append(target)
            file.write(buffer.tobytes())
    cand.status = "ok"


def decode_video(v: Video, cands: list[Candidate], data_root: Path, out_dir: Path, args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(str(data_root / v.path))  # applies the rotation tag (CAP_PROP_ORIENTATION_AUTO)
    if not cap.isOpened():
        raise ValueError("OpenCV cannot open the video")
    todo = deque(sorted((c for c in cands if not c.status), key=lambda c: c.t))
    tolerance = min(1 / v.fps if v.fps > 0 else 1 / REF_FPS, 0.05)
    window: deque = deque()
    last, report_at = -1.0, 0.0
    try:
        while todo:
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t <= last:
                raise ValueError(f"timestamps do not increase at {t:.3f} s")
            last = t
            if t >= report_at:
                print(f"  {v.video_id}: {t / 60:5.1f} / {v.duration / 60:.1f} min", file=sys.stderr, flush=True)
                report_at += 300
            while todo and t > todo[0].t + WINDOW_S:
                resolve(todo.popleft(), window, tolerance, out_dir, args, None)
            if not todo:
                break
            low = todo[0].t - WINDOW_S
            while window and window[0][0] < low:
                window.popleft()
            if t >= low:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode the frame at {t:.3f} s")
                window.append((t, frame))
        while todo:  # end of stream
            resolve(todo.popleft(), window, tolerance, out_dir, args, last)
    finally:
        cap.release()


def finish_video(cands: list[Candidate], args: argparse.Namespace) -> None:
    """Blur is relative to the video's own median; duplicates compare with the previous kept frame."""
    kept = sorted((c for c in cands if c.status == "ok"), key=lambda c: c.t)
    if kept:
        limit = args.blur_ratio * float(np.median([c.sharpness for c in kept]))
        for c in kept:
            if c.sharpness < limit:
                c.status = "blur"
    previous = None
    for c in kept:
        if c.status != "ok":
            continue
        current = imagehash.hex_to_hash(c.phash)
        if previous is not None and current - previous <= args.dup_hamming:
            c.status = "duplicate"
        else:
            previous = current
    for c in cands:
        if c.status != "ok":
            for path in c.files:
                path.unlink(missing_ok=True)
            c.files.clear()


# ---------------------------------------------------------------- outputs

def candidate_row(c: Candidate) -> dict[str, str]:
    v = c.segment.video
    return {
        "frame_id": c.frame_id, "video_id": v.video_id, "walk_id": v.walk_id, "segment_id": c.segment.segment_id,
        "t_s": f"{c.t:.3f}", "time_msk": (v.created + timedelta(seconds=c.t)).astimezone(MSK).strftime("%H:%M:%S"),
        "time_of_day": time_of_day(v, c.t), "split": c.segment.split, "status": c.status,
        "luma": fmt(c.luma, 1), "sharpness": fmt(c.sharpness, 1), "motion_px": fmt(c.motion, 2),
        "phash": c.phash, "xsplit_dup": "", "to_label": "",
    }


def mark_cross_split(rows: list[dict[str, str]], hamming: int) -> int:
    """Flag evaluation frames whose pHash is close to a frame of another split.

    Test frames are compared with train; val frames with train and test, so a
    val/test pair costs a val frame and the test set stays as large as possible.
    """
    for row in rows:
        row["xsplit_dup"] = ""
    ok = [r for r in rows if r["status"] == "ok" and r["phash"]]
    hashes = np.array([int(r["phash"], 16) for r in ok], dtype=np.uint64)
    split = np.array([r["split"] for r in ok])
    flagged = 0
    for i, row in enumerate(ok):
        if split[i] == "train":
            continue
        others = np.flatnonzero(split == "train") if split[i] == "test" else np.flatnonzero(split != "val")
        if others.size == 0:
            continue
        distance = np.bitwise_count(hashes[others] ^ hashes[i])
        best = int(np.argmin(distance))
        if distance[best] <= hamming:
            row["xsplit_dup"] = ok[others[best]]["frame_id"]
            flagged += 1
    return flagged


def choose_to_label(rows: list[dict[str, str]], quotas: dict[str, int], labelled: set[str]) -> dict[str, list[str]]:
    """Already labelled frames stay; the rest of the quota is spread evenly in time."""
    chosen = {}
    for split in SPLITS:
        pool = [r for r in rows if r["split"] == split and r["status"] == "ok" and not r["xsplit_dup"]]
        keep = [r["frame_id"] for r in pool if r["frame_id"] in labelled]
        rest = [r["frame_id"] for r in pool if r["frame_id"] not in labelled]
        need = max(0, quotas[split] - len(keep))
        if need >= len(rest):
            picked = rest
        else:
            picked = [rest[i] for i in sorted({round(x) for x in np.linspace(0, len(rest) - 1, need)})]
        chosen[split] = sorted(keep + picked)
    for row in rows:
        row["to_label"] = "1" if row["frame_id"] in chosen.get(row["split"], ()) else ""
    return chosen


def walk_rows(videos: list[Video], rows: list[dict[str, str]], old: list[dict[str, str]],
              walk_split: dict[str, str]) -> list[dict[str, str]]:
    manual = {r["walk_id"]: r for r in old}
    out = []
    for walk_id in sorted({v.walk_id for v in videos}):
        vids = sorted((v for v in videos if v.walk_id == walk_id), key=lambda v: v.created)
        start, end = vids[0].created.astimezone(MSK), max(v.end for v in vids).astimezone(MSK)
        counts = Counter(r["time_of_day"] for r in rows if r["walk_id"] == walk_id and r["status"] == "ok")
        if not counts:
            counts = Counter([time_of_day(vids[0], vids[0].duration / 2)])
        total = sum(counts.values())
        major = [label for label, n in counts.items() if n / total >= 0.2]
        row = {
            "walk_id": walk_id, "split": walk_split.get(walk_id, ""), "date": start.strftime("%Y-%m-%d"),
            "time_start": start.strftime("%H:%M"), "time_end": end.strftime("%H:%M"),
            "time_of_day": major[0] if len(major) == 1 else "mixed", "n_videos": str(len(vids)), "duration_min": f"{sum(v.duration for v in vids) / 60:.1f}",
        }
        row.update({k: manual.get(walk_id, {}).get(k, "") for k in WALK_MANUAL})
        out.append(row)
    return out


def video_row(v: Video) -> dict[str, str]:
    return {
        "video_id": v.video_id, "walk_id": v.walk_id, "path": v.path,
        "created_msk": v.created.astimezone(MSK).isoformat(timespec="seconds"), "duration_s": f"{v.duration:.3f}",
        "fps": f"{v.fps:.3f}", "width": str(v.width), "height": str(v.height), "rotation": str(v.rotation),
        "hdr": v.hdr, "lat": "" if v.lat is None else f"{v.lat:.5f}", "lon": "" if v.lon is None else f"{v.lon:.5f}",
        "processed": "yes" if v.processed else "no", "warnings": " | ".join(v.warnings),
    }


def save(data_root: Path, videos: list[Video], segments: list[Segment], rows: list[dict[str, str]],
         walk_split: dict[str, str], args: argparse.Namespace, broken: list[str], errors: list[str],
         notes: list[str]) -> str:
    raw, splits = data_root / "raw", data_root / "splits"
    flagged = mark_cross_split(rows, args.xsplit_hamming)
    labelled = {p.stem for p in (data_root / "labels").glob("*.png")}
    quotas = {"test": args.quota_test, "val": args.quota_val, "train": args.quota_train}
    chosen = choose_to_label(rows, quotas, labelled)
    rows.sort(key=lambda r: (r["walk_id"], r["video_id"], float(r["t_s"])))

    write_csv(raw / "videos.csv", VIDEO_COLUMNS, [video_row(v) for v in sorted(videos, key=lambda v: v.video_id)])
    walks = walk_rows(videos, rows, read_csv(data_root / "walks.csv"), walk_split)
    write_csv(data_root / "walks.csv", WALK_AUTO + WALK_MANUAL, walks)
    write_csv(data_root / "keyframes.csv", KEY_COLUMNS, rows)
    write_csv(splits / "segments.csv", SEGMENT_COLUMNS, [{
        "segment_id": s.segment_id, "walk_id": s.video.walk_id, "video_id": s.video.video_id,
        "start_s": f"{s.start:.3f}", "end_s": f"{s.end:.3f}", "walk_pos": str(s.walk_pos), "split": s.split,
    } for s in segments if s.video.processed])
    for split in SPLITS:
        ids = [r["frame_id"] for r in rows if r["split"] == split and r["status"] == "ok" and not r["xsplit_dup"]]
        write_text(splits / f"{split}.txt", "".join(f"{i}\n" for i in ids))
        write_text(splits / f"to_label_{split}.txt", "".join(f"{i}\n" for i in chosen[split]))
    write_csv(splits / "phash_cross_split.csv", ["frame_id", "split", "matches"],
              [{"frame_id": r["frame_id"], "split": r["split"], "matches": r["xsplit_dup"]}
               for r in rows if r["xsplit_dup"]])
    report = build_report(videos, walks, rows, chosen, flagged, broken, errors, notes, args)
    write_text(data_root / "process_report.md", report)
    return report


def build_report(videos, walks, rows, chosen, flagged, broken, errors, notes, args) -> str:
    now = datetime.now(MSK).strftime("%Y-%m-%d %H:%M")
    lines = [f"# Report of process_walks.py ({now})", "",
             "The images in `data/raw/frames/` are not anonymised: keep them private and run anonymize.py.", ""]
    lines += ["## Video", "", "| Video | Group | File | Start | Min | fps | ok | Rejected | Warnings |",
              "|---|---|---|---|---|---|---|---|---|"]
    for v in sorted(videos, key=lambda v: v.video_id):
        mine = [r for r in rows if r["video_id"] == v.video_id]
        status = Counter(r["status"] for r in mine)
        rejected = ", ".join(f"{k} {n}" for k, n in sorted(status.items()) if k != "ok") or "—"
        state = str(status.get("ok", 0)) if v.processed else "not processed"
        lines.append(f"| {v.video_id} | {v.walk_id} | `{v.path}` | {v.created.astimezone(MSK):%d/%m %H:%M} | "
                     f"{v.duration / 60:.1f} | {v.fps:.2f} | {state} | {rejected} | {'; '.join(v.warnings) or '—'} |")
    lines += ["", "## Video groups", "",
              "| Group | Split | Date | Time | Time of day | Videos | Min | Area | Weather | °C |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for w in walks:
        lines.append(f"| {w['walk_id']} | {w['split'] or '?'} | {w['date']} | {w['time_start']}–{w['time_end']} | "
                     f"{w['time_of_day']} | {w['n_videos']} | {w['duration_min']} | {w['area'] or '?'} | "
                     f"{w['weather'] or '?'} | {w['temp_c'] or '?'} |")
    lines += ["", "## Keyframes by split", "", "| Split | ok | day | evening | twilight | to label |",
              "|---|---|---|---|---|---|"]
    for split in SPLITS:
        ok = [r for r in rows if r["split"] == split and r["status"] == "ok" and not r["xsplit_dup"]]
        tod = Counter(r["time_of_day"] for r in ok)
        lines.append(f"| {split} | {len(ok)} | {tod['day']} | {tod['evening']} | {tod['twilight']} | "
                     f"{len(chosen[split])} |")
    lines += ["", f"- Val/test frames that nearly repeat another split (pHash ≤ {args.xsplit_hamming}): {flagged}, "
              "left out of the splits and the labelling lists (`splits/phash_cross_split.csv`)."]
    missing = [w["walk_id"] for w in walks if not (w["area"] and w["weather"] and w["temp_c"])]
    if missing:
        lines.append(f"- Area, weather or temperature missing in `walks.csv`: {', '.join(missing)}.")
    for title, items in (("Unreadable files", broken), ("Processing errors", errors), ("Notes", notes)):
        if items:
            lines += ["", f"## {title}", ""] + [f"- {item}" for item in items]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[3] / "data",
                        help="data folder (default: data/ next to the repository)")
    parser.add_argument("--dry-run", action="store_true", help="read the metadata and print the plan, write nothing")
    parser.add_argument("--only", nargs="+", metavar="VIDEO", help="decode only these videos, e.g. V02")
    parser.add_argument("--redo", action="store_true", help="delete the images of the --only videos and process them again")
    parser.add_argument("--force", action="store_true", help="let a processed group change its split (only before labelling)")
    parser.add_argument("--set-split", nargs="+", metavar="WXX=SPLIT", default=[],
                        help="split of a group, e.g. W01=val W02=train; stored in the split column of walks.csv")
    parser.add_argument("--step-s", type=float, default=3.0, help="interval between keyframes (s)")
    parser.add_argument("--walk-gap-min", type=float, default=10.0,
                        help="a video at most this many minutes from a video of a group joins the group")
    parser.add_argument("--walk-dist-m", type=float, default=300.0,
                        help="a video that starts at most this many metres from the start of a video of a group joins the group")
    parser.add_argument("--dark-luma", type=float, default=20.0, help="lowest median brightness of the ground (0-255)")
    parser.add_argument("--min-motion", type=float, default=4.0, help="least motion from n-6 to n+6 (px at 480 px width)")
    parser.add_argument("--blur-ratio", type=float, default=0.35, help="lowest sharpness relative to the median of the video")
    parser.add_argument("--dup-hamming", type=int, default=4, help="pHash distance to the previous keyframe that counts as a duplicate")
    parser.add_argument("--xsplit-hamming", type=int, default=6, help="pHash distance to a frame of another split that counts as a duplicate")
    parser.add_argument("--quota-test", type=int, default=80)
    parser.add_argument("--quota-val", type=int, default=30)
    parser.add_argument("--quota-train", type=int, default=190)
    args = parser.parse_args()
    if args.step_s < 1.0:
        parser.error("--step-s must be at least 1 s")
    if args.redo and not args.only:
        parser.error("--redo needs --only")
    if shutil.which("ffprobe") is None:
        parser.error("ffprobe not found; install ffmpeg (brew install ffmpeg)")

    data_root = args.data_root.resolve()
    repo = Path(__file__).resolve().parents[2]
    if data_root.is_relative_to(repo):
        parser.error("the data folder must be outside the repository")
    raw, out_dir, walks_dir = data_root / "raw", data_root / "raw" / "frames", data_root / "raw" / "walks"
    if not walks_dir.is_dir():
        parser.error(f"{walks_dir} does not exist; copy the videos to data/raw/walks/YYYY-MM-DD/")

    try:
        known = load_videos(raw)
        videos, broken = register(data_root, known, walks_dir, args.walk_gap_min, args.walk_dist_m)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if not videos:
        parser.error(f"no videos in {walks_dir}")
    by_id = {v.video_id: v for v in videos}
    unknown = [vid for vid in args.only or [] if vid not in by_id]
    if unknown:
        parser.error(f"unknown video {', '.join(unknown)}")

    walk_ids = sorted({v.walk_id for v in videos})
    walk_split = {r["walk_id"]: r["split"] for r in read_csv(data_root / "walks.csv") if r.get("split")}
    for item in args.set_split:
        walk_id, _, split = item.partition("=")
        if walk_id not in walk_ids or split not in SPLITS:
            parser.error(f"--set-split {item}: expected Wxx=train|val|test for one of the groups {', '.join(walk_ids)}")
        walk_split[walk_id] = split

    segments = plan_segments(videos, walk_split)
    changed = check_split_changes(read_csv(data_root / "splits" / "segments.csv"), segments)
    if changed and not args.force:
        parser.error("existing segments would change their split (this can spoil finished labels):\n  " + "\n  ".join(changed)
                     + "\nCheck --set-split and the new videos; use --force only before labelling.")
    candidates = plan_candidates(segments, args.step_s)

    redo = set(args.only or []) if args.redo else set()
    targets = [v for v in sorted(videos, key=lambda v: v.created)
               if (not v.processed or v.video_id in redo) and (not args.only or v.video_id in args.only)]
    target_ids = {v.video_id for v in targets}

    if args.dry_run:
        print("Plan (nothing is written):")
        for walk_id in walk_ids:
            vids = sorted((v for v in videos if v.walk_id == walk_id), key=lambda v: v.created)
            minutes = sum(v.duration for v in vids) / 60
            print(f"Group {walk_id}: split {walk_split.get(walk_id) or 'NOT SET'}, {len(vids)} videos, {minutes:.1f} min, "
                  f"{time_of_day(vids[0], 0)}")
            for v in vids:
                mine = [c for c in candidates if c.segment.video is v]
                segs = [s for s in segments if s.video is v]
                state = "to process" if v.video_id in target_ids else "processed" if v.processed else "skipped (--only)"
                print(f"  {v.video_id} {v.path}: {v.created.astimezone(MSK):%d/%m %H:%M}, {v.duration / 60:.1f} min, "
                      f"{v.fps:.2f} fps, {len(segs)} segments, {sum(not c.status for c in mine)} candidates, {state}")
                for warning in v.warnings:
                    print(f"      ! {warning}")
        pending = sum(1 for c in candidates if not c.status and c.segment.video.video_id in target_ids)
        print(f"At most {pending * 5} new images (~{pending * 5 * 0.45 / 1024:.1f} GB) before the dark, blur and static checks.")
        missing = sorted({v.walk_id for v in targets if not walk_split.get(v.walk_id)})
        if missing:
            print(f"No split yet: {', '.join(missing)}. A real run needs --set-split, e.g. {missing[0]}=train.")
        for item in broken:
            print(f"Unreadable: {item}", file=sys.stderr)
        return 0

    missing = sorted({v.walk_id for v in targets if not walk_split.get(v.walk_id)})
    if missing:
        parser.error(f"no split for {', '.join(missing)}; list the groups with --dry-run, then add "
                     f"--set-split, e.g. {missing[0]}=train")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_csv(data_root / "keyframes.csv") if r["video_id"] not in redo]
    for v in videos:
        if v.video_id in redo:
            for path in out_dir.glob(f"{v.video_id}_S*.jpg"):
                path.unlink()
            v.processed = False
    split_of = {s.segment_id: s for s in segments}
    notes: list[str] = []
    for row in rows:  # splits follow the current plan (changes need --force); groups never change
        seg = split_of.get(row["segment_id"])
        if seg is not None:
            row["split"], row["walk_id"] = seg.split, seg.video.walk_id

    errors: list[str] = []
    for v in targets:
        mine = [c for c in candidates if c.segment.video is v]
        print(f"{v.video_id} ({v.path}): {len(mine)} candidates", flush=True)
        try:
            decode_video(v, mine, data_root, out_dir, args)
            finish_video(mine, args)
        except (OSError, ValueError, cv2.error) as exc:
            for c in mine:
                for path in c.files:
                    path.unlink(missing_ok=True)
            errors.append(f"{v.video_id} ({v.path}): {exc}")
            print(f"  ERROR: {exc}", file=sys.stderr)
            continue
        except BaseException:
            for c in mine:
                for path in c.files:
                    path.unlink(missing_ok=True)
            raise
        v.processed = True
        rows = [r for r in rows if r["video_id"] != v.video_id] + [candidate_row(c) for c in mine]
        status = Counter(c.status for c in mine)
        print("  " + ", ".join(f"{k} {n}" for k, n in sorted(status.items())), flush=True)
        save(data_root, videos, segments, rows, walk_split, args, broken, errors, notes)

    report = save(data_root, videos, segments, rows, walk_split, args, broken, errors, notes)
    print(report)
    print(f"Report: {data_root / 'process_report.md'}")
    return int(bool(errors or broken))


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    sys.exit(main())
