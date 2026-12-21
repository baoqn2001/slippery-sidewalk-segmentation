"""Synthetic walking videos for testing process_walks.py.

Usage, from code/ (writes ~400 MB, keep it outside data/ and the repository):
    python data_prep/tests/gen_videos.py /tmp/walktest/data a b c
    python data_prep/process_walks.py --data-root /tmp/walktest/data --set-split W01=test W02=train
    python data_prep/tests/gen_videos.py /tmp/walktest/data d   # appended video
    python data_prep/tests/verify.py /tmp/walktest/data

Each frame shows a crop of a tall random texture that scrolls downwards while
"walking" (fixed pixels per second), stays put with 1 px jitter while
"standing", can be darkened or blurred, and carries its own frame index as
16 black/white blocks in the top-left corner.
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 1920, 1080
SPEED = 180.0  # px per second while walking


def texture(height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = rng.integers(50, 200, (height // 64 + 2, W // 64 + 2, 3), dtype=np.uint8)
    low = cv2.resize(low, (W + 128, height + 128), interpolation=cv2.INTER_CUBIC)[:height, :W]
    mid = rng.integers(0, 90, (height // 4, W // 4, 3), dtype=np.uint8)
    mid = cv2.resize(mid, (W, height), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(low, 0.7, mid, 0.6, 0)


def draw_code(frame: np.ndarray, index: int) -> None:
    for bit in range(16):
        x = 10 + bit * 45
        value = 255 if (index >> bit) & 1 else 0
        frame[10:50, x:x + 40] = value


def read_code(frame: np.ndarray) -> int:
    index = 0
    for bit in range(16):
        x = 10 + bit * 45
        if frame[20:40, x + 10:x + 30].mean() > 128:
            index |= 1 << bit
    return index


def make(path: Path, fps: int, seconds: float, events: list, seed: int, ffmpeg_args: list[str]) -> None:
    """events: list of (start_s, end_s, kind) with kind in {"stand", "dark", "blur"}."""
    n = int(round(seconds * fps))
    positions, pos = [], 0.0
    for i in range(n):
        t = i / fps
        if not any(a <= t < b and k == "stand" for a, b, k in events):
            pos += SPEED / fps
        positions.append(pos)
    tex = texture(int(SPEED * 220) + H + 8, seed)  # fixed size: same seed gives the same texture
    rng = np.random.default_rng(seed + 1)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", *ffmpeg_args, str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        t = i / fps
        kinds = {k for a, b, k in events if a <= t < b}
        y = int(positions[i])
        dx = dy = 0
        if "stand" in kinds:
            dx, dy = rng.integers(-1, 2, 2)
        top = max(0, y + 4 + dy)
        left = 4 + dx
        frame = tex[top:top + H, left:left + W - 8]
        frame = cv2.copyMakeBorder(frame, 0, 0, 4, 4, cv2.BORDER_REFLECT)
        if "blur" in kinds:
            frame = cv2.GaussianBlur(frame, (0, 0), 6)
        if "dark" in kinds:
            frame = (frame * 0.05).astype(np.uint8)
        else:
            frame = frame.copy()
        draw_code(frame, i)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit(f"ffmpeg failed for {path}")


def meta(created: str, iso6709: str | None) -> list[str]:
    args = ["-movflags", "use_metadata_tags", "-metadata", f"com.apple.quicktime.creationdate={created}"]
    if iso6709:
        args += ["-metadata", f"com.apple.quicktime.location.ISO6709={iso6709}"]
    return args


if __name__ == "__main__":
    root = Path(sys.argv[1])
    which = sys.argv[2:] or ["a", "b", "c"]
    hevc = ["-c:v", "libx265", "-preset", "ultrafast", "-tag:v", "hvc1", "-pix_fmt", "yuv420p",
            "-x265-params", "log-level=error"]
    h264 = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    day = root / "raw" / "walks" / "2026-12-17"
    eve = root / "raw" / "walks" / "2026-12-16"
    day.mkdir(parents=True, exist_ok=True)
    eve.mkdir(parents=True, exist_ok=True)
    gps = "+55.7558+037.6173+150.000/"  # central Moscow
    if "a" in which:  # day walk, part 1: HEVC 30 fps with stand / dark / blur events
        events = [(70, 100, "stand"), (140, 160, "dark"), (30, 40, "blur")]
        make(day / "IMG_0201.MOV", 30, 200, events, 1, hevc + meta("2026-12-17T12:00:00+0300", gps))
    if "b" in which:  # day walk, part 2: rotated 180 degrees after recording
        tmp = day / "tmp_b.mov"
        make(tmp, 30, 95, [], 2, h264)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-display_rotation", "180",
                        "-i", str(tmp), "-c", "copy", *meta("2026-12-17T12:06:00+0300", gps),
                        str(day / "IMG_0202.MOV")], check=True)
        tmp.unlink()
    if "c" in which:  # evening walk: 60 fps, HLG tag, no GPS
        make(eve / "IMG_0101.MOV", 60, 130, [], 3,
             h264 + ["-color_trc", "arib-std-b67", "-color_primaries", "bt2020", "-colorspace", "bt2020nc"]
             + meta("2026-12-16T18:30:00+0300", None))
    if "d" in which:  # added later, same content as the first 130 s of IMG_0201 (pHash leak test)
        events = [(70, 100, "stand")]
        make(day / "IMG_0203.MOV", 30, 130, events, 1, hevc + meta("2026-12-17T12:20:00+0300", gps))
