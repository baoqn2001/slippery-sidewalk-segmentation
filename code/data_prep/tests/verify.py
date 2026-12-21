"""Check every written keyframe set against the frame index drawn into the video."""
import csv, sys
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).parent))
from gen_videos import read_code

root = Path(sys.argv[1])
videos = {r["video_id"]: r for r in csv.DictReader(open(root / "raw/videos.csv"))}
rows = list(csv.DictReader(open(root / "keyframes.csv")))
frames = root / "raw/frames"
bad, checked = 0, 0
for r in rows:
    files = sorted(frames.glob(r["frame_id"] + "*.jpg"))
    if r["status"] != "ok":
        if files: print("rejected but files exist", r["frame_id"]); bad += 1
        continue
    if len(files) != 5: print("missing files", r["frame_id"], len(files)); bad += 1; continue
    fps = round(float(videos[r["video_id"]]["fps"]))
    rot = int(videos[r["video_id"]]["rotation"])
    codes = {}
    for f in files:
        img = cv2.imread(str(f))
        assert img.shape == (1080, 1920, 3), (f, img.shape)
        if rot in (180, -180):
            img = cv2.rotate(img, cv2.ROTATE_180)
        suffix = f.stem[len(r["frame_id"]):]
        codes[0 if not suffix else int(suffix[2:])] = read_code(img)
    key = codes[0]
    expect_key = round(float(r["t_s"]) * fps)
    scale = fps // 30
    for off in (-6, -3, 3, 6):
        if codes[off] - key != off * scale:
            print("offset mismatch", r["frame_id"], off, codes[off] - key); bad += 1
    if abs(key - expect_key) > 1:
        print("key time mismatch", r["frame_id"], key, expect_key); bad += 1
    checked += 1
    with open(files[0], "rb") as fh:
        if b"Exif" in fh.read(200): print("EXIF found", files[0]); bad += 1
print(f"checked {checked} keyframe sets, problems {bad}")
