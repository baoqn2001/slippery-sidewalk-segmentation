"""Shared command-line settings and append-only experiment directories."""

import hashlib
import json
import platform
from contextlib import contextmanager
from dataclasses import fields
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import torch
import yaml

from .data import CLASSES, SPLITS, VARIANTS

ROOT = Path(__file__).resolve().parents[3]
CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent if (CODE.parent / "article.tex").is_file() else CODE
MSK = ZoneInfo("Europe/Moscow")


def common_args(parser):
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "experiments/runs")
    parser.add_argument("--variant", choices=VARIANTS, default="rgb")
    parser.add_argument("--raw", action="store_true", help="use private raw/frames locally")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))


def settings(args):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["crop"] <= 0 or config["crop"] % 32 or config["long_side"] < config["crop"]:
        raise ValueError("crop must be a positive multiple of 32 and <= long_side")
    if config["batch_size"] < 2 or config["epochs"] < 1 or config["workers"] < 0:
        raise ValueError("Need batch_size >= 2, epochs >= 1 and workers >= 0")
    if not isinstance(config["pretrained"], bool):
        raise ValueError("pretrained must be a YAML boolean")
    config.update(data_root=str(args.data_root.resolve()), raw=args.raw, variant=args.variant,
                  classes=list(CLASSES), split_sha256=split_hash(args.data_root))
    if VARIANTS[args.variant]:
        config["s_params"] = load_s_params(args.data_root)
    return config


def split_hash(root):
    digest = hashlib.sha256()
    files = ["keyframes.csv", "walks.csv", "labels/label_source.csv"]
    for split in SPLITS:
        files.extend([f"splits/{split}.txt", f"splits/to_label_{split}.txt"])
    for name in files:
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def load_s_params(root):
    from specular import smap

    params = json.loads((root / "specular/params.json").read_text(encoding="utf-8"))
    geometry = (params["width"], params["height"], tuple(params["offsets"]), params["ground_from"])
    if (geometry != (smap.WIDTH, smap.HEIGHT, smap.OFFSETS, smap.GROUND_FROM)
            or any(p.name not in params for p in fields(smap.Params))):
        raise ValueError("S parameters differ from the current specular module")
    return params


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def machine(device):
    return dict(device=str(device), host=platform.system() + " " + platform.machine(),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                python=platform.python_version(), torch=str(torch.__version__), opencv=cv2.__version__,
                smp=version("segmentation-models-pytorch"), timm=version("timm"),
                opencv_threads=cv2.getNumThreads(), torch_threads=torch.get_num_threads())


def outside_repo(path):
    if path.resolve().is_relative_to(REPO):
        raise ValueError("Keep experiment files outside the repository")


def note(run, text):
    with (run / "notes.md").open("a", encoding="utf-8") as file:
        file.write(f"- {datetime.now(MSK):%Y-%m-%d %H:%M} MSK · {text}\n")


def write_metrics(run, metrics):
    tmp = run / "metrics.json.tmp"
    tmp.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(run / "metrics.json")


@contextmanager
def new_run(folder, config):
    outside_repo(folder)
    stamp = datetime.now(MSK).strftime("%Y%m%d-%H%M")
    run = folder / f"{stamp}_{config['model']}_{config['variant']}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    metrics = {"status": "running"}
    write_metrics(run, metrics)
    note(run, f"Started {run.name}. {config['machine']}")
    print(run.resolve(), flush=True)
    try:
        yield run, metrics
    except BaseException as exc:
        metrics["status"] = "failed"
        note(run, f"Run failed. {type(exc).__name__} {exc}")
        raise
    else:
        metrics["status"] = "complete"
        note(run, "Completed.")
    finally:
        write_metrics(run, metrics)
