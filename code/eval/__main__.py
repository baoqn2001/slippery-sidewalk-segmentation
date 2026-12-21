"""Score the selected checkpoint once. From code/: python -m eval /path/to/run --save-masks"""

import argparse
import json
from pathlib import Path

import cv2
import torch
import yaml

from train.data import Sidewalk
from train.models import build_model
from train.runs import choose_device, load_s_params, machine, note, outside_repo, split_hash, write_metrics
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data-root", type=Path, help="if the same dataset has moved")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--save-masks", action="store_true")
    args = parser.parse_args()
    run = args.run
    outside_repo(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if metrics["status"] != "complete" or "best_epoch" not in metrics or "test" in metrics:
        raise ValueError("Expected a complete training run with an untested validation checkpoint")
    root = args.data_root or Path(cfg["data_root"])
    if split_hash(root) != cfg["split_sha256"]:
        raise ValueError("Split metadata or label sources changed since training")
    if cfg.get("s_params") and cfg["s_params"] != load_s_params(root):
        raise ValueError("S parameters changed since training")
    test = Sidewalk(root, "test", cfg["variant"], cfg["long_side"], raw=cfg["raw"])
    device = choose_device(args.device)
    cv2.setNumThreads(1)
    model = build_model(cfg["model"], cfg["variant"])
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.to(device)
    report = evaluate(model, test, device, s_params=cfg.get("s_params"),
                      save_dir=run / "predictions" if args.save_masks else None)
    metrics.update(test=report, test_data=test.stats, test_machine=machine(device))
    write_metrics(run, metrics)
    note(run, f"Scored on test with the checkpoint of epoch {metrics['best_epoch']}. {metrics['test_machine']}")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
