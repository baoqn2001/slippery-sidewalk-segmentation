"""Fit on train and select by val mIoU over the classes present in val. From code/: python -m train --model segformer_b2"""

import argparse
import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from eval.evaluate import evaluate
from eval.metrics import miou_present
from .data import IGNORE, Sidewalk
from .models import MODELS, build_model
from .runs import choose_device, common_args, machine, new_run, note, settings, write_metrics


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum, pixels = 0.0, 0
    for image, target in loader:
        valid = int((target != IGNORE).sum())
        if not valid:
            continue
        optimizer.zero_grad(set_to_none=True)
        logits = model(image.to(device))
        loss = F.cross_entropy(logits, target.to(device), ignore_index=IGNORE, reduction="sum") / valid
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += batch_loss * valid
        pixels += valid
    if not pixels:
        raise ValueError("No supervised pixels in this epoch")
    return loss_sum / pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--workers", type=int, help="override YAML, 0 to load data in the main process")
    args = parser.parse_args()
    cfg = settings(args)
    if args.workers is not None:
        if args.workers < 0:
            parser.error("--workers must be nonnegative")
        cfg["workers"] = args.workers
    device = choose_device(args.device)
    cv2.setNumThreads(1)
    cfg.update(model=args.model, machine=machine(device))
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train, val = [Sidewalk(args.data_root, split, args.variant, cfg["long_side"], cfg["crop"], raw=args.raw)
                  for split in ("train", "val")]
    if len(train) < 2:
        raise ValueError("Batch normalization requires at least two training examples")
    batch = cfg["batch_size"]
    loader = DataLoader(train, batch_size=batch, shuffle=True, num_workers=cfg["workers"],
                        generator=torch.Generator().manual_seed(seed), drop_last=len(train) % batch == 1,
                        persistent_workers=cfg["workers"] > 0)
    with new_run(args.runs_root, cfg) as (run, metrics):
        metrics.update(train_data=train.stats, val_data=val.stats, history=[])
        model = build_model(args.model, args.variant, cfg["pretrained"]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        best = -1
        for epoch in range(1, cfg["epochs"] + 1):
            loss = train_epoch(model, loader, optimizer, device)
            report = evaluate(model, val, device)
            miou, score = report["overall"]["miou"], miou_present(report["overall"])
            metrics["history"].append(dict(epoch=epoch, train_loss=loss, val_miou=miou, val_miou_present=score))
            if score > best:
                best = score
                torch.save(model.state_dict(), run / "best.pt.tmp")
                (run / "best.pt.tmp").replace(run / "best.pt")
                metrics.update(best_epoch=epoch, val=report)
            write_metrics(run, metrics)
            print(f"{epoch}/{cfg['epochs']} loss={loss:.5f} val_mIoU={miou:.5f} val_mIoU_present={score:.5f}", flush=True)
        note(run, f"Selected epoch {metrics['best_epoch']}: highest val mIoU over the classes present in the val labels. Not scored on test.")


if __name__ == "__main__":
    main()
