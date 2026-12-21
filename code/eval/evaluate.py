"""Full-frame inference, synchronized timing and grouped scores."""

import time
from dataclasses import fields

import cv2
import torch
import torch.nn.functional as F

from train.data import Sidewalk, read_image
from .metrics import Metrics


def specular_time(dataset, frame_id, settings, warmup):
    """Time the computation of S on the same host and frames as inference.

    The accuracy pass always uses the exported PNG, just like training.
    """
    from specular import smap

    params = smap.Params(**{p.name: settings[p.name] for p in fields(smap.Params)})
    suffixes = [""] + [f"_n{j:+d}" for j in smap.OFFSETS]
    decoded = [read_image(dataset.frames_dir / f"{frame_id}{s}.jpg", cv2.IMREAD_COLOR) for s in suffixes]

    def compute():
        key, *others = map(smap.luma, decoded)
        smap.specular_map(key, others, params, aligned=dataset.variant == "rgb_s")

    if warmup:
        compute()
    start = time.perf_counter()
    compute()
    return 1000 * (time.perf_counter() - start)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def predict(model, x, size):
    h, w = x.shape[-2:]
    x = F.pad(x, (0, -w % 32, 0, -h % 32))
    logits = model(x)[..., :h, :w]
    logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].to(torch.uint8)


@torch.inference_mode()
def evaluate(model, dataset: Sidewalk, device, *, s_params=None, save_dir=None):
    if dataset.split not in ("val", "test") or not dataset.frames or dataset.stats["pending"]:
        raise ValueError("Evaluation requires a complete validation or test split")
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    metrics = Metrics()
    for i, frame in enumerate(dataset.frames):
        image, target = dataset[i]
        s_ms = 0.0
        if dataset.s_dir:
            s_ms = (specular_time(dataset, frame.frame_id, s_params, i == 0)
                    if dataset.split == "test" else None)
        x = image.unsqueeze(0).to(device)
        if i == 0:
            predict(model, x, target.shape)
        synchronize(device)
        start = time.perf_counter()
        pred = predict(model, x, target.shape)
        synchronize(device)
        model_ms = (time.perf_counter() - start) * 1000
        pred = pred.cpu().numpy()
        metrics.add(frame, target.numpy(), pred, model_ms, s_ms)
        if save_dir is not None and not cv2.imwrite(str(save_dir / f"{frame.frame_id}.png"), pred):
            raise OSError(f"Cannot save prediction for {frame.frame_id}")
    return metrics.report()
