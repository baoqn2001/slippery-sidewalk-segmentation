"""Model factories shared by training and checkpoint evaluation."""

import torch
from torch import nn

from .data import CLASSES, VARIANTS

MODELS = ("deeplabv3plus", "segformer_b2")


def build_model(name: str, variant: str, pretrained: bool = False) -> nn.Module:
    import segmentation_models_pytorch as smp

    architecture, encoder = {
        "deeplabv3plus": (smp.DeepLabV3Plus, "resnet50"),
        "segformer_b2": (smp.Segformer, "mit_b2"),
    }[name]
    model = architecture(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                         in_channels=3, classes=len(CLASSES))
    if VARIANTS[variant]:
        # Expand after loading RGB weights. SMP's default channel replication
        # would change the RGB response and start S with a non-zero filter.
        conv = next(m for m in model.encoder.modules() if isinstance(m, nn.Conv2d))
        if conv.in_channels != 3 or conv.groups != 1:
            raise ValueError(f"Unexpected input layer: {conv}")
        w = conv.weight.detach()
        conv.weight = nn.Parameter(torch.cat((w, torch.zeros_like(w[:, :1])), dim=1))
        conv.in_channels = 4
    return model
