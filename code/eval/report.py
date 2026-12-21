"""Print the test scores of a run as Markdown table rows. From code/: python -m eval.report /path/to/run"""

import argparse
import json
from pathlib import Path

import yaml


def rows(run):
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if metrics["status"] != "complete" or "test" not in metrics:
        raise ValueError(f"{run}: no completed test evaluation")
    test = metrics["test"]
    model = {"deeplabv3plus": "DeepLabV3+ (ResNet-50)", "segformer_b2": "SegFormer-B2"}[config["model"]]
    variant = {"rgb": "RGB", "rgb_s": "RGB+S", "rgb_s_noalign": "RGB+S (H = I)"}[config["variant"]]
    prefix = f"| [{run.name}](runs/{run.name}/) | {model} | {variant} |"

    def row(scores, group=None):
        values = [scores[k] for k in ("miou", "iou_glossy", "f1_glossy")]
        percentages = " | ".join("—" if x is None else f"{100 * x:.2f}" for x in values)
        name = f" {group} |" if group else ""
        return f"{prefix}{name} {scores['frames']} | {percentages} | {scores['ms_per_frame']:.2f} |"

    yield row(test["overall"])
    for level in ("by_time", "by_video"):
        for key, scores in test[level].items():
            yield row(scores, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print("\n".join(rows(parser.parse_args().run)))
