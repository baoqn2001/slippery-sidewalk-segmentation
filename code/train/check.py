"""Audit all exports without model inference. From code/: python -m train.check --raw"""

import argparse

import torch

from .data import SPLITS, Sidewalk, read_image
from .runs import common_args, machine, new_run, note, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    args = parser.parse_args()
    config = settings(args)
    config.update(model="audit", machine=machine(torch.device("cpu")))
    with new_run(args.runs_root, config) as (run, metrics):
        note(run, "Input check only. No model was trained or scored.")
        for split in SPLITS:
            ds = Sidewalk(args.data_root, split, args.variant, config["long_side"], raw=args.raw, audit=True)
            for i in range(len(ds)):
                ds[i]  # Decode every eligible image, mask and optional S map.
                if ds.s_dir and split == "test":
                    for j in config["s_params"]["offsets"]:
                        read_image(ds.frames_dir / f"{ds.frames[i].frame_id}_n{j:+d}.jpg")
            metrics[split] = ds.stats
            print(split, ds.stats, flush=True)
        metrics["ready_for_training"] = all(metrics[s]["ready"] >= minimum and not metrics[s]["pending"]
                                            for s, minimum in (("train", 2), ("val", 1)))


if __name__ == "__main__":
    main()
