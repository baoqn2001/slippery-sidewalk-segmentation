"""Pixel-pooled metrics. Rows are ground truth and columns are predictions."""

from collections import defaultdict

import numpy as np

from train.data import CLASSES, IGNORE

N = len(CLASSES)
GLOSSY = CLASSES.index("glossy")


def confusion(target, prediction):
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction sizes differ")
    valid = target != IGNORE
    y = target[valid]
    p = prediction[valid]
    if np.any((y < 0) | (y >= N)) or np.any((p < 0) | (p >= N)):
        raise ValueError("Unknown class code")
    return np.bincount(y.astype(np.int64) * N + p, minlength=N * N).reshape(N, N)


def scores(matrix):
    tp = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - tp
    iou = {label: float(t / u) if u else None for label, t, u in zip(CLASSES, tp, union)}
    defined = [x for x in iou.values() if x is not None]
    # Binary F1 is conditional on GT sidewalk (classes 1..4). Predicting
    # background on a glossy sidewalk still incurs a false negative.
    hits = int(tp[GLOSSY])
    positives = int(matrix[GLOSSY].sum())
    predicted = int(matrix[1:, GLOSSY].sum())
    denom = positives + predicted
    return {
        "miou": sum(defined) / len(defined) if defined else None,
        "iou": iou, "iou_glossy": iou["glossy"],
        "f1_glossy": 2 * hits / denom if denom else None,
        "glossy_pixels": positives, "valid_pixels": int(matrix.sum()),
        "confusion": matrix.tolist(),
    }


def miou_present(result):
    """Mean IoU over the classes that occur in the ground truth; used to choose the epoch.

    The val labels contain no slush. In the ordinary mIoU a single pixel wrongly
    predicted as slush would add a fifth class with IoU = 0. Here such a pixel
    only lowers the IoU of its true class.
    """
    present = np.sum(result["confusion"], axis=1) > 0
    values = [result["iou"][label] for label, here in zip(CLASSES, present) if here]
    return sum(values) / len(values) if values else None


class Metrics:
    def __init__(self):
        self.by_group = defaultdict(lambda: np.zeros((N, N), dtype=np.int64))
        self.times = defaultdict(list)

    def add(self, frame, target, prediction, model_ms, s_ms):
        cm = confusion(target, prediction)
        for key in ("all", frame.time_of_day, frame.video_id):
            self.by_group[key] += cm
            self.times[key].append((model_ms, s_ms))

    def report(self):
        def summarize(key):
            times = self.times[key]
            model, specular = zip(*times)
            result = scores(self.by_group[key])
            result.update(frames=len(times), model_ms=float(np.mean(model)), s_ms=None, ms_per_frame=None)
            if None not in specular:
                result.update(s_ms=float(np.mean(specular)), ms_per_frame=float(np.mean(np.sum(times, axis=1))))
            return result

        return {
            "overall": summarize("all"),
            "by_time": {k: summarize(k) for k in ("day", "twilight", "evening") if k in self.by_group},
            "by_video": {k: summarize(k) for k in sorted(self.by_group) if k.startswith("V")},
        }
