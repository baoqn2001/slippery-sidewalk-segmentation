"""Offline tests on temporary synthetic data. From code/: python -m unittest -v train.test_pipeline"""

import csv
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import yaml

from eval.__main__ import main as score_run
from eval.metrics import Metrics, confusion, miou_present, scores
from eval.report import rows
from specular import smap
from train.__main__ import main as fit, train_epoch
from train.data import Frame, Sidewalk, SPLITS, to_input
from train.models import MODELS, build_model
from train.runs import outside_repo


def fixture(root):
    for folder in ("frames", "splits", "labels", "specular", "specular_noalign"):
        (root / folder).mkdir()
    rng = np.random.default_rng(42)
    keys, walks, labels = [], [], []
    for i, split in enumerate(SPLITS, 1):
        (root / "labels/json" / split).mkdir(parents=True)
        video, group = f"V0{i}", f"W0{i}"
        walks.append(dict(walk_id=group, split=split))
        names = []
        for j, when in enumerate(("day", "evening")):
            name = f"{video}_S000_K0{j}"
            names.append(name)
            keys.append(dict(frame_id=name, walk_id=group, video_id=video, status="ok", split=split,
                             time_of_day=when, xsplit_dup="", to_label="1"))
            labels.append(dict(frame_id=name, split=split, source="manual", n_shapes=1))
            label = {"flags": {}, "shapes": [{"label": "bare"}]}
            (root / "labels/json" / split / f"{name}.json").write_text(json.dumps(label))
            mask = rng.integers(0, 5, (72, 128), dtype=np.uint8)
            mask[:2] = 255
            cv2.imwrite(str(root / "labels" / f"{name}.png"), mask)
            image = rng.integers(0, 256, (72, 128, 3), dtype=np.uint8)
            for suffix in [""] + [f"_n{offset:+d}" for offset in smap.OFFSETS]:
                cv2.imwrite(str(root / "frames" / f"{name}{suffix}.jpg"), image)
            for folder, level in [("specular", 65535), ("specular_noalign", 0)]:
                cv2.imwrite(str(root / folder / f"{name}_S.png"), np.full((36, 64), level, np.uint16))
        for prefix in ("", "to_label_"):
            (root / "splits" / f"{prefix}{split}.txt").write_text("\n".join(names))
    for path, rows in [("keyframes.csv", keys), ("walks.csv", walks), ("labels/label_source.csv", labels)]:
        with (root / path).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    params = dict(asdict(smap.Params()), width=smap.WIDTH, height=smap.HEIGHT,
                  ground_from=smap.GROUND_FROM, offsets=smap.OFFSETS)
    (root / "specular/params.json").write_text(json.dumps(params))
    cfg = dict(seed=42, long_side=96, crop=64, batch_size=2, workers=0, epochs=1,
               pretrained=False, learning_rate=0.0001, weight_decay=0.01)
    (root / "test.yaml").write_text(yaml.safe_dump(cfg))


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture(self.root)

    def test_metrics_and_groups(self):
        y = np.array([0, 1, 2, 2, 3, 4, 255])
        p = np.array([2, 2, 2, 0, 3, 4, 2])
        result = scores(confusion(y, p))
        self.assertEqual(result["valid_pixels"], 6)
        self.assertEqual(result["iou_glossy"], 1 / 4)
        self.assertEqual(result["miou"], (0 + 0 + 1 / 4 + 1 + 1) / 5)
        self.assertEqual(result["f1_glossy"], 1 / 2)
        other = np.ones(10, dtype=int)
        empty = scores(confusion(other, other))
        self.assertIsNone(empty["iou_glossy"])
        self.assertIsNone(empty["f1_glossy"])
        self.assertEqual(empty["miou"], 1)
        m = Metrics()
        m.add(Frame("A", "V01", "day", "manual"), y, p, 2, 4)
        m.add(Frame("B", "V02", "twilight", "manual"), other, other, 4, 8)
        report = m.report()
        self.assertEqual(report["overall"]["ms_per_frame"], 9)
        self.assertEqual(report["overall"]["iou"]["bare"], 10 / 11)
        self.assertEqual(report["by_video"]["V02"], report["by_time"]["twilight"])

    @patch("builtins.print")
    def test_epoch_choice_without_slush_in_val(self, _print):
        # Epoch 1: no slush predicted. Epoch 2: better on every present class, 10 pixels wrongly slush.
        reports = []
        for right, slush in ((800, 0), (900, 10)):
            matrix = np.zeros((5, 5), dtype=np.int64)
            for c in range(4):
                matrix[c, c], matrix[c, (c + 1) % 4] = right, 1000 - right
            matrix[1, 1], matrix[1, 4] = right - slush, slush
            reports.append(dict(overall=scores(matrix)))
        first, second = (r["overall"] for r in reports)
        self.assertEqual(miou_present(first), first["miou"])
        self.assertLess(second["miou"], first["miou"])
        self.assertGreater(miou_present(second), miou_present(first))
        self.assertAlmostEqual(miou_present(second), sum(v for k, v in second["iou"].items() if k != "slush") / 4)
        cfg = yaml.safe_load((self.root / "test.yaml").read_text())
        (self.root / "two.yaml").write_text(yaml.safe_dump(dict(cfg, epochs=2)))
        with patch("train.__main__.evaluate", side_effect=reports), patch("train.__main__.train_epoch", return_value=0.1), \
                patch("sys.argv", ["train", "--config", str(self.root / "two.yaml"), "--data-root", str(self.root),
                                   "--runs-root", str(self.root / "runs"), "--model", "segformer_b2", "--device", "cpu"]):
            fit()
        run, = (self.root / "runs").iterdir()
        self.assertEqual(json.loads((run / "metrics.json").read_text())["best_epoch"], 2)

    def test_stale_exports_and_split_conflict(self):
        path = self.root / "labels/json/train/V01_S000_K00.json"
        path.write_text('{"flags":{"draft":true},"shapes":[{}]}')
        with self.assertRaisesRegex(ValueError, "pending"):
            Sidewalk(self.root, "train", "rgb", 96, 64)
        path.write_text('{"flags":{"bad":true},"shapes":[{}]}')
        self.assertEqual(len(Sidewalk(self.root, "train", "rgb", 96, 64)), 1)
        path = self.root / "walks.csv"
        path.write_text(path.read_text().replace("W03,test", "W03,train"))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            Sidewalk(self.root, "test", "rgb", 96)

    def test_paired_transforms_and_codes(self):
        mask = np.zeros((36, 64), np.uint8)
        mask[:, 32:] = 2
        s = (mask == 2).astype(np.uint16) * 65535
        with patch("train.data.random.random", return_value=0):
            x, y = to_input(np.zeros((36, 64, 3), np.uint8), mask, s, 64, 64)
        self.assertEqual(tuple(x.shape), (4, 64, 64))
        self.assertTrue(torch.equal(x[3] == 1, y == 2))
        self.assertTrue((y[:14] == 255).all() and (y[14:, 0] == 2).any())
        for variant, level in [("rgb_s", 1), ("rgb_s_noalign", 0)]:
            x, y = Sidewalk(self.root, "val", variant, 96)[0]
            self.assertTrue((x[3] == level).all())
            self.assertEqual(tuple(y.shape), (72, 128))
        cv2.imwrite(str(self.root / "labels/V02_S000_K00.png"), np.full((72, 128), 5, np.uint8))
        with self.assertRaisesRegex(ValueError, "invalid"):
            Sidewalk(self.root, "val", "rgb", 96)[0]
        with self.assertRaises(ValueError):
            outside_repo(Path(__file__).parent / "runs")

    def test_ignore_gradient(self):
        net = torch.nn.Conv2d(1, 5, kernel_size=1, bias=False)
        x = torch.tensor([[[[1.0, 100.0]]]])
        y = torch.tensor([[[2, 255]]])
        expected = torch.nn.functional.cross_entropy(net(x[..., :1]), y[..., :1])
        grad, = torch.autograd.grad(expected, net.weight)
        loss = train_epoch(net, [(x, y)], torch.optim.SGD(net.parameters(), lr=0.1), torch.device("cpu"))
        self.assertAlmostEqual(expected.item(), loss)
        torch.testing.assert_close(net.weight.grad, grad)

    def test_zero_channel(self):
        for model in MODELS:
            x = torch.randn(2, 4, 64, 96)
            with torch.no_grad():
                torch.manual_seed(42)
                rgb = build_model(model, "rgb").eval()(x[:, :3])
                torch.manual_seed(42)
                fused = build_model(model, "rgb_s").eval()
                conv = next(m for m in fused.modules() if isinstance(m, torch.nn.Conv2d))
                self.assertEqual(conv.weight[:, 3].count_nonzero().item(), 0)
                torch.testing.assert_close(fused(x), rgb, atol=1e-4, rtol=1e-4)

    @patch("builtins.print")
    def test_train_and_reload(self, _print):
        cases = [(model, variant) for model in MODELS for variant in ("rgb", "rgb_s")]
        for model, variant in cases + [("segformer_b2", "rgb_s_noalign")]:
            runs = self.root / f"{model}_{variant}"
            with patch("sys.argv", ["train", "--config", str(self.root / "test.yaml"), "--data-root",
                                    str(self.root), "--runs-root", str(runs), "--model", model,
                                    "--variant", variant, "--device", "cpu"]):
                fit()
            run, = runs.iterdir()
            log = run / "metrics.json"
            self.assertNotIn("test", json.loads(log.read_text()))
            with self.assertRaisesRegex(ValueError, "no completed"):
                list(rows(run))
            with patch("sys.argv", ["eval", str(run), "--device", "cpu", "--save-masks"]):
                score_run()
                with self.assertRaisesRegex(ValueError, "untested"):
                    score_run()
            result = json.loads(log.read_text())
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(len(list((run / "predictions").glob("*.png"))), 2)
            self.assertEqual(result["test"]["overall"]["frames"], 2)
            self.assertGreater(result["test"]["overall"]["ms_per_frame"], 0)
            self.assertEqual(result["test"]["overall"]["s_ms"] == 0, variant == "rgb")
            output = list(rows(run))
            self.assertEqual(len(output), 4)
            self.assertIn(f"(runs/{run.name}/)", output[0])
            self.assertIn("| V03 |", output[-1])


if __name__ == "__main__":
    unittest.main()
