from pathlib import Path
import hashlib
import json
import unittest
import numpy as np
import torch
import yaml
from evaluation.inference import ROOT, build, load_model, predict, tensor
from evaluation.metrics import summarize
from nautilus_training.config import validate_config


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text())["models"]
        cls.x = np.random.default_rng(42).normal(0, .1, (1,42,100,3)).astype("float32")

    def test_configs(self):
        configs = list((ROOT / "configs").glob("*/*.yaml"))
        self.assertEqual(len(configs), 16)
        for path in configs:
            cfg = yaml.safe_load(path.read_text())
            validate_config(cfg, sweep="search" in cfg)
            if path.parent.name == "final":
                self.assertEqual(cfg["training"]["seed"], int(path.stem.split("-")[1]))
                self.assertEqual(cfg["data"]["factory"], "nautilus_training.act_data:full_dev")

    def test_source_snapshot(self):
        for line in (ROOT / "training/source.sha256").read_text().splitlines():
            checksum, filename = line.split()
            self.assertEqual(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest(), checksum)

    def test_preprocessing(self):
        self.assertEqual(tuple(tensor(self.x, "cpu").shape), (1,42,3,100))
        with self.assertRaises(ValueError):
            tensor(self.x[:, :40], "cpu")
        with self.assertRaises(ValueError):
            tensor(self.x * np.nan, "cpu")

    def test_participant_weighting(self):
        y = np.tile([0, 1], (3, 21))
        pred = y.copy()
        pred[2] = 1 - y[2]
        res = summarize(y, pred, ["a", "a", "b"])
        self.assertAlmostEqual(res["subject_metrics"]["ba"]["mean"], .5)
        self.assertAlmostEqual(res["pooled"]["ba"], 2/3)
        self.assertEqual(res["confusion"], [[42, 21], [21, 42]])

    def test_seed_choice(self):
        runs = json.loads((ROOT/"results/test/test12-summary.json").read_text())["runs"]
        self.assertEqual(len(runs), 12)
        for k,m in self.manifest.items():
            rows = [r for r in runs if r["run"].startswith("act7-dev-"+k+"-")]
            self.assertEqual(len(rows), 3)
            winner = max(rows, key=lambda r:r["subject_pct"]["ba"])
            self.assertEqual(m["training_checkpoint_sha256"], winner["checkpoint_sha256"])
            self.assertEqual(m["seed"], int(winner["run"].split("-")[-2]))

    def test_shapes(self):
        for k,m in self.manifest.items():
            net = build(k).eval()
            self.assertEqual(sum(p.numel() for p in net.parameters()), m["parameters"])
            y = predict(net, self.x)
            self.assertEqual(y.shape, (1,42,2))
            np.testing.assert_allclose(y.sum(-1), 1, atol=1e-6)

    def test_release_weights(self):
        if not all((ROOT/"checkpoints"/m["file"]).is_file() for m in self.manifest.values()):
            self.skipTest("Download the four v1.0.0 weights first")
        for k in self.manifest:
            model = load_model(k)
            y = predict(model, self.x)
            self.assertEqual(y.shape, (1,42,2))
            np.testing.assert_allclose(y.sum(-1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
