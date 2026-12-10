import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.reproduce import METRICS, NAMES, aggregate, compact, plan, write_reports
from training.workflow import ROOT, read, run_one


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.reference = read(ROOT / "results/test/test12-summary.json")
        self.runs = self.reference["runs"]
        for row in self.runs:
            row["run"] = row["run"].removeprefix("act7-dev-").removesuffix("-1208")

    def test_published_summary(self):
        configs = plan(Path("data"))
        self.assertEqual(list(configs), NAMES)
        for row in self.runs:
            self.assertEqual(configs[row["run"]]["training"]["epochs"], row["epoch"])
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            write_reports(output, self.runs[::-1])
            report = read(output / "test12-summary.json")
            with (output / "test12-summary.csv").open() as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 4)
            for model, ref, table in zip(report["models"], self.reference["models"], csv_rows):
                self.assertEqual(model["model"], ref["model"])
                for key in METRICS:
                    for i, stat in enumerate(("mean", "sd")):
                        expected = ref["mean_sd_pct"][key][i]
                        self.assertAlmostEqual(model["mean_sd_pct"][key][i], expected, places=10)
                        self.assertAlmostEqual(float(table[f"{key}_{stat}_pct"]), expected, places=10)

    def test_reject_incomplete_duplicate_or_mixed_runs(self):
        for runs in (self.runs[:-1], self.runs[:-1] + [self.runs[0]],
                     self.runs[:-1] + [dict(self.runs[-1], test_sha256="other")]):
            with self.assertRaises(ValueError):
                aggregate(runs)

    @patch("training.workflow.invoke")
    def test_completed_fit_is_reused_and_checked(self, invoke):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            row = self.runs[0]
            name = row["run"]
            cfg = plan(output)[name]
            run = output / "runs" / name
            run.mkdir(parents=True)
            (run / "config.json").write_text(json.dumps(dict(command="train", config=cfg)))
            summary = dict(ok=True, final_checkpoint_sha256=row["checkpoint_sha256"],
                           metrics={"epoch": row["epoch"]})
            (run / "summary.json").write_text(json.dumps(summary))
            stats = {k: dict(mean=v / 100, n=213) for k, v in row["subject_pct"].items()}
            result = dict(row, split="test", seed=42, subject_metrics=stats, participant_metrics=[{}],
                          class_order=["sitting", "not_sitting"])
            (run / "test-summary.json").write_text(json.dumps(result))
            for only in (True, False):
                saved = run_one(name, cfg, output, output, summarize_only=only)
                public = compact(saved, row["test_sha256"])
                self.assertNotIn("participant_metrics", public)
                self.assertAlmostEqual(public["subject_pct"]["ba"], row["subject_pct"]["ba"])
            result["checkpoint_sha256"] = "unrelated"
            (run / "test-summary.json").write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                run_one(name, cfg, output, output)
            invoke.assert_not_called()
