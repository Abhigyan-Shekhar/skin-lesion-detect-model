import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import benchmark_backbones


class BenchmarkTests(unittest.TestCase):
    def run_case(self, scores, expected_order):
        events = []

        def train(config, *args):
            return {"config": config, "model": Mock(), "device": "cpu"}

        def evaluate(bundle, split, out_dir):
            name = bundle["config"]["model_name"]
            events.append((name, split))
            score = scores[name] if split == "val" else 0.25
            return {"recall_first_score": score}

        with TemporaryDirectory() as tmp, patch.dict(
            sys.modules, recall_training=SimpleNamespace(train_v3=train)
        ), patch.object(benchmark_backbones, "evaluate_split", evaluate):
            root = Path(tmp)
            _, winner = benchmark_backbones.run_benchmark(
                {"train_csv": "train", "val_csv": "val"}, list(scores), root
            )
            first = expected_order[0]
            self.assertEqual(events, [(name, "val") for name in scores] + [(first, "test")])
            self.assertEqual(winner["config"]["model_name"], first)
            comparison = pd.read_csv(root / "benchmark_comparison.csv")
            self.assertEqual(comparison.model_name.tolist(), expected_order)
            self.assertEqual(set(comparison.split), {"val"})
            summary = json.loads((root / "benchmark_summary.json").read_text())
            self.assertEqual(summary["best_model"], first)
            self.assertEqual(summary["selection_split"], "val")
            self.assertEqual(summary["test_metrics"]["recall_first_score"], 0.25)

    def test_only_validation_winner_reaches_test_set(self):
        self.run_case({"first": 0.4, "second": 0.8}, ["second", "first"])

    def test_tied_validation_score_keeps_first_backbone(self):
        self.run_case({"first": 0.8, "second": 0.8}, ["first", "second"])
