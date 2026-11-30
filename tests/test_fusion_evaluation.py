import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "sklearn", "tqdm")),
                     "requires the training dependencies")
class FusionEvaluationTests(unittest.TestCase):
    def test_observed_history_is_optional_and_paired(self):
        import torch
        from torch.utils.data import DataLoader, Dataset

        from evaluate_fusion import run_fusion_experiments
        from label_groups import COARSE_CLASS_NAMES

        class Samples(Dataset):
            image_column = "image"

            def __len__(self):
                return 3

            def __getitem__(self, index):
                return torch.eye(3)[index], index, {"image": str(index)}

        frame = pd.DataFrame({"image": ["2", "0", "1"], "Diagnosis": ["melanoma", "tinea", "eczema"]})
        loader = DataLoader(Samples(), batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            def evaluate(metadata):
                return run_fusion_experiments(torch.nn.Identity(), loader, metadata,
                                              list(COARSE_CLASS_NAMES), torch.device("cpu"), 1.0, tmp)

            result = evaluate(frame)
            self.assertEqual(result["experiment_A_image_only"]["accuracy"], 1)
            self.assertIsNone(result["experiment_C_image_plus_partial_history"])
            self.assertIsNone(result["delta_macro_recall_C_minus_A"])
            result = evaluate(frame.assign(observed_fever=["not sure", False, None]))
            self.assertEqual(result["experiment_C_status"], "evaluated")
            self.assertEqual(result["rows_with_observed_history"], 1)
            stored = json.loads((Path(tmp) / "metrics" / "fusion_lift.json").read_text())
            self.assertEqual(stored["experiment_C_image_plus_partial_history"]["accuracy"], 1)
