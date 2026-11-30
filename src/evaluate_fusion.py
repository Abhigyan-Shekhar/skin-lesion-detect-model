from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from coarse_fusion import predict_coarse_label
from history_simulator import aligned_fusion_histories
from metrics import compute_epoch_metrics
from utils import DISCLAIMER_TEXT, write_json


def probs_row_from_vector(probs: np.ndarray, class_names: list[str]) -> dict[str, float]:
    return {name: float(probs[i]) for i, name in enumerate(class_names)}


def run_fusion_experiments(
    model: torch.nn.Module,
    test_loader: DataLoader,
    test_df: pd.DataFrame,
    class_names: list[str],
    device: torch.device,
    temperature: float,
    output_dir: str | Path,
    alpha: float = 0.6,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    model.eval()
    T = max(float(temperature), 0.05)

    image_prob_rows: list[dict[str, float]] = []
    y_true: list[str] = []
    image_preds: list[int] = []
    image_ids: list[str] = []
    image_column = test_loader.dataset.image_column
    if alpha is None or not 0 <= alpha <= 1:
        raise ValueError("Set alpha in advance or tune it on validation data, not the test set.")

    with torch.no_grad():
        for images, labels, metadata in tqdm(test_loader, desc="Fusion eval", leave=False):
            image_ids.extend(str(image_id) for image_id in metadata[image_column])
            images = images.to(device)
            logits = model(images).cpu()
            probs = torch.softmax(logits / T, dim=1).numpy()
            for i in range(len(labels)):
                row_probs = probs_row_from_vector(probs[i], class_names)
                image_prob_rows.append(row_probs)
                true_idx = int(labels[i].item())
                y_true.append(class_names[true_idx])
                image_preds.append(int(probs[i].argmax()))

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    y_idx = [class_to_idx[y] for y in y_true]

    metrics_a = compute_epoch_metrics(y_idx, image_preds, class_names=class_names)

    oracle, observed = aligned_fusion_histories(test_df, image_column, image_ids)

    def evaluate_history(histories):
        predictions = [class_to_idx[predict_coarse_label(p, a, alpha)[0]]
                       for p, a in zip(image_prob_rows, histories, strict=True)]
        return compute_epoch_metrics(y_idx, predictions, class_names=class_names)

    metrics_b = evaluate_history(oracle)
    observed_rows = sum(bool(a) for a in observed)
    metrics_c = evaluate_history(observed) if observed_rows else None
    oracle_rows = sum(bool(a) for a in oracle)

    lift = {
        "experiment_A_image_only": metrics_a,
        "experiment_B_image_plus_oracle_history": metrics_b,
        "experiment_C_image_plus_partial_history": metrics_c,
        "delta_macro_recall_B_minus_A": metrics_b["macro_recall"] - metrics_a["macro_recall"],
        "delta_macro_recall_C_minus_A": metrics_c["macro_recall"] - metrics_a["macro_recall"] if metrics_c else None,
        "experiment_C_status": "evaluated" if observed_rows else "not_measured_no_observed_history",
        "rows_with_observed_history": observed_rows,
        "delta_urgent_recall_B_minus_A": (
            (metrics_b.get("referral_urgent_recall") or 0.0)
            - (metrics_a.get("referral_urgent_recall") or 0.0)
        ),
        "fusion_alpha": alpha,
        "simulation_coverage": {"total_rows": len(oracle), "rows_with_simulated_answers": oracle_rows,
                                "coverage_fraction": round(oracle_rows / len(oracle), 4)},
        "oracle_note": "B uses reference diagnosis text. It is not evidence of real history benefit.",
        "disclaimer": DISCLAIMER_TEXT,
    }
    write_json(output_dir / "metrics" / "fusion_lift.json", lift)

    summary_df = pd.DataFrame(
        [
            {"experiment": "A_image_only", **{k: v for k, v in metrics_a.items() if isinstance(v, float)}},
            {"experiment": "B_oracle_history", **{k: v for k, v in metrics_b.items() if isinstance(v, float)}},
            {"experiment": "C_observed_history", "status": lift["experiment_C_status"],
             **{k: v for k, v in (metrics_c or {}).items() if isinstance(v, float)}},
        ]
    )
    summary_df.to_csv(output_dir / "metrics" / "fusion_comparison.csv", index=False)
    return lift
