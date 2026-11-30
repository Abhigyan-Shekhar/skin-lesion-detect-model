from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark backbones for 3-way recall-first training.")
    parser.add_argument("--config", default="configs/backbone_benchmark_3way.yaml")
    return parser.parse_args()


def evaluate_split(bundle, split, out_dir):
    from dataset import DermatologyDataset, build_transforms
    from recall_training import evaluate_full_v3
    from torch.utils.data import DataLoader

    config = bundle["config"]
    dataset = DermatologyDataset(
        csv_path=config[f"{split}_csv"], image_dir=config["image_dir"],
        image_column=bundle["image_column"], label_column=bundle["label_column"],
        class_to_idx=bundle["class_to_idx"],
        transform=build_transforms(int(config["image_size"]), train=False),
    )
    loader = DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=False,
                        num_workers=int(config.get("num_workers", 2)))
    return evaluate_full_v3(
        bundle["model"], loader, bundle["class_names"], bundle["image_column"],
        bundle["temperature"], bundle["device"], out_dir, tag=split, thresholds=bundle["thresholds"],
    )


def run_benchmark(base_config, models, output_root):
    from recall_training import train_v3

    output_root = Path(output_root)
    rows = []
    best_bundle = None
    best_score = float("-inf")
    for name in models:
        config = dict(base_config, model_name=name)
        out_dir = output_root / f"model_{name}"
        bundle = train_v3(config, out_dir, config["train_csv"], config["val_csv"], config.get("label_column"))
        metrics = evaluate_split(bundle, "val", out_dir)
        rows.append({"model_name": name, "split": "val",
                     **{key: value for key, value in metrics.items() if isinstance(value, float)}})
        if metrics["recall_first_score"] > best_score:
            best_score = metrics["recall_first_score"]
            best_bundle = bundle
            best_bundle["model"].cpu()
        del bundle

    if best_bundle is None:
        raise ValueError("No backbone produced a validation score.")
    comparison = pd.DataFrame(rows).sort_values("recall_first_score", ascending=False, kind="stable")
    comparison.to_csv(output_root / "benchmark_comparison.csv", index=False)
    name = best_bundle["config"]["model_name"]
    best_dir = output_root / f"model_{name}"
    best_bundle["model"].to(best_bundle["device"])
    test_metrics = evaluate_split(best_bundle, "test", best_dir)
    write_json(output_root / "benchmark_summary.json", {
        "best_model": name, "selection_split": "val", "test_metrics": test_metrics,
    })
    write_json(output_root / "best_model.json", {"model_name": name, "output_dir": str(best_dir)})
    return comparison, best_bundle


def main() -> None:
    from utils import read_yaml

    config = read_yaml(parse_args().config)
    comparison, _ = run_benchmark(config, config.get("models", ["convnext_tiny"]),
                                  config.get("output_dir", "outputs_v3"))
    print(comparison)


if __name__ == "__main__":
    main()
