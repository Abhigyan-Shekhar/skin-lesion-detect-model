# Run EfficientNet-B0 on Colab

Goal: compare v3's held-out, image-only test accuracy with the previous 14.56%. The last observed T4 run reached epoch 1; no test score was observed.

1. [Open the v3 notebook](https://colab.research.google.com/github/Abhigyan-Shekhar/skin-lesion-detect-model/blob/v3/notebooks/train_main_class_v3_colab.ipynb) in a fresh Colab runtime. Select **Runtime > Change runtime type > T4 GPU**. Leave both `RUN_FULL_BACKBONE_BENCHMARK` and `RUN_H2O_BENCHMARK` set to `False`.
2. Run sections 1 through 5 **individually**, not Run all. Mount the Drive account with the dataset when prompted. The cache is under `MyDrive/derm-opd-triage/data/raw/`: the notebook expects `METADATA/Skin_Metadata.csv` and the image files under `DATASET/`.
3. Stop if section 5 does not report **Missing image files: 0**. Our cache had 5,450 metadata rows and 62 missing image references. The "Using existing Drive dataset cache" message only confirms that some images exist. Look at `outputs/metrics/metadata_summary.json` in the runtime for example missing paths. Check filename spelling, case and subfolders, then restore missing originals from the [source dataset](https://doi.org/10.7910/DVN/W7OUZM). Rerun section 5. If the originals cannot be recovered, report the blocker; do not silently drop test rows or change the split.
4. Run sections 6 through 8 in order. Keep the seed, split and training config unchanged. Check that the epoch banner says `efficientnet_b0` and wait for `Evaluation_test`. The displayed comparison table is validation, not test. The fusion and H2O sections are not needed for this comparison.
5. In a new code cell, run the snippet below. Download `outputs_v3/benchmark_summary.json` from the Colab Files pane before disconnecting: the notebook writes this file to the runtime, not Drive. Share the summary, not images or patient metadata.

```python
import json
from pathlib import Path

summary = json.loads(Path("outputs_v3/benchmark_summary.json").read_text())
assert summary["best_model"] == "efficientnet_b0"
m = summary["test_metrics"]
acc = m["accuracy"]
print(f"Held-out test accuracy: {acc:.2%}")
print(f"Beat 14.56%: {acc > 0.1456} ({100 * (acc - 0.1456):+.2f} percentage points)")
print(f"Majority baseline: {m['majority_baseline_accuracy']:.2%}")
print(f"Macro F1: {m['macro_f1']:.3f}; urgent recall: {m['referral_urgent_recall']:.2%}")
```
