#!/usr/bin/env python3
"""Plot the four mock test scores for the selected training configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from compare_training import PROJECT_DIR, RANGES, VARIANTS, evaluate_variant, load_mock_split

MODEL_LABELS = {
    "cox": "Cox elastic net",
    "rsf": "Random survival forest",
    "gb": "Gradient boosting survival",
    "weighted_ensemble": "Weighted ensemble",
}


def save_plot(scores, configuration, train_count, test_count, output):
    """Write a labeled bar plot with a common 0–1 scale."""
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    colors = ["#466D88"] * 3 + ["#23796D"]
    bars = ax.barh(list(scores), list(scores.values()), color=colors, height=0.56)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel=f"IPCW concordance index at {RANGES.tau_years:g} years")
    ax.set_title(
        f"Myeloid leukemia survival prediction\n"
        f"Mock test set · {test_count:,} held-out patients · {train_count:,} training patients\n"
        f"{configuration}",
        loc="left",
        pad=14,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce2e8")
    ax.tick_params(axis="both", length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for bar, score in zip(bars, scores.values()):
        ax.text(
            score - 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}",
            color="white",
            ha="right",
            va="center",
            fontweight="bold",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument(
        "--comparison", type=Path, default=PROJECT_DIR / "docs" / "training_comparison.json",
        help="Training comparison report that records the selected configuration",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_DIR / "docs" / "mock_test_performance.png"
    )
    args = parser.parse_args()

    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    configuration = comparison["selected"]
    clinical, molecular, outcomes, development, mock_test = load_mock_split(args.data_dir)
    print(
        f"{configuration} · {len(development):,} training and {len(mock_test):,} mock test patients",
        flush=True,
    )
    result = evaluate_variant(
        VARIANTS[configuration], clinical, molecular, outcomes, development, mock_test
    )
    scores = {label: result[model] for model, label in MODEL_LABELS.items()}
    save_plot(scores, configuration, len(development), len(mock_test), args.output)
    for method, score in scores.items():
        print(f"{method}: {score:.4f}")
    print(f"Saved the mock test comparison to {args.output}")


if __name__ == "__main__":
    main()
