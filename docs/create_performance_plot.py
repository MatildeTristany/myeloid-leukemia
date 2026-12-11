#!/usr/bin/env python3
"""Plot the four mock test scores for the selected training configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from matplotlib.transforms import blended_transform_factory

from compare_training import PROJECT_DIR, RANGES, VARIANTS, evaluate_variant, load_mock_split

MODEL_LABELS = {
    "cox": "Cox elastic net",
    "rsf": "Random survival forest",
    "gb": "Gradient boosting survival",
    "weighted_ensemble": "Weighted ensemble",
}


def save_plot(scores, output):
    """Write a labeled bar plot with a common 0–1 scale."""
    background = "#F8FAFC"
    ink = "#152638"
    muted = "#485B6D"
    bar_color = "#55738E"
    ensemble_color = "#087A70"
    ensemble_label = MODEL_LABELS["weighted_ensemble"]
    left_margin = 0.06
    right_margin = 0.94

    fig, ax = plt.subplots(figsize=(9.5, 4.35), facecolor=background)
    fig.subplots_adjust(left=0.33, right=0.84, top=0.79, bottom=0.21)
    fig.text(
        left_margin, 0.93, "Mock test performance",
        va="top", fontsize=24, fontweight="bold", color=ink, fontfamily="DejaVu Sans",
    )
    ax.set_facecolor(background)
    ax.set(xlim=(0, 1), ylim=(len(scores) - 0.5, -0.5))
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    ax.set_xlabel(
        f"IPCW concordance index at {RANGES.tau_years:g} years",
        labelpad=11, fontsize=11, color=muted, fontfamily="DejaVu Sans",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9E2EA", linewidth=0.8)
    ax.tick_params(axis="x", length=0, pad=8, labelsize=10, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)

    rows = range(len(scores))
    colors = [ensemble_color if name == ensemble_label else bar_color for name in scores]
    ax.barh(rows, list(scores.values()), color=colors, height=0.40)
    text_position = blended_transform_factory(fig.transFigure, ax.transData)
    for row, (name, score) in enumerate(scores.items()):
        is_ensemble = name == ensemble_label
        text_color = "#096259" if is_ensemble else ink
        ax.text(
            left_margin, row, name, transform=text_position,
            va="center", fontsize=12.5, color=text_color,
            fontweight="bold" if is_ensemble else "medium", fontfamily="DejaVu Sans",
        )
        ax.text(
            right_margin, row, f"{score:.4f}", transform=text_position,
            ha="right", va="center", fontsize=13, color=text_color,
            fontweight="bold", fontfamily="DejaVu Sans",
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor=background)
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
    save_plot(scores, args.output)
    for method, score in scores.items():
        print(f"{method}: {score:.4f}")
    print(f"Saved the mock test comparison to {args.output}")


if __name__ == "__main__":
    main()
