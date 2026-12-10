#!/usr/bin/env python3
"""Compare the challenge methods on one 30% mock test split."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from data_preprocessing import (
    DataLoader,
    DataPaths,
    PreprocessConfig,
    Preprocessor,
    clean_target,
)
from main import holdout_split_ids, to_structured_y
from models import (
    ModelRanges,
    estimate_weights,
    fit_all_models,
    ipcw_cindex,
    tune_random_search,
)

SEED = 42
TEST_FRACTION = 0.30
TAU_YEARS = 7.0
CV_FOLDS = 5
TUNING_ITERATIONS = 3
TARGET_COLUMNS = ["OS_STATUS", "OS_YEARS"]


def main_pipeline_risks(train, test, mol_train, mol_test):
    """Fit the original Cox, forest, boosting and weighted ensemble methods."""
    clinical_train = train.drop(columns=TARGET_COLUMNS)
    preprocessor = Preprocessor(PreprocessConfig(kbest_k=20))
    preprocessor.fit(clinical_train, mol_train, y_proxy=train["OS_YEARS"].to_numpy())
    x_train = preprocessor.transform(clinical_train, mol_train)
    y_train = to_structured_y(train)
    event = y_train["event"]

    # Use the original random search with a small budget for the project figure.
    ranges = ModelRanges(
        tau_years=TAU_YEARS,
        random_state=SEED,
        cv_splits=CV_FOLDS,
        tuning_iters=TUNING_ITERATIONS,
        n_jobs=1,
        rsf_n_estimators=50,
        gb_n_estimators_min=50,
        gb_n_estimators_max=100,
    )
    candidate, _ = tune_random_search(ranges, x_train, y_train, event)
    weights = estimate_weights(ranges, x_train, y_train, event, candidate)
    models = fit_all_models(ranges, candidate, x_train, y_train)

    x_test = preprocessor.transform(test, mol_test)
    cox_test = models.cox.predict_risk(x_test, alpha_target=candidate.cox_alpha)
    forest_test = models.rsf.predict_risk(x_test)
    boosting_test = models.gb.predict_risk(x_test)

    # Apply the weighted z-score blend with centers and scales from training risks.
    blend = np.zeros(len(test))
    for name, risk_train, risk_test in (
        (
            "cox",
            models.cox.predict_risk(x_train, alpha_target=candidate.cox_alpha),
            cox_test,
        ),
        ("rsf", models.rsf.predict_risk(x_train), forest_test),
        ("gb", models.gb.predict_risk(x_train), boosting_test),
    ):
        normalized_risk = (risk_test - risk_train.mean()) / (risk_train.std() + 1e-12)
        blend += weights[name] * normalized_risk

    return {
        "Cox elastic net": cox_test,
        "Random survival forest": forest_test,
        "Gradient boosting survival": boosting_test,
        "Weighted ensemble": blend,
    }


def save_plot(scores, train_count, test_count, output):
    """Write a labeled bar plot with a common 0–1 scale."""
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    colors = ["#466D88"] * 3 + ["#23796D"]
    bars = ax.barh(list(scores), list(scores.values()), color=colors, height=0.56)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel=f"IPCW concordance index at {TAU_YEARS:g} years")
    ax.set_title(
        f"Myeloid leukemia survival prediction\n"
        f"Mock test set · {test_count:,} held-out patients · {train_count:,} training patients",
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
            f"{score:.3f}",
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
        "--output", type=Path, default=PROJECT_DIR / "docs" / "performance_comparison.png"
    )
    args = parser.parse_args()

    # The original mutual-information selector uses NumPy's global generator.
    np.random.seed(SEED)
    paths = DataPaths(args.data_dir)
    loader = DataLoader()
    clinical = loader.read_clinical(paths.clinical_train()).drop_duplicates(subset="ID")
    molecular = loader.read_molecular(paths.molecular_train())
    target = clean_target(loader.read_target(paths.target_train()))
    labeled = clinical.merge(target, on="ID", how="inner", validate="one_to_one")
    train_ids, test_ids = holdout_split_ids(
        labeled["ID"].to_numpy(), labeled["OS_STATUS"].to_numpy(), TEST_FRACTION, SEED
    )
    train = labeled[labeled["ID"].isin(train_ids)]
    test = labeled[labeled["ID"].isin(test_ids)]
    mol_train = molecular[molecular["ID"].isin(train_ids)]
    mol_test = molecular[molecular["ID"].isin(test_ids)]
    test_features = test.drop(columns=TARGET_COLUMNS)

    print(
        f"Fitting on {len(train):,} patients and holding out {len(test):,} for scoring.",
        flush=True,
    )
    risks = main_pipeline_risks(train, test_features, mol_train, mol_test)

    y_train, y_test = to_structured_y(train), to_structured_y(test)
    scores = {
        method: ipcw_cindex(y_train, y_test, risk, TAU_YEARS)
        for method, risk in risks.items()
    }
    save_plot(scores, len(train), len(test), args.output)
    for method, score in scores.items():
        print(f"{method}: {score:.4f}")
    print(f"Saved the mock test comparison to {args.output}")


if __name__ == "__main__":
    main()
