#!/usr/bin/env python3
"""Compare training-data changes before scoring the 30% mock test split."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from data_preprocessing import DataLoader, DataPaths, PreprocessConfig, Preprocessor, clean_target
from main import holdout_split_ids, to_structured_y
from models import CandidateParams, ModelRanges, fit_all_models, ipcw_cindex

SEED = 42
N_SPLITS = 3
N_REPEATS = 2
TEST_FRACTION = 0.30
WEIGHT_FOLDS = 2
MODEL_NAMES = ("cox", "rsf", "gb")

# Fix model settings across variants to isolate changes to the training data.
RANGES = ModelRanges(rsf_n_estimators=24, n_jobs=1)
CANDIDATE = CandidateParams(
    cox_alpha=0.01,
    cox_l1_ratio=0.25,
    rsf_min_samples_split=12,
    rsf_min_samples_leaf=10,
    gb_n_estimators=40,
    gb_learning_rate=0.05,
    gb_max_depth=2,
    gb_subsample=0.8,
)

BASELINE = "Observed-time selection"
baseline_config = PreprocessConfig(kbest_k=20, selection_random_state=SEED)
VARIANTS = {
    BASELINE: baseline_config,
    "Cox feature selection": replace(baseline_config, kbest_method="cox"),
    "No supervised selection": replace(baseline_config, kbest_k=None),
    "Missingness indicators": replace(baseline_config, add_missing_indicators=True),
    "Rare-gene pooling": replace(baseline_config, min_gene_patients=5),
    "Combined Cox, missingness and pooling": replace(
        baseline_config, kbest_method="cox", add_missing_indicators=True, min_gene_patients=5
    ),
}


def predict_components(config, clinical, molecular, outcomes, train, evaluate):
    """Fit feature construction and all three models on one training fold."""
    train_clinical = clinical.iloc[train]
    evaluate_clinical = clinical.iloc[evaluate]
    train_molecular = molecular[molecular["ID"].isin(train_clinical["ID"])]
    evaluate_molecular = molecular[molecular["ID"].isin(evaluate_clinical["ID"])]

    preprocess = Preprocessor(config).fit(
        train_clinical,
        train_molecular,
        y_proxy=outcomes["time"][train],
        y_survival=outcomes[train],
    )
    x_train = preprocess.transform(train_clinical, train_molecular)
    x_evaluate = preprocess.transform(evaluate_clinical, evaluate_molecular)
    # Keep the common Cox fit numerically stable across sparse feature sets.
    scaler = StandardScaler().fit(x_train)
    x_train = np.clip(scaler.transform(x_train), -8, 8)
    x_evaluate = np.clip(scaler.transform(x_evaluate), -8, 8)
    models = fit_all_models(RANGES, CANDIDATE, x_train, outcomes[train])

    def predict(x):
        return np.column_stack(
            (
                models.cox.predict_risk(x, alpha_target=CANDIDATE.cox_alpha),
                models.rsf.predict_risk(x),
                models.gb.predict_risk(x),
            )
        )

    return predict(x_train), predict(x_evaluate)


def evaluate_variant(config, clinical, molecular, outcomes, train, evaluate):
    """Learn weights within training data and score a disjoint evaluation fold."""
    splitter = StratifiedKFold(n_splits=WEIGHT_FOLDS, shuffle=True, random_state=SEED)
    component_scores = []
    for fit_idx, weight_idx in splitter.split(train, outcomes["event"][train]):
        fit, weight = train[fit_idx], train[weight_idx]
        _, predictions = predict_components(config, clinical, molecular, outcomes, fit, weight)
        component_scores.append(
            [
                ipcw_cindex(outcomes[fit], outcomes[weight], risk, RANGES.tau_years)
                for risk in predictions.T
            ]
        )

    # Match the submission's weighting rule from the individual model CV scores.
    raw_weights = np.maximum(np.mean(component_scores, axis=0) - 0.5, 1e-3)
    weights = raw_weights / raw_weights.sum()
    train_risk, evaluate_risk = predict_components(
        config, clinical, molecular, outcomes, train, evaluate
    )
    normalized_risk = (evaluate_risk - train_risk.mean(axis=0)) / (
        train_risk.std(axis=0) + 1e-12
    )
    return {
        **{
            model: ipcw_cindex(outcomes[train], outcomes[evaluate], risk, RANGES.tau_years)
            for model, risk in zip(MODEL_NAMES, evaluate_risk.T)
        },
        "weighted_ensemble": ipcw_cindex(
            outcomes[train], outcomes[evaluate], normalized_risk @ weights, RANGES.tau_years
        ),
        "weights": dict(zip(MODEL_NAMES, weights.tolist())),
    }


def evaluate_development_fold(fold, clinical, molecular, outcomes, train, evaluate):
    results = {}
    for name, config in VARIANTS.items():
        results[name] = evaluate_variant(config, clinical, molecular, outcomes, train, evaluate)
        score = results[name]["weighted_ensemble"]
        print(f"Development fold {fold} · {name} · {score:.4f}", flush=True)
    return results


def summarize_development(fold_results):
    baseline_scores = np.array(
        [fold[BASELINE]["weighted_ensemble"] for fold in fold_results]
    )
    summary = {}
    for name in VARIANTS:
        scores = np.array([fold[name]["weighted_ensemble"] for fold in fold_results])
        deltas = scores - baseline_scores
        summary[name] = {
            "mean_weighted_ensemble": float(scores.mean()),
            "mean_cox": float(np.mean([fold[name]["cox"] for fold in fold_results])),
            "mean_paired_delta": float(deltas.mean()),
            "folds_beating_baseline": int(np.sum(deltas > 0)),
            "folds": [fold[name] for fold in fold_results],
        }
    return summary


def load_mock_split(data_dir):
    """Load the labeled inputs and reproduce the patient-level 70/30 split."""
    paths = DataPaths(data_dir)
    loader = DataLoader()
    raw_clinical = loader.read_clinical(paths.clinical_train()).drop_duplicates("ID")
    target = clean_target(loader.read_target(paths.target_train()))
    labeled = raw_clinical.merge(target, on="ID", validate="one_to_one")
    outcomes = to_structured_y(labeled)
    clinical = labeled.drop(columns=["OS_STATUS", "OS_YEARS"])
    molecular = loader.read_molecular(paths.molecular_train())

    development_ids, mock_test_ids = holdout_split_ids(
        labeled["ID"].to_numpy(), outcomes["event"], TEST_FRACTION, SEED
    )
    development = np.flatnonzero(clinical["ID"].isin(development_ids))
    mock_test = np.flatnonzero(clinical["ID"].isin(mock_test_ids))
    return clinical, molecular, outcomes, development, mock_test


def evaluate_mock_test(clinical, molecular, outcomes, development, mock_test, jobs):
    """Score every configuration on the same held-out patients."""
    scores = Parallel(n_jobs=jobs, prefer="processes")(
        delayed(evaluate_variant)(config, clinical, molecular, outcomes, development, mock_test)
        for config in VARIANTS.values()
    )
    results = dict(zip(VARIANTS, scores))
    for name, result in results.items():
        print(f"{name}: mock test ensemble {result['weighted_ensemble']:.4f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_DIR / "docs" / "training_comparison.json"
    )
    parser.add_argument("--jobs", type=int, default=1, help="Parallel evaluation jobs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    clinical, molecular, outcomes, development, mock_test = load_mock_split(args.data_dir)
    print(f"Development: {len(development)} patients. Mock test: {len(mock_test)} patients.", flush=True)

    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    development_folds = splitter.split(development, outcomes["event"][development])
    fold_results = Parallel(n_jobs=args.jobs, prefer="processes")(
        delayed(evaluate_development_fold)(
            fold, clinical, molecular, outcomes, development[train], development[evaluate]
        )
        for fold, (train, evaluate) in enumerate(development_folds, start=1)
    )
    summary = summarize_development(fold_results)

    # Require a higher mean and a majority of paired improvements before advancing.
    eligible = [
        name for name, scores in summary.items()
        if scores["mean_paired_delta"] > 0
        and scores["folds_beating_baseline"] > len(fold_results) / 2
    ]
    chosen = max(eligible, key=lambda name: summary[name]["mean_weighted_ensemble"], default=BASELINE)
    for name, scores in summary.items():
        print(f"{name}: mean development ensemble {scores['mean_weighted_ensemble']:.4f}", flush=True)
    print(f"Selected using development folds: {chosen}", flush=True)

    # Score the mock test only after recording the development-based selection.
    mock_results = evaluate_mock_test(
        clinical, molecular, outcomes, development, mock_test, args.jobs
    )

    report = {
        "seed": SEED,
        "tau_years": RANGES.tau_years,
        "patients": {"development": len(development), "mock_test": len(mock_test)},
        "development_folds": N_SPLITS,
        "development_repeats": N_REPEATS,
        "weight_folds": WEIGHT_FOLDS,
        "model_settings": {**asdict(CANDIDATE), "rsf_n_estimators": RANGES.rsf_n_estimators},
        "development": summary,
        "selected": chosen,
        "mock_test": mock_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
