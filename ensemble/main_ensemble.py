#!/usr/bin/env python3
"""
Enhanced ensemble-only pipeline for survival analysis.

This pipeline includes:
1. Advanced data cleaning and imputation
2. Feature engineering with optimal encoding
3. Multi-method feature selection
4. Dimensionality reduction
5. Fine-tuned ensemble model with cross-validation

Run with:
    python ensemble/main_ensemble.py --data_dir data
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_preprocessing import DataLoader, DataPaths, clean_target
from ensemble.data_cleaner import DataCleaner
from ensemble.ensemble_tuner import EnsembleTuner
from ensemble.feature_engineer import FeatureEngineer
from ensemble.feature_selector import FeatureSelector


def to_structured_y(target_df: pd.DataFrame) -> np.ndarray:
    """Convert target DataFrame to structured array."""
    event = target_df["OS_STATUS"].astype(bool).to_numpy()
    time = target_df["OS_YEARS"].astype(float).to_numpy()
    y = np.zeros(len(event), dtype=[("event", "?"), ("time", "<f8")])
    y["event"] = event
    y["time"] = time
    return y


def risk_to_unit_interval(risk: np.ndarray) -> np.ndarray:
    """Map risk scores to [0, 1] using rank transform."""
    from scipy.stats import rankdata

    ranks = rankdata(risk, method="average")
    return (
        (ranks - 1) / (len(ranks) - 1)
        if len(ranks) > 1
        else np.array([0.5] * len(risk))
    )


def convert_to_json_serializable(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj


def main():
    parser = argparse.ArgumentParser(description="Enhanced Ensemble Pipeline")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument(
        "--output_dir", type=str, default="ensemble_output", help="Output directory"
    )
    parser.add_argument("--random_state", type=int, default=42, help="Random state")
    parser.add_argument("--n_cv_folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument(
        "--n_tuning_iters", type=int, default=30, help="Tuning iterations"
    )
    parser.add_argument(
        "--n_features", type=int, default=100, help="Number of features to select"
    )

    # Cleaning options
    parser.add_argument(
        "--impute_method",
        type=str,
        default="knn",
        choices=["knn", "iterative", "median"],
    )
    parser.add_argument(
        "--outlier_method",
        type=str,
        default="iqr",
        choices=["iqr", "isolation_forest", "zscore", "none"],
    )

    # Feature engineering options
    parser.add_argument("--create_interactions", action="store_true", default=True)
    parser.add_argument("--create_polynomials", action="store_true", default=False)
    parser.add_argument("--target_encode_threshold", type=int, default=10)

    # Feature selection options
    parser.add_argument(
        "--selection_method",
        type=str,
        default="combined",
        choices=["kbest", "rfe", "importance", "combined"],
    )
    parser.add_argument("--use_pca", action="store_true", default=False)
    parser.add_argument("--use_kernel_pca", action="store_true", default=False)

    # Ensemble options
    parser.add_argument(
        "--weight_optimization",
        type=str,
        default="differential_evolution",
        choices=["minimize", "differential_evolution"],
    )
    parser.add_argument(
        "--ensemble_strategy",
        type=str,
        default="weighted",
        choices=["weighted", "median", "mean"],
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = output_dir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print("ENHANCED ENSEMBLE SURVIVAL ANALYSIS PIPELINE")
    print("=" * 80)

    # Load data
    print("\n[1/7] Loading data...")
    paths = DataPaths(Path(args.data_dir))
    loader = DataLoader()

    clinical_train = loader.read_clinical(paths.clinical_train())
    molecular_train = loader.read_molecular(paths.molecular_train())
    target_train = clean_target(loader.read_target(paths.target_train()))

    clinical_test = loader.read_clinical(paths.clinical_test())
    molecular_test = loader.read_molecular(paths.molecular_test())

    print(f"  Train samples: {len(clinical_train)}")
    print(f"  Test samples: {len(clinical_test)}")
    print(f"  Clinical features: {clinical_train.shape[1]}")
    print(f"  Molecular features: {molecular_train.shape[1]}")

    # Clean data
    print("\n[2/7] Cleaning and imputing data...")
    cleaner = DataCleaner(
        numeric_impute_strategy=args.impute_method,
        outlier_method=None if args.outlier_method == "none" else args.outlier_method,
        random_state=args.random_state,
    )

    # Merge for cleaning
    train_full = clinical_train.merge(target_train, on="ID", how="inner")

    cleaner.fit(train_full, target_col="OS_YEARS")
    train_clean = cleaner.transform(train_full)

    # Generate quality report
    quality_report = cleaner.get_quality_report(train_full)
    with open(artifacts_dir / "data_quality_report.json", "w") as f:
        json.dump(quality_report, f, indent=2)
    print(
        f"  Missing values handled: {sum(quality_report['missing_by_col'].values())} total"
    )

    # Feature engineering
    print("\n[3/7] Engineering features...")

    # Filter molecular data to match cleaned clinical IDs
    train_ids = set(train_clean["ID"].values)
    molecular_train_filtered = molecular_train[
        molecular_train["ID"].isin(train_ids)
    ].copy()

    # Check for duplicates in molecular data
    mol_id_counts = molecular_train_filtered["ID"].value_counts()
    if (mol_id_counts > 1).any():
        print(
            f"  Warning: Found {(mol_id_counts > 1).sum()} duplicate IDs in molecular data"
        )
        # Keep only first occurrence
        molecular_train_filtered = molecular_train_filtered.drop_duplicates(
            subset=["ID"], keep="first"
        )

    # Ensure both have same IDs
    common_ids = set(train_clean["ID"].values) & set(
        molecular_train_filtered["ID"].values
    )
    train_clean = train_clean[train_clean["ID"].isin(common_ids)].copy()
    molecular_train_filtered = molecular_train_filtered[
        molecular_train_filtered["ID"].isin(common_ids)
    ].copy()

    print(f"  Common samples after alignment: {len(train_clean)}")

    # Ensure alignment by sorting both by ID
    train_clean = train_clean.sort_values("ID").reset_index(drop=True)
    molecular_train_filtered = molecular_train_filtered.sort_values("ID").reset_index(
        drop=True
    )

    # Verify alignment
    if not np.array_equal(
        train_clean["ID"].values, molecular_train_filtered["ID"].values
    ):
        print("  Error: IDs still not aligned after sorting!")
        print(f"  Clinical IDs sample: {train_clean['ID'].head().tolist()}")
        print(
            f"  Molecular IDs sample: {molecular_train_filtered['ID'].head().tolist()}"
        )
        raise ValueError("Cannot align clinical and molecular data")

    engineer = FeatureEngineer(
        create_interactions=args.create_interactions,
        create_polynomials=args.create_polynomials,
        target_encode_threshold=args.target_encode_threshold,
        random_state=args.random_state,
    )

    target_proxy = train_clean["OS_YEARS"].values
    X_train = engineer.fit_transform(
        train_clean, molecular_train_filtered, target=target_proxy
    )

    feature_names = engineer.get_feature_names()
    print(f"  Features created: {X_train.shape[1]}")
    print(f"  Sample shape: {X_train.shape}")

    # Feature selection
    print("\n[4/7] Selecting features...")
    selector = FeatureSelector(
        n_features_to_select=args.n_features,
        selection_method=args.selection_method,
        use_pca=args.use_pca,
        use_kernel_pca=args.use_kernel_pca,
        random_state=args.random_state,
    )

    X_selected = selector.fit_transform(X_train, target_proxy, feature_names)
    print(f"  Selected features: {X_selected.shape[1]}")

    # Save selected feature names with bounds checking
    if selector.selected_features_ is not None:
        try:
            # Only save if indices are valid
            max_idx = (
                max(selector.selected_features_)
                if len(selector.selected_features_) > 0
                else -1
            )
            if max_idx < len(feature_names):
                selected_names = [feature_names[i] for i in selector.selected_features_]
                with open(artifacts_dir / "selected_features.json", "w") as f:
                    json.dump(selected_names[:50], f, indent=2)  # Save top 50
            else:
                print(
                    f"  Note: Feature indices ({max_idx}) exceed name list ({len(feature_names)})"
                )
                # Save indices instead
                with open(artifacts_dir / "selected_feature_indices.json", "w") as f:
                    json.dump(selector.selected_features_.tolist()[:50], f, indent=2)
        except Exception as e:
            print(f"  Warning: Could not save feature names: {e}")
    else:
        print("  Note: No feature selection applied")

    # Prepare target
    y_train = to_structured_y(train_clean[["OS_STATUS", "OS_YEARS"]])

    # Tune and fit ensemble
    print("\n[5/7] Tuning ensemble model...")
    print(f"  Using {args.n_cv_folds}-fold cross-validation")
    print(f"  Running {args.n_tuning_iters} tuning iterations")

    ensemble = EnsembleTuner(
        n_cv_folds=args.n_cv_folds,
        n_tuning_iterations=args.n_tuning_iters,
        weight_optimization_method=args.weight_optimization,
        ensemble_strategy=args.ensemble_strategy,
        random_state=args.random_state,
    )

    ensemble.tune_and_fit(X_selected, y_train)

    # Save tuning results
    tuning_results = {
        "best_params": convert_to_json_serializable(ensemble.best_params_),
        "best_weights": ensemble.best_weights_.tolist(),
        "tuning_history": convert_to_json_serializable(ensemble.tuning_history_),
    }
    with open(artifacts_dir / "tuning_results.json", "w") as f:
        json.dump(tuning_results, f, indent=2)

    print("\n  Best ensemble weights:")
    print(f"    Cox: {ensemble.best_weights_[0]:.4f}")
    print(f"    RSF: {ensemble.best_weights_[1]:.4f}")
    print(f"    GB:  {ensemble.best_weights_[2]:.4f}")

    # Make test predictions
    print("\n[6/7] Generating test predictions...")

    # Store original test IDs before any filtering
    original_test_ids = clinical_test["ID"].values.copy()

    # Clean test data
    test_full = clinical_test.copy()
    test_clean = cleaner.transform(test_full)

    # Filter and align molecular test data
    test_ids_set = set(test_clean["ID"].values)
    molecular_test_filtered = molecular_test[
        molecular_test["ID"].isin(test_ids_set)
    ].copy()

    # Check for duplicates
    mol_test_id_counts = molecular_test_filtered["ID"].value_counts()
    if (mol_test_id_counts > 1).any():
        print(
            f"  Warning: Found {(mol_test_id_counts > 1).sum()} duplicate IDs in test molecular data"
        )
        molecular_test_filtered = molecular_test_filtered.drop_duplicates(
            subset=["ID"], keep="first"
        )

    # Ensure both have same IDs
    common_test_ids = set(test_clean["ID"].values) & set(
        molecular_test_filtered["ID"].values
    )
    test_clean_aligned = test_clean[test_clean["ID"].isin(common_test_ids)].copy()
    molecular_test_filtered = molecular_test_filtered[
        molecular_test_filtered["ID"].isin(common_test_ids)
    ].copy()

    print(f"  Test samples after alignment: {len(test_clean_aligned)}")

    # Ensure alignment by sorting
    test_clean_aligned = test_clean_aligned.sort_values("ID").reset_index(drop=True)
    molecular_test_filtered = molecular_test_filtered.sort_values("ID").reset_index(
        drop=True
    )

    # Verify alignment
    if not np.array_equal(
        test_clean_aligned["ID"].values, molecular_test_filtered["ID"].values
    ):
        print("  Warning: Test IDs not perfectly aligned")

    # Engineer test features
    X_test = engineer.transform(test_clean_aligned, molecular_test_filtered)
    X_test_selected = selector.transform(X_test)

    # Predict for aligned samples
    risk_scores_aligned = ensemble.predict_risk(X_test_selected)

    # Create mapping from aligned IDs to risk scores
    id_to_risk = dict(zip(test_clean_aligned["ID"].values, risk_scores_aligned))

    # Map back to ALL original test IDs in original order
    # Use median risk for any missing IDs
    median_risk = np.median(risk_scores_aligned)
    risk_scores_full = np.array(
        [id_to_risk.get(test_id, median_risk) for test_id in original_test_ids]
    )

    # Normalize to [0, 1]
    risk_normalized = risk_to_unit_interval(risk_scores_full)

    print(f"  Predictions generated for {len(original_test_ids)} test samples")
    print(
        f"  ({len(id_to_risk)} from model, {len(original_test_ids) - len(id_to_risk)} filled with median)"
    )

    # Save predictions
    print("\n[7/7] Saving results...")

    submission = pd.DataFrame(
        {"ID": original_test_ids, "risk_score": risk_normalized}
    ).set_index("ID")

    submission.to_csv(output_dir / "submission.csv")
    print(f"  Submission saved: {output_dir / 'submission.csv'}")

    # Save individual model results
    results_dir = output_dir / "results" / "ensemble"
    results_dir.mkdir(parents=True, exist_ok=True)

    submission.to_csv(results_dir / "Y_test.csv")
    print(f"  Test predictions saved: {results_dir / 'Y_test.csv'}")  # Add confirmation

    parameters = {
        "model": "Enhanced Ensemble (CoxNet + RSF + GBSA)",
        "hyperparameters": convert_to_json_serializable(ensemble.best_params_),
        "ensemble_weights": ensemble.best_weights_.tolist(),
        "ensemble_strategy": args.ensemble_strategy,
        "n_features_selected": X_selected.shape[1],
        "n_cv_folds": args.n_cv_folds,
        "data_cleaning": {
            "impute_method": args.impute_method,
            "outlier_method": args.outlier_method,
        },
        "feature_engineering": {
            "create_interactions": args.create_interactions,
            "create_polynomials": args.create_polynomials,
            "target_encode_threshold": args.target_encode_threshold,
        },
        "feature_selection": {
            "method": args.selection_method,
            "use_pca": args.use_pca,
            "use_kernel_pca": args.use_kernel_pca,
        },
    }

    with open(results_dir / "parameters.json", "w") as f:
        json.dump(parameters, f, indent=2)
    print(f"  Parameters saved: {results_dir / 'parameters.json'}")  # Add confirmation

    # Save fitted objects
    joblib.dump(cleaner, artifacts_dir / "cleaner.joblib", compress=3)
    joblib.dump(engineer, artifacts_dir / "engineer.joblib", compress=3)
    joblib.dump(selector, artifacts_dir / "selector.joblib", compress=3)
    joblib.dump(ensemble, artifacts_dir / "ensemble.joblib", compress=3)

    print(f"\n  Artifacts saved to: {artifacts_dir}")
    print(f"  Results saved to: {results_dir}")

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\nOutput files created:")
    print(f"  1. Main submission: {output_dir / 'submission.csv'}")
    print(f"  2. Test predictions: {results_dir / 'Y_test.csv'}")
    print(f"  3. Parameters: {results_dir / 'parameters.json'}")
    print(f"  4. Tuning history: {artifacts_dir / 'tuning_results.json'}")
    print(f"  5. Data quality report: {artifacts_dir / 'data_quality_report.json'}")
    print(f"  6. Selected features: {artifacts_dir / 'selected_features.json'}")
    print("\nModel artifacts:")
    print(f"  - Data cleaner: {artifacts_dir / 'cleaner.joblib'}")
    print(f"  - Feature engineer: {artifacts_dir / 'engineer.joblib'}")
    print(f"  - Feature selector: {artifacts_dir / 'selector.joblib'}")
    print(f"  - Ensemble model: {artifacts_dir / 'ensemble.joblib'}")


if __name__ == "__main__":
    main()
