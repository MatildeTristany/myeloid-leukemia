#!/usr/bin/env python3
"""
Main training + prediction pipeline.

Creates:
- artifacts/ (validation predictions, tuning history, fitted objects)
- results/<model>/Y_test.csv and results/<model>/parameters.json
- submission.csv (ensemble)

All saved risk scores are mapped to [0, 1] via a monotone rank transform.

Run with defaults:
    python main.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from data_preprocessing import (
    DataLoader,
    DataPaths,
    PreprocessConfig,
    Preprocessor,
    clean_target,
)
from models import (
    EnsembleModel,
    ModelRanges,
    estimate_weights,
    fit_all_models,
    ipcw_cindex,
    risk_to_unit_interval,
    tune_random_search,
)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the full pipeline."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    results_dir: Path = Path("results")
    out_csv: Path = Path("submission.csv")

    random_state: int = 42
    val_fraction: float = 0.2

    risk_scale_method: str = "rank"  # "rank" or "minmax"
    preprocess: PreprocessConfig = PreprocessConfig()
    model_ranges: ModelRanges = ModelRanges()


def ensure_dir(path: Path) -> None:
    """Create a directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj: Any) -> None:
    """Save JSON to disk (UTF-8)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def to_structured_y(target_df: pd.DataFrame) -> np.ndarray:
    """Convert cleaned target DataFrame to scikit-survival structured array."""
    event = target_df["OS_STATUS"].astype(int).to_numpy(dtype=int).astype(bool)
    time = target_df["OS_YEARS"].astype(float).to_numpy(dtype=float)
    y = np.zeros(event.shape[0], dtype=[("event", "?"), ("time", "<f8")])
    y["event"] = event
    y["time"] = time
    return y


def save_test_results(
    results_dir: Path,
    model_name: str,
    ids: np.ndarray,
    risk_scores_01: np.ndarray,
    params: Dict[str, Any],
) -> None:
    """Save test predictions + parameters into results/<model_name>/."""
    model_dir = results_dir / model_name
    ensure_dir(model_dir)
    out_df = pd.DataFrame({"ID": ids, "risk_score": risk_scores_01}).set_index("ID")
    out_df.to_csv(model_dir / "Y_test.csv")
    save_json(model_dir / "parameters.json", params)


def holdout_split_ids(
    ids: np.ndarray,
    status: np.ndarray,
    val_fraction: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified holdout split by OS_STATUS."""
    from sklearn.model_selection import train_test_split

    id_tr, id_va = train_test_split(
        ids,
        test_size=val_fraction,
        random_state=random_state,
        stratify=status,
    )
    return np.asarray(id_tr), np.asarray(id_va)


def run(cfg: PipelineConfig) -> None:
    """Run full pipeline end-to-end."""
    ensure_dir(cfg.artifacts_dir)
    ensure_dir(cfg.results_dir)

    paths = DataPaths(cfg.data_dir)
    loader = DataLoader()

    clinical_train = loader.read_clinical(paths.clinical_train())
    molecular_train = loader.read_molecular(paths.molecular_train())
    target_train = clean_target(loader.read_target(paths.target_train()))

    train_df = clinical_train.merge(target_train, on="ID", how="inner")
    if train_df.empty:
        raise ValueError("No rows after merging clinical_train and target_train by ID.")

    ids = train_df["ID"].astype(str).to_numpy()
    status = train_df["OS_STATUS"].astype(int).to_numpy()

    id_tr, id_va = holdout_split_ids(ids, status, cfg.val_fraction, cfg.random_state)
    tr_df = train_df[train_df["ID"].isin(set(id_tr))].copy()
    va_df = train_df[train_df["ID"].isin(set(id_va))].copy()

    mol_tr = molecular_train[molecular_train["ID"].isin(set(id_tr))].copy()
    mol_va = molecular_train[molecular_train["ID"].isin(set(id_va))].copy()

    y_proxy_tr = tr_df["OS_YEARS"].astype(float).to_numpy()
    pre = Preprocessor(cfg.preprocess).fit(tr_df, mol_tr, y_proxy=y_proxy_tr)

    x_tr = pre.transform(tr_df, mol_tr)
    x_va = pre.transform(va_df, mol_va)

    y_tr = to_structured_y(tr_df[["OS_STATUS", "OS_YEARS"]])
    y_va = to_structured_y(va_df[["OS_STATUS", "OS_YEARS"]])

    ranges = cfg.model_ranges
    ranges = ModelRanges(**{**asdict(ranges), "random_state": cfg.random_state})

    best_cand, tuning_history = tune_random_search(
        ranges, x_tr, y_tr, tr_df["OS_STATUS"].astype(int).to_numpy()
    )
    weights = estimate_weights(
        ranges, x_tr, y_tr, tr_df["OS_STATUS"].astype(int).to_numpy(), best_cand
    )

    models_tr = fit_all_models(ranges, best_cand, x_tr, y_tr)
    ens = EnsembleModel(weights)
    risk_va = ens.predict(models_tr, x_va, cox_alpha=best_cand.cox_alpha)
    val_ipcw = ipcw_cindex(y_tr, y_va, risk_va, ranges.tau_years)

    pd.DataFrame(
        {
            "ID": va_df["ID"].to_numpy(),
            "risk_score": risk_to_unit_interval(risk_va, cfg.risk_scale_method),
        }
    ).to_csv(cfg.artifacts_dir / "val_predictions.csv", index=False)

    save_json(
        cfg.artifacts_dir / "val_metrics.json",
        {"ipcw_cindex_tau": float(val_ipcw), "tau_years": ranges.tau_years},
    )
    save_json(cfg.artifacts_dir / "tuning_history.json", tuning_history)
    save_json(cfg.artifacts_dir / "best_params.json", asdict(best_cand))
    save_json(cfg.artifacts_dir / "ensemble_weights.json", weights)
    save_json(cfg.artifacts_dir / "preprocessor_state.json", pre.get_state())

    y_proxy_all = train_df["OS_YEARS"].astype(float).to_numpy()
    pre_full = Preprocessor(cfg.preprocess).fit(
        train_df, molecular_train, y_proxy=y_proxy_all
    )

    x_all = pre_full.transform(train_df, molecular_train)
    y_all = to_structured_y(train_df[["OS_STATUS", "OS_YEARS"]])
    models_full = fit_all_models(ranges, best_cand, x_all, y_all)

    joblib.dump(pre_full, cfg.artifacts_dir / "preprocessor.joblib", compress=3)
    joblib.dump(models_full, cfg.artifacts_dir / "models.joblib", compress=3)

    clinical_test = loader.read_clinical(paths.clinical_test())
    molecular_test = loader.read_molecular(paths.molecular_test())

    # Store original test IDs before any processing
    original_test_ids = clinical_test["ID"].astype(str).to_numpy()

    x_test = pre_full.transform(clinical_test, molecular_test)

    # Get predictions for all processable samples
    risk_cox = models_full.cox.predict_risk(x_test, alpha_target=best_cand.cox_alpha)
    risk_rsf = models_full.rsf.predict_risk(x_test)
    risk_gb = models_full.gb.predict_risk(x_test)
    risk_ens = ens.predict(models_full, x_test, cox_alpha=best_cand.cox_alpha)

    out_cox = risk_to_unit_interval(risk_cox, cfg.risk_scale_method)
    out_rsf = risk_to_unit_interval(risk_rsf, cfg.risk_scale_method)
    out_gb = risk_to_unit_interval(risk_gb, cfg.risk_scale_method)
    out_ens = risk_to_unit_interval(risk_ens, cfg.risk_scale_method)

    # Get IDs that were actually processed (may be filtered by preprocessor)
    processed_test_ids = clinical_test["ID"].astype(str).to_numpy()

    # If IDs don't match (some were filtered), create mapping and fill missing
    if len(processed_test_ids) != len(original_test_ids) or not np.array_equal(
        processed_test_ids, original_test_ids
    ):
        print(
            f"  Note: {len(original_test_ids)} original IDs, {len(processed_test_ids)} processed"
        )

        # Create mappings
        id_to_cox = dict(zip(processed_test_ids, out_cox))
        id_to_rsf = dict(zip(processed_test_ids, out_rsf))
        id_to_gb = dict(zip(processed_test_ids, out_gb))
        id_to_ens = dict(zip(processed_test_ids, out_ens))

        # Use median for missing IDs
        median_cox = np.median(out_cox)
        median_rsf = np.median(out_rsf)
        median_gb = np.median(out_gb)
        median_ens = np.median(out_ens)

        # Map back to all original IDs
        out_cox = np.array(
            [id_to_cox.get(tid, median_cox) for tid in original_test_ids]
        )
        out_rsf = np.array(
            [id_to_rsf.get(tid, median_rsf) for tid in original_test_ids]
        )
        out_gb = np.array([id_to_gb.get(tid, median_gb) for tid in original_test_ids])
        out_ens = np.array(
            [id_to_ens.get(tid, median_ens) for tid in original_test_ids]
        )

    # Use original test IDs for all outputs
    save_test_results(
        cfg.results_dir,
        "coxnet",
        original_test_ids,
        out_cox,
        {
            "model": "CoxnetSurvivalAnalysis",
            "candidate": asdict(best_cand),
            "weights": weights,
            "risk_scaling": cfg.risk_scale_method,
            "preprocess": cfg.preprocess.__dict__,
        },
    )
    save_test_results(
        cfg.results_dir,
        "rsf",
        original_test_ids,
        out_rsf,
        {
            "model": "RandomSurvivalForest",
            "candidate": asdict(best_cand),
            "weights": weights,
            "risk_scaling": cfg.risk_scale_method,
            "preprocess": cfg.preprocess.__dict__,
        },
    )
    save_test_results(
        cfg.results_dir,
        "gbsa",
        original_test_ids,
        out_gb,
        {
            "model": "GradientBoostingSurvivalAnalysis",
            "candidate": asdict(best_cand),
            "weights": weights,
            "risk_scaling": cfg.risk_scale_method,
            "preprocess": cfg.preprocess.__dict__,
        },
    )
    save_test_results(
        cfg.results_dir,
        "ensemble",
        original_test_ids,
        out_ens,
        {
            "model": "WeightedZScoreEnsemble(coxnet+rsf+gbsa)",
            "candidate": asdict(best_cand),
            "weights": weights,
            "risk_scaling": cfg.risk_scale_method,
            "val_ipcw_cindex_tau": float(val_ipcw),
            "preprocess": cfg.preprocess.__dict__,
        },
    )

    pd.DataFrame({"ID": original_test_ids, "risk_score": out_ens}).set_index(
        "ID"
    ).to_csv(cfg.out_csv)

    print(f"Validation IPCW-C-index@{ranges.tau_years}y: {val_ipcw:.6f}")
    print(f"Wrote submission: {cfg.out_csv}")
    print(f"Wrote results to: {cfg.results_dir}")


def parse_args() -> PipelineConfig:
    """Parse CLI args; defaults run without args."""
    d = PipelineConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=str(d.data_dir))
    p.add_argument("--artifacts_dir", type=str, default=str(d.artifacts_dir))
    p.add_argument("--results_dir", type=str, default=str(d.results_dir))
    p.add_argument("--out_csv", type=str, default=str(d.out_csv))
    p.add_argument("--val_fraction", type=float, default=d.val_fraction)
    p.add_argument("--random_state", type=int, default=d.random_state)
    p.add_argument("--risk_scale_method", type=str, default=d.risk_scale_method)

    # Common preprocessing toggles
    p.add_argument("--scaling_method", type=str, default=d.preprocess.scaling_method)
    p.add_argument("--outlier_method", type=str, default=d.preprocess.outlier_method)
    p.add_argument(
        "--power_transform_method",
        type=str,
        default=d.preprocess.power_transform_method,
    )
    p.add_argument("--kbest_k", type=int, default=-1)

    args = p.parse_args()

    pre = PreprocessConfig(
        **{
            **d.preprocess.__dict__,
            "scaling_method": args.scaling_method,
            "outlier_method": args.outlier_method,
            "power_transform_method": args.power_transform_method,
            "kbest_k": None if args.kbest_k < 0 else int(args.kbest_k),
        }
    )

    return PipelineConfig(
        data_dir=Path(args.data_dir),
        artifacts_dir=Path(args.artifacts_dir),
        results_dir=Path(args.results_dir),
        out_csv=Path(args.out_csv),
        random_state=args.random_state,
        val_fraction=args.val_fraction,
        risk_scale_method=args.risk_scale_method,
        preprocess=pre,
        model_ranges=d.model_ranges,
    )


def main() -> None:
    cfg = parse_args()
    run(cfg)


if __name__ == "__main__":
    main()
