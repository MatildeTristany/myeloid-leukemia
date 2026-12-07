#!/usr/bin/env python3
"""
Survival risk scoring pipeline for right-censored data (IPCW C-index @ 7 years).

Expected directory layout (defaults):
    data/
      target_train.csv
      X_train/
        clinical_train.csv
        molecular_train.csv
      X_test/
        clinical_test.csv
        molecular_test.csv

Outputs:
    submission.csv  (index=ID, column=risk_score)  [ensemble output]
    artifacts/      (models, feature artifacts, tuning + validation outputs)
    results/<model_name>/Y_test.csv and results/<model_name>/parameters.json

Dependencies:
    numpy, pandas, scikit-learn, joblib, scikit-survival
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw

ClinicalDf = pd.DataFrame
MolecularDf = pd.DataFrame
TargetDf = pd.DataFrame


@dataclass(frozen=True)
class Config:
    """Runtime configuration."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    results_dir: Path = Path("results")
    out_csv: Path = Path("submission.csv")

    tau_years: float = 7.0
    random_state: int = 42

    val_fraction: float = 0.2
    cv_splits: int = 5
    tuning_iters: int = 25

    top_k_genes: int = 200

    cyto_tfidf_max_features: int = 512
    cyto_char_ngram_min: int = 3
    cyto_char_ngram_max: int = 5

    clip_vaf_min: float = 0.0
    clip_vaf_max: float = 1.0

    rsf_n_estimators: int = 800

    # Random-search ranges
    cox_alpha_min: float = 1e-4
    cox_alpha_max: float = 5e-2
    cox_l1_ratio_min: float = 0.0
    cox_l1_ratio_max: float = 0.6

    rsf_min_samples_split_min: int = 5
    rsf_min_samples_split_max: int = 25
    rsf_min_samples_leaf_min: int = 5
    rsf_min_samples_leaf_max: int = 30

    gb_n_estimators_min: int = 300
    gb_n_estimators_max: int = 1200
    gb_learning_rate_min: float = 0.01
    gb_learning_rate_max: float = 0.08
    gb_max_depth_min: int = 1
    gb_max_depth_max: int = 3
    gb_subsample_min: float = 0.6
    gb_subsample_max: float = 1.0

    # Extra robustness
    drop_invalid_targets: bool = True
    variance_threshold: float = 0.0

    n_jobs: int = -1  # Number of parallel jobs (-1 = all cores)


@dataclass(frozen=True)
class CandidateParams:
    """Hyperparameter candidate for random search."""

    cox_alpha: float
    cox_l1_ratio: float
    rsf_min_samples_split: int
    rsf_min_samples_leaf: int
    gb_n_estimators: int
    gb_learning_rate: float
    gb_max_depth: int
    gb_subsample: float


@dataclass
class FeatureArtifacts:
    """Fitted objects needed to reproduce features at inference time."""

    top_genes: List[str]
    effect_categories: List[str]
    clinical_transformer: ColumnTransformer
    cyto_vectorizer: TfidfVectorizer
    selector: VarianceThreshold


def ensure_dir(path: Path) -> None:
    """Create a directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj: Any) -> None:
    """Save JSON to disk (UTF-8)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def read_clinical_csv(path: Path) -> ClinicalDf:
    """Load clinical CSV and validate required columns."""
    df = pd.read_csv(path)
    required = {
        "ID",
        "CENTER",
        "BM_BLAST",
        "WBC",
        "ANC",
        "MONOCYTES",
        "HB",
        "PLT",
        "CYTOGENETICS",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Clinical CSV missing columns: {sorted(missing)}")
    return df


def read_molecular_csv(path: Path) -> MolecularDf:
    """Load molecular CSV and validate required columns."""
    df = pd.read_csv(path)
    required = {"ID", "GENE", "EFFECT", "VAF", "DEPTH"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Molecular CSV missing columns: {sorted(missing)}")
    return df


def read_target_csv(path: Path) -> TargetDf:
    """Load target CSV and validate required columns."""
    df = pd.read_csv(path)
    required = {"ID", "OS_YEARS", "OS_STATUS"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Target CSV missing columns: {sorted(missing)}")
    return df


def _coerce_numeric(series: pd.Series) -> pd.Series:
    """Coerce to numeric, preserving NaN for invalid parses."""
    return pd.to_numeric(series, errors="coerce")


def clean_target(target: TargetDf) -> TargetDf:
    """Clean target table; ensure OS_STATUS in {0,1} and OS_YEARS finite."""
    df = target.copy()
    df = df.drop_duplicates(subset=["ID"], keep="first")

    # Coerce OS_STATUS to numeric, fill NaN with 0 (censored)
    df["OS_STATUS"] = pd.to_numeric(df["OS_STATUS"], errors="coerce").fillna(0)

    # Coerce OS_YEARS to numeric, fill NaN with 0.0
    df["OS_YEARS"] = pd.to_numeric(df["OS_YEARS"], errors="coerce").fillna(0.0)

    # Ensure OS_STATUS is 0 or 1
    df["OS_STATUS"] = df["OS_STATUS"].clip(0, 1).astype(int)

    # Ensure OS_YEARS is non-negative and finite
    df["OS_YEARS"] = df["OS_YEARS"].clip(lower=0.0)
    df.loc[~np.isfinite(df["OS_YEARS"]), "OS_YEARS"] = 0.0

    df["OS_YEARS"] = df["OS_YEARS"].astype(float)

    return df


def clean_clinical(clinical: ClinicalDf) -> ClinicalDf:
    """Coerce numeric clinical fields; deduplicate by ID."""
    df = clinical.copy()
    df = df.drop_duplicates(subset=["ID"], keep="first")

    numeric_cols = ["BM_BLAST", "WBC", "ANC", "MONOCYTES", "HB", "PLT"]
    for c in numeric_cols:
        df[c] = _coerce_numeric(df[c])

    df["CENTER"] = df["CENTER"].astype(str)
    df["CYTOGENETICS"] = df["CYTOGENETICS"].fillna("").astype(str)
    return df


def build_clinical_features(clinical: ClinicalDf) -> ClinicalDf:
    """Add engineered clinical features (log1p + ratios)."""
    df = clinical.copy()

    def safe_log1p(x: pd.Series) -> pd.Series:
        x_num = _coerce_numeric(x)
        x_num = x_num.clip(lower=0)
        return np.log1p(x_num)

    def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
        a_num = _coerce_numeric(a)
        b_num = _coerce_numeric(b)
        return a_num / (b_num.replace(0.0, np.nan))

    df["LOG_WBC"] = safe_log1p(df["WBC"])
    df["LOG_ANC"] = safe_log1p(df["ANC"])
    df["LOG_MONOCYTES"] = safe_log1p(df["MONOCYTES"])
    df["LOG_PLT"] = safe_log1p(df["PLT"])
    df["LOG_BM_BLAST"] = safe_log1p(df["BM_BLAST"])

    df["RATIO_ANC_WBC"] = safe_div(df["ANC"], df["WBC"])
    df["RATIO_MONO_WBC"] = safe_div(df["MONOCYTES"], df["WBC"])
    df["RATIO_PLT_HB"] = safe_div(df["PLT"], df["HB"])

    return df


def to_structured_y(target_df: TargetDf) -> np.ndarray:
    """Convert cleaned target DataFrame into scikit-survival structured array."""
    status = _coerce_numeric(target_df["OS_STATUS"])
    years = _coerce_numeric(target_df["OS_YEARS"])

    if status.isna().any() or years.isna().any():
        n_bad = int(status.isna().sum() + years.isna().sum())
        raise ValueError(
            f"Target contains NaN after cleaning: {n_bad} invalid entries."
        )

    if not status.isin([0, 1]).all():
        bad_vals = sorted(set(status.unique()) - {0, 1})
        raise ValueError(f"OS_STATUS must be 0/1. Found: {bad_vals}")

    event = status.astype(int).to_numpy(dtype=int).astype(bool)
    time = years.to_numpy(dtype=float)

    y = np.zeros(event.shape[0], dtype=[("event", "?"), ("time", "<f8")])
    y["event"] = event
    y["time"] = time
    return y


def ipcw_cindex(
    y_train: np.ndarray,
    y_test: np.ndarray,
    risk_scores: np.ndarray,
    tau_years: float,
) -> float:
    """Compute IPCW C-index at truncation horizon tau_years."""
    return float(
        concordance_index_ipcw(
            survival_train=y_train,
            survival_test=y_test,
            estimate=risk_scores,
            tau=tau_years,
        )[0]
    )


def zscore(x: np.ndarray) -> np.ndarray:
    """Z-score normalization with numerical stability."""
    x = np.asarray(x, dtype=float)
    mean = float(np.mean(x))
    std = float(np.std(x) + 1e-12)
    return (x - mean) / std


def pick_top_genes(molecular: MolecularDf, top_k: int) -> List[str]:
    """Select top-k genes by mutation row count."""
    return molecular["GENE"].value_counts().head(top_k).index.tolist()


def aggregate_molecular(
    molecular: MolecularDf,
    top_genes: List[str],
    clip_vaf_min: float,
    clip_vaf_max: float,
    effect_categories: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Aggregate per-mutation rows into fixed patient-level molecular features."""
    df = molecular.copy()
    df["VAF"] = pd.to_numeric(df["VAF"], errors="coerce").clip(
        clip_vaf_min, clip_vaf_max
    )
    df["DEPTH"] = pd.to_numeric(df["DEPTH"], errors="coerce")

    global_stats = df.groupby("ID").agg(
        n_mutations=("GENE", "size"),
        n_genes_mutated=("GENE", pd.Series.nunique),
        vaf_mean=("VAF", "mean"),
        vaf_max=("VAF", "max"),
        vaf_sum=("VAF", "sum"),
        depth_mean=("DEPTH", "mean"),
        depth_max=("DEPTH", "max"),
    )

    eff = df[["ID", "EFFECT"]].copy()
    eff["EFFECT"] = eff["EFFECT"].astype(str)
    eff_counts = eff.assign(_one=1).pivot_table(
        index="ID",
        columns="EFFECT",
        values="_one",
        aggfunc="sum",
        fill_value=0,
    )

    if effect_categories is None:
        effect_categories_out = sorted(eff_counts.columns.astype(str).tolist())
    else:
        effect_categories_out = list(effect_categories)

    for cat in effect_categories_out:
        if cat not in eff_counts.columns:
            eff_counts[cat] = 0
    eff_counts = eff_counts[effect_categories_out]
    eff_counts.columns = [f"eff_count__{c}" for c in eff_counts.columns]

    top_df = df[df["GENE"].isin(top_genes)].copy()
    gene_agg = (
        top_df.groupby(["ID", "GENE"])
        .agg(gene_count=("GENE", "size"), gene_max_vaf=("VAF", "max"))
        .reset_index()
    )

    count_wide = gene_agg.pivot_table(
        index="ID", columns="GENE", values="gene_count", fill_value=0
    )
    maxvaf_wide = gene_agg.pivot_table(
        index="ID", columns="GENE", values="gene_max_vaf", fill_value=0.0
    )

    for gene in top_genes:
        if gene not in count_wide.columns:
            count_wide[gene] = 0
        if gene not in maxvaf_wide.columns:
            maxvaf_wide[gene] = 0.0

    count_wide = count_wide[top_genes]
    maxvaf_wide = maxvaf_wide[top_genes]

    count_wide.columns = [f"gene_count__{g}" for g in count_wide.columns]
    maxvaf_wide.columns = [f"gene_max_vaf__{g}" for g in maxvaf_wide.columns]

    mol_table = pd.concat(
        [global_stats, eff_counts, count_wide, maxvaf_wide], axis=1
    ).fillna(0.0)
    mol_table.index.name = "ID"
    return mol_table, effect_categories_out


def _make_onehot() -> OneHotEncoder:
    """Create OneHotEncoder compatible with multiple sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_clinical_transformer(numeric_cols: List[str]) -> ColumnTransformer:
    """Create preprocessing transformer for clinical numeric + categorical."""
    numeric_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_onehot()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, ["CENTER"]),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_cytogenetics_vectorizer(cfg: Config) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer for CYTOGENETICS strings."""
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(cfg.cyto_char_ngram_min, cfg.cyto_char_ngram_max),
        max_features=cfg.cyto_tfidf_max_features,
        lowercase=True,
    )


def fit_feature_artifacts(
    cfg: Config,
    clinical: ClinicalDf,
    molecular: MolecularDf,
) -> FeatureArtifacts:
    """Fit preprocessing objects and selector on training data only."""
    clin = build_clinical_features(clean_clinical(clinical))
    top_genes = pick_top_genes(molecular, cfg.top_k_genes)

    _, effect_categories = aggregate_molecular(
        molecular=molecular,
        top_genes=top_genes,
        clip_vaf_min=cfg.clip_vaf_min,
        clip_vaf_max=cfg.clip_vaf_max,
        effect_categories=None,
    )

    numeric_cols = [
        "BM_BLAST",
        "WBC",
        "ANC",
        "MONOCYTES",
        "HB",
        "PLT",
        "LOG_WBC",
        "LOG_ANC",
        "LOG_MONOCYTES",
        "LOG_PLT",
        "LOG_BM_BLAST",
        "RATIO_ANC_WBC",
        "RATIO_MONO_WBC",
        "RATIO_PLT_HB",
    ]

    clinical_transformer = build_clinical_transformer(numeric_cols)
    clinical_transformer.fit(clin)

    cyto_vectorizer = build_cytogenetics_vectorizer(cfg)
    cyto_vectorizer.fit(clin["CYTOGENETICS"].fillna("").astype(str).tolist())

    # Fit selector on concatenated features.
    x_raw = transform_features_raw(
        cfg,
        top_genes,
        effect_categories,
        clinical_transformer,
        cyto_vectorizer,
        clin,
        molecular,
    )
    selector = VarianceThreshold(threshold=cfg.variance_threshold)
    selector.fit(x_raw)

    return FeatureArtifacts(
        top_genes=top_genes,
        effect_categories=effect_categories,
        clinical_transformer=clinical_transformer,
        cyto_vectorizer=cyto_vectorizer,
        selector=selector,
    )


def transform_features_raw(
    cfg: Config,
    top_genes: List[str],
    effect_categories: List[str],
    clinical_transformer: ColumnTransformer,
    cyto_vectorizer: TfidfVectorizer,
    clinical: ClinicalDf,
    molecular: MolecularDf,
) -> np.ndarray:
    """Transform clinical+molecular into dense matrix (pre-selector)."""
    clin = build_clinical_features(clean_clinical(clinical))

    mol_table, _ = aggregate_molecular(
        molecular=molecular,
        top_genes=top_genes,
        clip_vaf_min=cfg.clip_vaf_min,
        clip_vaf_max=cfg.clip_vaf_max,
        effect_categories=effect_categories,
    )
    mol_table = mol_table.reindex(clin["ID"].values).fillna(0.0)

    clin_x = clinical_transformer.transform(clin).astype(np.float32)
    cyto_x = (
        cyto_vectorizer.transform(clin["CYTOGENETICS"].fillna("").astype(str))
        .toarray()
        .astype(np.float32)
    )
    mol_x = mol_table.to_numpy(dtype=np.float32)

    return np.concatenate([clin_x, mol_x, cyto_x], axis=1)


def transform_features(
    cfg: Config,
    artifacts: FeatureArtifacts,
    clinical: ClinicalDf,
    molecular: MolecularDf,
) -> np.ndarray:
    """Transform clinical+molecular into dense matrix (post-selector)."""
    x_raw = transform_features_raw(
        cfg,
        artifacts.top_genes,
        artifacts.effect_categories,
        artifacts.clinical_transformer,
        artifacts.cyto_vectorizer,
        clinical,
        molecular,
    )
    x = artifacts.selector.transform(x_raw)
    return x.astype(np.float32, copy=False)


def make_models(
    random_state: int,
    cox_l1_ratio: float,
    rsf_n_estimators: int,
    rsf_min_samples_split: int,
    rsf_min_samples_leaf: int,
    gb_n_estimators: int,
    gb_learning_rate: float,
    gb_max_depth: int,
    gb_subsample: float,
) -> Tuple[
    CoxnetSurvivalAnalysis, RandomSurvivalForest, GradientBoostingSurvivalAnalysis
]:
    """Construct model instances."""
    cox = CoxnetSurvivalAnalysis(
        l1_ratio=float(cox_l1_ratio),
        alpha_min_ratio=0.01,
        n_alphas=100,
        max_iter=20000,
        tol=1e-9,
    )
    rsf = RandomSurvivalForest(
        n_estimators=int(rsf_n_estimators),
        min_samples_split=int(rsf_min_samples_split),
        min_samples_leaf=int(rsf_min_samples_leaf),
        max_features="sqrt",
        n_jobs=1,  # Parallelism handled at CV level
        random_state=int(random_state),
    )
    gb = GradientBoostingSurvivalAnalysis(
        n_estimators=int(gb_n_estimators),
        learning_rate=float(gb_learning_rate),
        max_depth=int(gb_max_depth),
        subsample=float(gb_subsample),
        random_state=int(random_state),
    )
    return cox, rsf, gb


def predict_cox_risk(
    model: CoxnetSurvivalAnalysis, x: np.ndarray, alpha_target: float
) -> np.ndarray:
    """Predict Coxnet risk score at alpha closest to alpha_target."""
    alphas = np.asarray(model.alphas_, dtype=float)
    if alphas.size == 0:
        raise RuntimeError("Coxnet model must be fitted before predicting.")
    idx = int(np.argmin(np.abs(alphas - float(alpha_target))))
    coef = model.coef_[:, idx]
    return x @ coef


def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """Sample from log-uniform(low, high)."""
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_candidate(cfg: Config, rng: np.random.Generator) -> CandidateParams:
    """Sample a random hyperparameter candidate from cfg ranges."""
    return CandidateParams(
        cox_alpha=log_uniform(rng, cfg.cox_alpha_min, cfg.cox_alpha_max),
        cox_l1_ratio=float(rng.uniform(cfg.cox_l1_ratio_min, cfg.cox_l1_ratio_max)),
        rsf_min_samples_split=int(
            rng.integers(
                cfg.rsf_min_samples_split_min, cfg.rsf_min_samples_split_max + 1
            )
        ),
        rsf_min_samples_leaf=int(
            rng.integers(cfg.rsf_min_samples_leaf_min, cfg.rsf_min_samples_leaf_max + 1)
        ),
        gb_n_estimators=int(
            rng.integers(cfg.gb_n_estimators_min, cfg.gb_n_estimators_max + 1)
        ),
        gb_learning_rate=log_uniform(
            rng, cfg.gb_learning_rate_min, cfg.gb_learning_rate_max
        ),
        gb_max_depth=int(rng.integers(cfg.gb_max_depth_min, cfg.gb_max_depth_max + 1)),
        gb_subsample=float(rng.uniform(cfg.gb_subsample_min, cfg.gb_subsample_max)),
    )


def _evaluate_fold(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cand: CandidateParams,
    cfg: Config,
) -> float:
    """Evaluate a single CV fold for hyperparameter tuning."""
    x_tr, x_va = x_train[tr_idx], x_train[va_idx]
    y_tr, y_va = y_train[tr_idx], y_train[va_idx]

    cox, rsf, gb = make_models(
        random_state=cfg.random_state,
        cox_l1_ratio=cand.cox_l1_ratio,
        rsf_n_estimators=cfg.rsf_n_estimators,
        rsf_min_samples_split=cand.rsf_min_samples_split,
        rsf_min_samples_leaf=cand.rsf_min_samples_leaf,
        gb_n_estimators=cand.gb_n_estimators,
        gb_learning_rate=cand.gb_learning_rate,
        gb_max_depth=cand.gb_max_depth,
        gb_subsample=cand.gb_subsample,
    )

    cox.fit(x_tr, y_tr)
    rsf.fit(x_tr, y_tr)
    gb.fit(x_tr, y_tr)

    r_cox = predict_cox_risk(cox, x_va, cand.cox_alpha)
    r_rsf = rsf.predict(x_va)
    r_gb = gb.predict(x_va)

    r_ens = zscore(r_cox) + zscore(r_rsf) + zscore(r_gb)
    return ipcw_cindex(y_tr, y_va, r_ens, cfg.tau_years)


def tune_hyperparams(
    cfg: Config,
    x_train: np.ndarray,
    y_train: np.ndarray,
    status_train: np.ndarray,
) -> Tuple[CandidateParams, List[Dict[str, Any]]]:
    """Random search using CV on the train split."""
    rng = np.random.default_rng(cfg.random_state)
    cv = StratifiedKFold(
        n_splits=cfg.cv_splits, shuffle=True, random_state=cfg.random_state
    )

    best: Optional[CandidateParams] = None
    best_score = -1.0
    history: List[Dict[str, Any]] = []

    # Pre-generate all candidates
    candidates = [sample_candidate(cfg, rng) for _ in range(cfg.tuning_iters)]

    # Pre-split folds
    fold_indices = list(cv.split(x_train, status_train))

    for it, cand in enumerate(candidates):
        # Parallelize across folds
        fold_scores = Parallel(n_jobs=cfg.n_jobs, verbose=0)(
            delayed(_evaluate_fold)(tr_idx, va_idx, x_train, y_train, cand, cfg)
            for tr_idx, va_idx in fold_indices
        )

        mean_score = float(np.mean(fold_scores))
        history.append(
            {"iter": it + 1, "mean_ipcw_cindex": mean_score, "params": asdict(cand)}
        )

        if mean_score > best_score:
            best_score = mean_score
            best = cand

        print(f"Iter {it + 1}/{cfg.tuning_iters}: C-index={mean_score:.4f}")

    if best is None:
        raise RuntimeError("No hyperparameter candidate evaluated.")
    return best, history


def _evaluate_model_fold(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cand: CandidateParams,
    cfg: Config,
    model_name: str,
) -> float:
    """Evaluate a single model on a single CV fold."""
    x_tr, x_va = x_train[tr_idx], x_train[va_idx]
    y_tr, y_va = y_train[tr_idx], y_train[va_idx]

    cox, rsf, gb = make_models(
        random_state=cfg.random_state,
        cox_l1_ratio=cand.cox_l1_ratio,
        rsf_n_estimators=cfg.rsf_n_estimators,
        rsf_min_samples_split=cand.rsf_min_samples_split,
        rsf_min_samples_leaf=cand.rsf_min_samples_leaf,
        gb_n_estimators=cand.gb_n_estimators,
        gb_learning_rate=cand.gb_learning_rate,
        gb_max_depth=cand.gb_max_depth,
        gb_subsample=cand.gb_subsample,
    )

    cox.fit(x_tr, y_tr)
    rsf.fit(x_tr, y_tr)
    gb.fit(x_tr, y_tr)

    if model_name == "cox":
        r = predict_cox_risk(cox, x_va, cand.cox_alpha)
    elif model_name == "rsf":
        r = rsf.predict(x_va)
    else:  # gb
        r = gb.predict(x_va)

    return ipcw_cindex(y_tr, y_va, r, cfg.tau_years)


def derive_weights(
    cfg: Config,
    x_train: np.ndarray,
    y_train: np.ndarray,
    status_train: np.ndarray,
    cand: CandidateParams,
) -> Dict[str, float]:
    """Derive ensemble weights from per-model CV scores on the train split."""
    cv = StratifiedKFold(
        n_splits=cfg.cv_splits, shuffle=True, random_state=cfg.random_state
    )
    fold_indices = list(cv.split(x_train, status_train))

    scores: Dict[str, List[float]] = {}

    # Parallelize across models and folds
    for model_name in ["cox", "rsf", "gb"]:
        model_scores = Parallel(n_jobs=cfg.n_jobs, verbose=0)(
            delayed(_evaluate_model_fold)(
                tr_idx, va_idx, x_train, y_train, cand, cfg, model_name
            )
            for tr_idx, va_idx in fold_indices
        )
        scores[model_name] = model_scores

    mean_scores = {k: float(np.mean(v)) for k, v in scores.items()}
    raw = {k: max(v - 0.5, 1e-3) for k, v in mean_scores.items()}
    total = float(sum(raw.values()))
    return {k: float(v / total) for k, v in raw.items()}


def fit_models(
    cfg: Config,
    cand: CandidateParams,
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[
    CoxnetSurvivalAnalysis, RandomSurvivalForest, GradientBoostingSurvivalAnalysis
]:
    """Fit models on the provided dataset."""
    cox, rsf, gb = make_models(
        random_state=cfg.random_state,
        cox_l1_ratio=cand.cox_l1_ratio,
        rsf_n_estimators=cfg.rsf_n_estimators,
        rsf_min_samples_split=cand.rsf_min_samples_split,
        rsf_min_samples_leaf=cand.rsf_min_samples_leaf,
        gb_n_estimators=cand.gb_n_estimators,
        gb_learning_rate=cand.gb_learning_rate,
        gb_max_depth=cand.gb_max_depth,
        gb_subsample=cand.gb_subsample,
    )
    cox.fit(x, y)
    rsf.fit(x, y)
    gb.fit(x, y)
    return cox, rsf, gb


def predict_ensemble_risk(
    cand: CandidateParams,
    weights: Dict[str, float],
    models: Tuple[
        CoxnetSurvivalAnalysis, RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    ],
    x: np.ndarray,
) -> np.ndarray:
    """Predict weighted ensemble risk score (weighted sum of z-scored base risks)."""
    cox, rsf, gb = models
    r_cox = zscore(predict_cox_risk(cox, x, cand.cox_alpha))
    r_rsf = zscore(rsf.predict(x))
    r_gb = zscore(gb.predict(x))

    return (
        float(weights.get("cox", 1.0)) * r_cox
        + float(weights.get("rsf", 1.0)) * r_rsf
        + float(weights.get("gb", 1.0)) * r_gb
    )


def save_test_results(
    cfg: Config,
    model_name: str,
    ids: np.ndarray,
    risk_scores: np.ndarray,
    params: Dict[str, Any],
) -> None:
    """Save test predictions + parameters into results/<model_name>/."""
    model_dir = cfg.results_dir / model_name
    ensure_dir(model_dir)

    out_df = pd.DataFrame({"ID": ids, "risk_score": risk_scores}).set_index("ID")
    out_df.to_csv(model_dir / "Y_test.csv")
    save_json(model_dir / "parameters.json", params)


def run_pipeline(cfg: Config) -> None:
    """End-to-end: fit features, tune, validate, refit, predict test, save results."""
    ensure_dir(cfg.artifacts_dir)
    ensure_dir(cfg.results_dir)

    # Load and clean.
    clinical_train = clean_clinical(
        read_clinical_csv(cfg.data_dir / "X_train" / "clinical_train.csv")
    )
    molecular_train = read_molecular_csv(
        cfg.data_dir / "X_train" / "molecular_train.csv"
    )
    target_train = clean_target(read_target_csv(cfg.data_dir / "target_train.csv"))

    train_df = clinical_train.merge(target_train, on="ID", how="inner")
    if train_df.empty:
        raise ValueError("No rows after merging clinical_train and target_train by ID.")

    # Hold-out validation split by ID (stratified on status).
    ids = train_df["ID"].to_numpy()
    status = train_df["OS_STATUS"].astype(int).to_numpy()

    id_tr, id_va = train_test_split(
        ids,
        test_size=cfg.val_fraction,
        random_state=cfg.random_state,
        stratify=status,
    )

    train_sub = train_df[train_df["ID"].isin(id_tr)].copy()
    val_sub = train_df[train_df["ID"].isin(id_va)].copy()

    mol_tr = molecular_train[molecular_train["ID"].isin(set(id_tr))].copy()
    mol_va = molecular_train[molecular_train["ID"].isin(set(id_va))].copy()

    # Fit feature artifacts ONLY on training subset (prevents leakage in tuning/validation).
    feat_tr = fit_feature_artifacts(cfg, train_sub, mol_tr)
    x_tr = transform_features(cfg, feat_tr, train_sub, mol_tr)
    x_va = transform_features(cfg, feat_tr, val_sub, mol_va)

    y_tr = to_structured_y(train_sub[["OS_STATUS", "OS_YEARS"]])
    y_va = to_structured_y(val_sub[["OS_STATUS", "OS_YEARS"]])
    status_tr = train_sub["OS_STATUS"].astype(int).to_numpy()

    # Tune on training subset using CV.
    best_cand, tuning_history = tune_hyperparams(cfg, x_tr, y_tr, status_tr)
    weights = derive_weights(cfg, x_tr, y_tr, status_tr, best_cand)

    # Fit on training subset and validate on holdout.
    models_tr = fit_models(cfg, best_cand, x_tr, y_tr)
    risk_va = predict_ensemble_risk(best_cand, weights, models_tr, x_va)
    val_ipcw = ipcw_cindex(y_tr, y_va, risk_va, cfg.tau_years)

    pd.DataFrame({"ID": val_sub["ID"].to_numpy(), "risk_score": risk_va}).to_csv(
        cfg.artifacts_dir / "val_predictions.csv",
        index=False,
    )
    save_json(
        cfg.artifacts_dir / "val_metrics.json", {"ipcw_cindex_tau7y": float(val_ipcw)}
    )
    save_json(cfg.artifacts_dir / "tuning_results.json", tuning_history)
    save_json(cfg.artifacts_dir / "best_params.json", asdict(best_cand))
    save_json(cfg.artifacts_dir / "ensemble_weights.json", weights)

    # Refit on FULL training (cleaned) for final test predictions.
    feat_full = fit_feature_artifacts(cfg, train_df, molecular_train)
    x_all = transform_features(cfg, feat_full, train_df, molecular_train)
    y_all = to_structured_y(train_df[["OS_STATUS", "OS_YEARS"]])

    models_full = fit_models(cfg, best_cand, x_all, y_all)

    joblib.dump(feat_full, cfg.artifacts_dir / "feature_artifacts.joblib", compress=3)
    joblib.dump(models_full, cfg.artifacts_dir / "models.joblib", compress=3)

    save_json(
        cfg.artifacts_dir / "meta.json",
        {
            "val_ipcw_cindex_tau7y": float(val_ipcw),
            "n_train": int(x_all.shape[0]),
            "n_features": int(x_all.shape[1]),
            "config": {
                **asdict(cfg),
                "data_dir": str(cfg.data_dir),
                "artifacts_dir": str(cfg.artifacts_dir),
                "results_dir": str(cfg.results_dir),
                "out_csv": str(cfg.out_csv),
            },
        },
    )

    # Predict on test.
    clinical_test = clean_clinical(
        read_clinical_csv(cfg.data_dir / "X_test" / "clinical_test.csv")
    )
    molecular_test = read_molecular_csv(cfg.data_dir / "X_test" / "molecular_test.csv")

    x_test = transform_features(cfg, feat_full, clinical_test, molecular_test)
    test_ids = clinical_test["ID"].to_numpy()

    cox, rsf, gb = models_full
    risk_cox = predict_cox_risk(cox, x_test, best_cand.cox_alpha)
    risk_rsf = rsf.predict(x_test)
    risk_gb = gb.predict(x_test)
    risk_ens = predict_ensemble_risk(best_cand, weights, models_full, x_test)

    # Save per-model results.
    save_test_results(
        cfg,
        "coxnet",
        test_ids,
        risk_cox,
        {
            "model": "CoxnetSurvivalAnalysis",
            "tuned": {
                "cox_l1_ratio": best_cand.cox_l1_ratio,
                "cox_alpha_target": best_cand.cox_alpha,
            },
            "alphas_grid": getattr(cox, "alphas_", []).tolist(),
            "feature_dim": int(x_test.shape[1]),
        },
    )
    save_test_results(
        cfg,
        "rsf",
        test_ids,
        risk_rsf,
        {
            "model": "RandomSurvivalForest",
            "tuned": {
                "n_estimators": int(cfg.rsf_n_estimators),
                "min_samples_split": int(best_cand.rsf_min_samples_split),
                "min_samples_leaf": int(best_cand.rsf_min_samples_leaf),
                "max_features": "sqrt",
            },
            "feature_dim": int(x_test.shape[1]),
        },
    )
    save_test_results(
        cfg,
        "gbsa",
        test_ids,
        risk_gb,
        {
            "model": "GradientBoostingSurvivalAnalysis",
            "tuned": {
                "n_estimators": int(best_cand.gb_n_estimators),
                "learning_rate": float(best_cand.gb_learning_rate),
                "max_depth": int(best_cand.gb_max_depth),
                "subsample": float(best_cand.gb_subsample),
            },
            "feature_dim": int(x_test.shape[1]),
        },
    )
    save_test_results(
        cfg,
        "ensemble",
        test_ids,
        risk_ens,
        {
            "model": "WeightedZScoreEnsemble(coxnet+rsf+gbsa)",
            "candidate_params": asdict(best_cand),
            "weights": weights,
            "feature_dim": int(x_test.shape[1]),
        },
    )

    # Submission = ensemble.
    submission = pd.DataFrame({"ID": test_ids, "risk_score": risk_ens}).set_index("ID")
    submission.to_csv(cfg.out_csv)

    print(f"Validation IPCW-C-index@{cfg.tau_years}y: {val_ipcw:.6f}")
    print(f"Wrote: {cfg.out_csv}")
    print(f"Results: {cfg.results_dir}")


def parse_args() -> Config:
    """Parse CLI args (defaults already usable)."""
    defaults = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=str(defaults.data_dir))
    p.add_argument("--artifacts_dir", type=str, default=str(defaults.artifacts_dir))
    p.add_argument("--results_dir", type=str, default=str(defaults.results_dir))
    p.add_argument("--out_csv", type=str, default=str(defaults.out_csv))

    p.add_argument("--tau_years", type=float, default=defaults.tau_years)
    p.add_argument("--val_fraction", type=float, default=defaults.val_fraction)
    p.add_argument("--cv_splits", type=int, default=defaults.cv_splits)
    p.add_argument("--tuning_iters", type=int, default=defaults.tuning_iters)
    p.add_argument("--random_state", type=int, default=defaults.random_state)
    p.add_argument("--n_jobs", type=int, default=defaults.n_jobs)

    p.add_argument("--top_k_genes", type=int, default=defaults.top_k_genes)
    p.add_argument(
        "--cyto_tfidf_max_features", type=int, default=defaults.cyto_tfidf_max_features
    )
    p.add_argument(
        "--cyto_char_ngram_min", type=int, default=defaults.cyto_char_ngram_min
    )
    p.add_argument(
        "--cyto_char_ngram_max", type=int, default=defaults.cyto_char_ngram_max
    )

    p.add_argument(
        "--variance_threshold", type=float, default=defaults.variance_threshold
    )

    args = p.parse_args()
    return Config(
        data_dir=Path(args.data_dir),
        artifacts_dir=Path(args.artifacts_dir),
        results_dir=Path(args.results_dir),
        out_csv=Path(args.out_csv),
        tau_years=args.tau_years,
        random_state=args.random_state,
        val_fraction=args.val_fraction,
        cv_splits=args.cv_splits,
        tuning_iters=args.tuning_iters,
        n_jobs=args.n_jobs,
        top_k_genes=args.top_k_genes,
        cyto_tfidf_max_features=args.cyto_tfidf_max_features,
        cyto_char_ngram_min=args.cyto_char_ngram_min,
        cyto_char_ngram_max=args.cyto_char_ngram_max,
        variance_threshold=args.variance_threshold,
    )


def main() -> None:
    """CLI entrypoint."""
    cfg = parse_args()
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
