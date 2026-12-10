#!/usr/bin/env python3
"""Survival models + tuning utilities for right-censored risk ranking.

Implements:
- CoxnetSurvivalAnalysis (elastic-net Cox)
- RandomSurvivalForest
- GradientBoostingSurvivalAnalysis
- Simple weighted ensemble on z-scored risks
- Random-search tuning using stratified CV on OS_STATUS and IPCW C-index @ tau

Outputs:
- Risk scores can be mapped to [0, 1] with a strictly monotone transform. The
  provided rank-based transform preserves ordering exactly.

Dependencies:
- scikit-survival (sksurv)
- numpy
- scikit-learn
- joblib (optional, for parallelism)

Docs:
- https://scikit-survival.readthedocs.io/
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw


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


@dataclass(frozen=True)
class ModelRanges:
    """Hyperparameter ranges and fixed settings."""

    tau_years: float = 7.0
    random_state: int = 42

    cv_splits: int = 5
    tuning_iters: int = 25
    n_jobs: int = -1

    rsf_n_estimators: int = 800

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
            estimate=np.asarray(risk_scores, dtype=float),
            tau=float(tau_years),
        )[0]
    )


def zscore(x: np.ndarray) -> np.ndarray:
    """Z-score normalization with numerical stability."""
    x = np.asarray(x, dtype=float)
    return (x - float(np.mean(x))) / (float(np.std(x)) + 1e-12)


def risk_to_unit_interval(scores: np.ndarray, method: str = "rank") -> np.ndarray:
    """Map risk scores to [0, 1] with a strictly monotone transform.

    Args:
        scores: Raw risk scores.
        method: "rank" (recommended) or "minmax".

    Returns:
        Array in [0, 1] preserving ordering.

    Notes:
        Rank mapping preserves ordering exactly (stable; ties averaged).
    """
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return s

    m = method.strip().lower()
    if m == "minmax":
        lo = float(np.min(s))
        hi = float(np.max(s))
        if hi - lo < 1e-12:
            return np.zeros_like(s)
        return (s - lo) / (hi - lo)

    if m != "rank":
        raise ValueError(f"Unknown method: {method}")

    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(s.size, dtype=float)

    sorted_s = s[order]
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg = float(np.mean(ranks[order[i:j]]))
            ranks[order[i:j]] = avg
        i = j

    if s.size == 1:
        return np.zeros_like(s, dtype=float)
    return ranks / float(s.size - 1)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """Sample from log-uniform(low, high)."""
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_candidate(ranges: ModelRanges, rng: np.random.Generator) -> CandidateParams:
    """Sample a random hyperparameter candidate."""
    return CandidateParams(
        cox_alpha=_log_uniform(rng, ranges.cox_alpha_min, ranges.cox_alpha_max),
        cox_l1_ratio=float(
            rng.uniform(ranges.cox_l1_ratio_min, ranges.cox_l1_ratio_max)
        ),
        rsf_min_samples_split=int(
            rng.integers(
                ranges.rsf_min_samples_split_min, ranges.rsf_min_samples_split_max + 1
            )
        ),
        rsf_min_samples_leaf=int(
            rng.integers(
                ranges.rsf_min_samples_leaf_min, ranges.rsf_min_samples_leaf_max + 1
            )
        ),
        gb_n_estimators=int(
            rng.integers(ranges.gb_n_estimators_min, ranges.gb_n_estimators_max + 1)
        ),
        gb_learning_rate=_log_uniform(
            rng, ranges.gb_learning_rate_min, ranges.gb_learning_rate_max
        ),
        gb_max_depth=int(
            rng.integers(ranges.gb_max_depth_min, ranges.gb_max_depth_max + 1)
        ),
        gb_subsample=float(
            rng.uniform(ranges.gb_subsample_min, ranges.gb_subsample_max)
        ),
    )


class CoxnetModel:
    """Cox elastic-net model wrapper (CoxnetSurvivalAnalysis)."""

    def __init__(self, l1_ratio: float) -> None:
        self._model = CoxnetSurvivalAnalysis(
            l1_ratio=float(l1_ratio),
            alpha_min_ratio=0.01,
            n_alphas=100,
            max_iter=20000,
            tol=1e-9,
        )

    @property
    def model(self) -> CoxnetSurvivalAnalysis:
        return self._model

    def fit(self, x: np.ndarray, y: np.ndarray) -> "CoxnetModel":
        self._model.fit(x, y)
        return self

    def predict_risk(self, x: np.ndarray, alpha_target: float) -> np.ndarray:
        """Predict linear risk score using the closest alpha in the fitted path."""
        alphas = np.asarray(self._model.alphas_, dtype=float)
        if alphas.size == 0:
            raise RuntimeError("CoxnetModel must be fitted before predicting.")
        idx = int(np.argmin(np.abs(alphas - float(alpha_target))))
        coef = np.asarray(self._model.coef_[:, idx], dtype=float)
        return np.asarray(x @ coef, dtype=float)


class RSFModel:
    """Random Survival Forest wrapper."""

    def __init__(
        self,
        n_estimators: int,
        min_samples_split: int,
        min_samples_leaf: int,
        random_state: int,
    ) -> None:
        self._model = RandomSurvivalForest(
            n_estimators=int(n_estimators),
            min_samples_split=int(min_samples_split),
            min_samples_leaf=int(min_samples_leaf),
            max_features="sqrt",
            n_jobs=1,
            random_state=int(random_state),
        )

    @property
    def model(self) -> RandomSurvivalForest:
        return self._model

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RSFModel":
        self._model.fit(x, y)
        return self

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(x), dtype=float)


class GBSAModel:
    """Gradient Boosting Survival Analysis wrapper."""

    def __init__(
        self,
        n_estimators: int,
        learning_rate: float,
        max_depth: int,
        subsample: float,
        random_state: int,
    ) -> None:
        self._model = GradientBoostingSurvivalAnalysis(
            n_estimators=int(n_estimators),
            learning_rate=float(learning_rate),
            max_depth=int(max_depth),
            subsample=float(subsample),
            random_state=int(random_state),
        )

    @property
    def model(self) -> GradientBoostingSurvivalAnalysis:
        return self._model

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GBSAModel":
        self._model.fit(x, y)
        return self

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(x), dtype=float)


@dataclass(frozen=True)
class FittedModels:
    """Container for fitted models."""

    cox: CoxnetModel
    rsf: RSFModel
    gb: GBSAModel


class EnsembleModel:
    """Weighted ensemble of (cox, rsf, gb) using z-scored risks."""

    def __init__(self, weights: Dict[str, float]) -> None:
        self._weights = dict(weights)

    @property
    def weights(self) -> Dict[str, float]:
        return dict(self._weights)

    def predict(
        self, models: FittedModels, x: np.ndarray, cox_alpha: float
    ) -> np.ndarray:
        r_cox = zscore(models.cox.predict_risk(x, alpha_target=cox_alpha))
        r_rsf = zscore(models.rsf.predict_risk(x))
        r_gb = zscore(models.gb.predict_risk(x))
        return (
            float(self._weights.get("cox", 1.0)) * r_cox
            + float(self._weights.get("rsf", 1.0)) * r_rsf
            + float(self._weights.get("gb", 1.0)) * r_gb
        )


def fit_all_models(
    ranges: ModelRanges, cand: CandidateParams, x: np.ndarray, y: np.ndarray
) -> FittedModels:
    """Fit Coxnet/RSF/GBSA with candidate hyperparameters."""
    cox = CoxnetModel(l1_ratio=cand.cox_l1_ratio).fit(x, y)
    rsf = RSFModel(
        n_estimators=ranges.rsf_n_estimators,
        min_samples_split=cand.rsf_min_samples_split,
        min_samples_leaf=cand.rsf_min_samples_leaf,
        random_state=ranges.random_state,
    ).fit(x, y)
    gb = GBSAModel(
        n_estimators=cand.gb_n_estimators,
        learning_rate=cand.gb_learning_rate,
        max_depth=cand.gb_max_depth,
        subsample=cand.gb_subsample,
        random_state=ranges.random_state,
    ).fit(x, y)
    return FittedModels(cox=cox, rsf=rsf, gb=gb)


def _score_fold_ensemble(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    cand: CandidateParams,
    ranges: ModelRanges,
) -> float:
    x_tr, x_va = x[tr_idx], x[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]

    models = fit_all_models(ranges, cand, x_tr, y_tr)
    ens = EnsembleModel(weights={"cox": 1.0, "rsf": 1.0, "gb": 1.0})
    risk = ens.predict(models, x_va, cox_alpha=cand.cox_alpha)
    return ipcw_cindex(y_tr, y_va, risk, tau_years=ranges.tau_years)


def tune_random_search(
    ranges: ModelRanges,
    x: np.ndarray,
    y: np.ndarray,
    status: np.ndarray,
) -> Tuple[CandidateParams, List[Dict[str, Any]]]:
    """Random search over candidates using stratified CV on OS_STATUS."""
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(ranges.random_state)
    cv = StratifiedKFold(
        n_splits=ranges.cv_splits, shuffle=True, random_state=ranges.random_state
    )
    folds = list(cv.split(x, status))

    best: Optional[CandidateParams] = None
    best_score = -1.0
    history: List[Dict[str, Any]] = []

    try:
        from joblib import Parallel, delayed  # type: ignore

        use_parallel = ranges.n_jobs != 1
    except Exception:
        Parallel = None  # type: ignore
        delayed = None  # type: ignore
        use_parallel = False

    for it in range(ranges.tuning_iters):
        cand = sample_candidate(ranges, rng)

        if use_parallel and Parallel is not None and delayed is not None:
            scores = Parallel(n_jobs=ranges.n_jobs)(
                delayed(_score_fold_ensemble)(tr, va, x, y, cand, ranges)
                for tr, va in folds
            )
        else:
            scores = [
                _score_fold_ensemble(tr, va, x, y, cand, ranges) for tr, va in folds
            ]

        mean_score = float(np.mean(scores))
        history.append(
            {"iter": it + 1, "mean_ipcw_cindex": mean_score, "params": asdict(cand)}
        )

        if mean_score > best_score:
            best_score = mean_score
            best = cand

    if best is None:
        raise RuntimeError("No candidate evaluated.")
    return best, history


def _score_fold_single(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    cand: CandidateParams,
    ranges: ModelRanges,
    which: str,
) -> float:
    x_tr, x_va = x[tr_idx], x[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]

    models = fit_all_models(ranges, cand, x_tr, y_tr)
    if which == "cox":
        risk = models.cox.predict_risk(x_va, alpha_target=cand.cox_alpha)
    elif which == "rsf":
        risk = models.rsf.predict_risk(x_va)
    elif which == "gb":
        risk = models.gb.predict_risk(x_va)
    else:
        raise ValueError(f"Unknown model: {which}")

    return ipcw_cindex(y_tr, y_va, risk, tau_years=ranges.tau_years)


def estimate_weights(
    ranges: ModelRanges,
    x: np.ndarray,
    y: np.ndarray,
    status: np.ndarray,
    cand: CandidateParams,
) -> Dict[str, float]:
    """Estimate ensemble weights from per-model CV IPCW-C-index."""
    from sklearn.model_selection import StratifiedKFold

    cv = StratifiedKFold(
        n_splits=ranges.cv_splits, shuffle=True, random_state=ranges.random_state
    )
    folds = list(cv.split(x, status))

    try:
        from joblib import Parallel, delayed  # type: ignore

        use_parallel = ranges.n_jobs != 1
    except Exception:
        Parallel = None  # type: ignore
        delayed = None  # type: ignore
        use_parallel = False

    mean_scores: Dict[str, float] = {}
    for which in ["cox", "rsf", "gb"]:
        if use_parallel and Parallel is not None and delayed is not None:
            scores = Parallel(n_jobs=ranges.n_jobs)(
                delayed(_score_fold_single)(tr, va, x, y, cand, ranges, which)
                for tr, va in folds
            )
        else:
            scores = [
                _score_fold_single(tr, va, x, y, cand, ranges, which)
                for tr, va in folds
            ]
        mean_scores[which] = float(np.mean(scores))

    raw = {k: max(v - 0.5, 1e-3) for k, v in mean_scores.items()}
    total = float(sum(raw.values()))
    return {k: float(v / total) for k, v in raw.items()}
