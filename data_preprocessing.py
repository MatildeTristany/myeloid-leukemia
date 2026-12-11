#!/usr/bin/env python3
"""
Data loading + preprocessing for the Myeloid Leukemia survival challenge.

This module exposes:
- small, reusable preprocessing utilities (scaling, encoding, binning, transforms,
  missing values, outliers, duplicates, noise filtering, feature selection,
  dimensionality reduction)
- a single high-level `Preprocessor` class used by the training pipeline

Clinical: one row per patient
Molecular: one row per mutation per patient
Target: per patient, (OS_YEARS, OS_STATUS)
"""

from __future__ import annotations

import csv
from functools import partial
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    StandardScaler,
)

ClinicalDf = pd.DataFrame
MolecularDf = pd.DataFrame
TargetDf = pd.DataFrame


# -----------------------------
# Generic preprocessing helpers
# -----------------------------


def remove_duplicates(df: pd.DataFrame, subset: Sequence[str]) -> pd.DataFrame:
    """Remove duplicate rows based on a subset of columns."""
    return df.drop_duplicates(subset=list(subset), keep="first").copy()


def treat_outliers_zscore(
    df: pd.DataFrame,
    columns: Sequence[str],
    z: float = 4.0,
    clip: bool = True,
) -> pd.DataFrame:
    """Outlier treatment using z-score rule.

    If clip=True, clips to mean +/- z*std; else drops rows containing outliers.
    """
    out = df.copy()
    cols = list(columns)
    vals = out[cols].to_numpy(dtype=float)
    mean = np.nanmean(vals, axis=0)
    std = np.nanstd(vals, axis=0) + 1e-12
    zscores = (vals - mean) / std
    mask = np.abs(zscores) <= z

    if clip:
        lo = mean - z * std
        hi = mean + z * std
        out.loc[:, cols] = np.clip(vals, lo, hi)
        return out

    keep_rows = np.all(mask, axis=1)
    return out.loc[keep_rows].copy()


def treat_outliers_iqr(
    df: pd.DataFrame,
    columns: Sequence[str],
    k: float = 3.0,
    clip: bool = True,
) -> pd.DataFrame:
    """Outlier treatment using IQR rule.

    If clip=True, clips to [Q1-k*IQR, Q3+k*IQR]; else drops rows containing outliers.
    """
    out = df.copy()
    cols = list(columns)
    vals = out[cols].to_numpy(dtype=float)
    q1 = np.nanpercentile(vals, 25, axis=0)
    q3 = np.nanpercentile(vals, 75, axis=0)
    iqr = (q3 - q1) + 1e-12
    lo = q1 - k * iqr
    hi = q3 + k * iqr

    if clip:
        out.loc[:, cols] = np.clip(vals, lo, hi)
        return out

    keep_rows = np.all((vals >= lo) & (vals <= hi), axis=1)
    return out.loc[keep_rows].copy()


def noise_filter_moving_average(series: pd.Series, window: int = 3) -> pd.Series:
    """Simple moving-average smoother (mostly useful for time series)."""
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=1, center=True).mean()


def get_scaler(method: str) -> Any:
    """Factory for scaling/normalization transformers.

    Args:
        method: "standard" (z-score) or "minmax".
    """
    m = method.strip().lower()
    if m == "standard":
        return StandardScaler()
    if m == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Unknown scaling method: {method}")


def get_encoder(method: str) -> Any:
    """Factory for categorical encoders.

    Args:
        method: "onehot" or "label".
    """
    m = method.strip().lower()
    if m == "onehot":
        return _make_onehot()
    if m == "label":
        return LabelEncoder()
    raise ValueError(f"Unknown encoding method: {method}")


def get_binner(
    n_bins: int = 10,
    strategy: str = "quantile",
    encode: str = "onehot-dense",
) -> KBinsDiscretizer:
    """Factory for discretization/binning."""
    return KBinsDiscretizer(n_bins=n_bins, strategy=strategy, encode=encode)


def get_power_transformer(method: str = "yeo-johnson") -> PowerTransformer:
    """Factory for power transformations.

    Use method="box-cox" only if data is strictly positive.
    """
    return PowerTransformer(method=method, standardize=False)


def variance_feature_selector(threshold: float = 0.0) -> VarianceThreshold:
    """Variance-threshold feature selector."""
    return VarianceThreshold(threshold=threshold)


def select_k_best(
    x: np.ndarray,
    y: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, SelectKBest]:
    """SelectKBest(mutual_info_regression) wrapper."""
    skb = SelectKBest(score_func=mutual_info_regression, k=k)
    x_sel = skb.fit_transform(x, y)
    return x_sel, skb


def pca_reduce(x: np.ndarray, n_components: int, random_state: int = 42) -> Tuple[np.ndarray, PCA]:
    """Dimensionality reduction via PCA."""
    pca = PCA(n_components=n_components, random_state=random_state)
    x_red = pca.fit_transform(x)
    return x_red, pca


# -----------------------------
# Domain-specific preprocessing
# -----------------------------


def _make_onehot() -> OneHotEncoder:
    """Create OneHotEncoder compatible with multiple sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _parse_number_series(series: pd.Series) -> pd.Series:
    """Parse numbers robustly (handles decimal commas and stray chars)."""
    s = series.astype(str).str.strip()
    s = s.str.replace(r"(?<=\d),(?=\d)", ".", regex=True)
    s = s.str.replace(r"[^0-9eE\.\+\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names for robust loading."""
    out = df.copy()
    out.columns = [str(c).strip().upper() for c in out.columns]
    return out


def _read_csv_robust(path: Path) -> pd.DataFrame:
    """Read CSV with delimiter sniffing fallback."""
    try:
        return pd.read_csv(path)
    except Exception:
        sample = path.read_text(encoding="utf-8", errors="ignore")[:4096]
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t"])
        return pd.read_csv(path, sep=dialect.delimiter)


@dataclass(frozen=True)
class DataPaths:
    """Filesystem layout for the challenge data."""
    data_dir: Path

    def clinical_train(self) -> Path:
        return self.data_dir / "X_train" / "clinical_train.csv"

    def molecular_train(self) -> Path:
        return self.data_dir / "X_train" / "molecular_train.csv"

    def target_train(self) -> Path:
        return self.data_dir / "target_train.csv"

    def clinical_test(self) -> Path:
        return self.data_dir / "X_test" / "clinical_test.csv"

    def molecular_test(self) -> Path:
        return self.data_dir / "X_test" / "molecular_test.csv"


class DataLoader:
    """Loads and validates challenge CSV files."""

    CLINICAL_REQUIRED = {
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
    MOLECULAR_REQUIRED = {"ID", "GENE", "EFFECT", "VAF", "DEPTH"}
    TARGET_REQUIRED = {"ID", "OS_YEARS", "OS_STATUS"}

    def read_clinical(self, path: Path) -> ClinicalDf:
        df = _read_csv_robust(path)
        missing = self.CLINICAL_REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"Clinical CSV missing columns: {sorted(missing)}")
        df["ID"] = df["ID"].astype(str)
        return df

    def read_molecular(self, path: Path) -> MolecularDf:
        df = _read_csv_robust(path)
        missing = self.MOLECULAR_REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"Molecular CSV missing columns: {sorted(missing)}")
        df["ID"] = df["ID"].astype(str)
        return df

    def read_target(self, path: Path) -> TargetDf:
        df = _read_csv_robust(path)
        df = _normalize_columns(df)
        required = {c.upper() for c in self.TARGET_REQUIRED}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Target CSV missing columns: {sorted(missing)}")
        df = df.rename(columns={"ID": "ID", "OS_YEARS": "OS_YEARS", "OS_STATUS": "OS_STATUS"})
        df["ID"] = df["ID"].astype(str)
        return df[["ID", "OS_YEARS", "OS_STATUS"]]


def clean_clinical(clinical: ClinicalDf) -> ClinicalDf:
    """Coerce numeric clinical fields; deduplicate by ID."""
    df = remove_duplicates(clinical, subset=["ID"])
    numeric_cols = ["BM_BLAST", "WBC", "ANC", "MONOCYTES", "HB", "PLT"]
    for col in numeric_cols:
        df[col] = _parse_number_series(df[col])
    df["CENTER"] = df["CENTER"].astype(str).fillna("UNKNOWN")
    df["CYTOGENETICS"] = df["CYTOGENETICS"].fillna("").astype(str)
    return df


def clean_target(target: TargetDf) -> TargetDf:
    """Clean target table; ensure OS_STATUS in {0,1} and OS_YEARS finite."""
    df = remove_duplicates(target, subset=["ID"])
    years = _parse_number_series(df["OS_YEARS"])
    status = _parse_number_series(df["OS_STATUS"])

    if status.isna().mean() > 0.2:
        s = df["OS_STATUS"].astype(str).str.strip().str.lower()
        mapping = {
            "0": 0, "1": 1,
            "alive": 0, "living": 0, "censored": 0, "no": 0, "false": 0,
            "dead": 1, "deceased": 1, "death": 1, "yes": 1, "true": 1,
        }
        status = s.map(mapping)
        status = pd.to_numeric(status, errors="coerce")

    uniq = sorted([v for v in status.dropna().unique().tolist()])
    if uniq == [1, 2]:
        status = status.map({1: 0, 2: 1})

    out = pd.DataFrame({"ID": df["ID"].astype(str), "OS_YEARS": years, "OS_STATUS": status})
    ok = out["OS_YEARS"].notna() & np.isfinite(out["OS_YEARS"].to_numpy(dtype=float, na_value=np.nan))
    ok &= out["OS_STATUS"].isin([0, 1])

    if not ok.any():
        raise ValueError("After cleaning, target_train has no valid rows.")

    out = out.loc[ok].copy()
    out["OS_YEARS"] = out["OS_YEARS"].astype(float).clip(lower=0.0)
    out["OS_STATUS"] = out["OS_STATUS"].astype(int)
    return out


def build_clinical_features(clinical: ClinicalDf) -> ClinicalDf:
    """Add engineered clinical features (log1p + ratios)."""
    df = clinical.copy()

    def safe_log1p(x: pd.Series) -> pd.Series:
        x_num = _parse_number_series(x).clip(lower=0.0)
        return np.log1p(x_num)

    def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
        a_num = _parse_number_series(a)
        b_num = _parse_number_series(b).replace(0.0, np.nan)
        return a_num / b_num

    df["LOG_WBC"] = safe_log1p(df["WBC"])
    df["LOG_ANC"] = safe_log1p(df["ANC"])
    df["LOG_MONOCYTES"] = safe_log1p(df["MONOCYTES"])
    df["LOG_PLT"] = safe_log1p(df["PLT"])
    df["LOG_BM_BLAST"] = safe_log1p(df["BM_BLAST"])

    df["RATIO_ANC_WBC"] = safe_div(df["ANC"], df["WBC"])
    df["RATIO_MONO_WBC"] = safe_div(df["MONOCYTES"], df["WBC"])
    df["RATIO_PLT_HB"] = safe_div(df["PLT"], df["HB"])
    return df


def pick_top_genes(molecular: MolecularDf, top_k: int) -> List[str]:
    """Select top-k genes by mutation row count."""
    return molecular["GENE"].astype(str).value_counts().head(top_k).index.tolist()


def aggregate_molecular(
    molecular: MolecularDf,
    top_genes: Sequence[str],
    clip_vaf_min: float,
    clip_vaf_max: float,
    effect_categories: Optional[Sequence[str]] = None,
    *,
    add_missing_indicators: bool = False,
    pool_rare_genes: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Aggregate per-mutation rows into fixed patient-level molecular features."""
    df = molecular.copy()
    df["ID"] = df["ID"].astype(str)
    df["GENE"] = df["GENE"].astype(str)
    df["EFFECT"] = df["EFFECT"].astype(str)
    df["VAF"] = _parse_number_series(df["VAF"]).clip(clip_vaf_min, clip_vaf_max)
    df["DEPTH"] = _parse_number_series(df["DEPTH"])

    global_stats = df.groupby("ID").agg(
        n_mutations=("GENE", "size"),
        n_genes_mutated=("GENE", pd.Series.nunique),
        vaf_mean=("VAF", "mean"),
        vaf_max=("VAF", "max"),
        vaf_sum=("VAF", "sum"),
        depth_mean=("DEPTH", "mean"),
        depth_max=("DEPTH", "max"),
    )

    eff_counts = df.assign(_one=1).pivot_table(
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

    top_df = df[df["GENE"].isin(set(top_genes))].copy()
    gene_agg = (
        top_df.groupby(["ID", "GENE"])
        .agg(gene_count=("GENE", "size"), gene_max_vaf=("VAF", "max"))
        .reset_index()
    )

    count_wide = gene_agg.pivot_table(index="ID", columns="GENE", values="gene_count", fill_value=0)
    maxvaf_wide = gene_agg.pivot_table(index="ID", columns="GENE", values="gene_max_vaf", fill_value=0.0)

    for gene in top_genes:
        if gene not in count_wide.columns:
            count_wide[gene] = 0
        if gene not in maxvaf_wide.columns:
            maxvaf_wide[gene] = 0.0

    count_wide = count_wide[list(top_genes)]
    maxvaf_wide = maxvaf_wide[list(top_genes)]
    count_wide.columns = [f"gene_count__{g}" for g in count_wide.columns]
    maxvaf_wide.columns = [f"gene_max_vaf__{g}" for g in maxvaf_wide.columns]

    tables = [global_stats, eff_counts, count_wide, maxvaf_wide]
    if add_missing_indicators:
        global_stats["has_molecular_record"] = 1
        global_stats["has_missing_vaf"] = df["VAF"].isna().groupby(df["ID"]).any()
    if pool_rare_genes:
        rare_rows = df.loc[~df["GENE"].isin(top_genes)]
        rare_counts = (
            rare_rows.groupby(["ID", "EFFECT"]).size().unstack(fill_value=0)
            .reindex(columns=effect_categories_out, fill_value=0)
        )
        tables.append(rare_counts.add_prefix("rare_gene_effect_count__"))

    mol_table = pd.concat(tables, axis=1).fillna(0.0)
    mol_table.index.name = "ID"
    return mol_table, effect_categories_out


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for preprocessing and feature extraction."""
    top_k_genes: int = 200
    cyto_tfidf_max_features: int = 512
    cyto_char_ngram_min: int = 3
    cyto_char_ngram_max: int = 5
    clip_vaf_min: float = 0.0
    clip_vaf_max: float = 1.0

    # Scaling/Normalization
    scaling_method: str = "standard"  # "standard" or "minmax"

    # Outlier Treatment
    outlier_method: str = "none"  # "none", "zscore", "iqr"
    outlier_columns: Tuple[str, ...] = ("BM_BLAST", "WBC", "ANC", "MONOCYTES", "HB", "PLT")
    outlier_z: float = 4.0
    outlier_iqr_k: float = 3.0
    outlier_clip: bool = True

    # Discretization/Binning
    binning_cols: Tuple[str, ...] = ()
    binning_n_bins: int = 10
    binning_strategy: str = "quantile"
    binning_encode: str = "onehot-dense"

    # Mathematical Transformations
    power_transform_method: str = "none"  # "none", "yeo-johnson", "box-cox"
    power_transform_cols: Tuple[str, ...] = ()

    # Feature Selection
    variance_threshold: float = 0.0
    kbest_k: Optional[int] = None

    # Dimensionality Reduction
    pca_components: Optional[int] = None
    pca_random_state: int = 42

    # Optional training experiments. Defaults preserve the challenge workflow.
    kbest_method: str = "mutual_info"  # "mutual_info" or "cox"
    selection_random_state: Optional[int] = None
    add_missing_indicators: bool = False
    min_gene_patients: Optional[int] = None


class Preprocessor:
    """End-to-end feature builder for (clinical + molecular) -> X matrix."""

    def __init__(self, cfg: PreprocessConfig) -> None:
        self._cfg = cfg
        self._top_genes: List[str] = []
        self._effect_categories: List[str] = []

        self._clinical_transformer: Optional[ColumnTransformer] = None
        self._cyto_vectorizer: Optional[TfidfVectorizer] = None

        self._var_selector: Optional[VarianceThreshold] = None
        self._kbest: Optional[SelectKBest] = None
        self._survival_feature_indices: Optional[np.ndarray] = None
        self._pca: Optional[PCA] = None

        self._power_transform_method_used: str = cfg.power_transform_method

    @property
    def cfg(self) -> PreprocessConfig:
        return self._cfg

    def fit(
        self,
        clinical: ClinicalDf,
        molecular: MolecularDf,
        y_proxy: Optional[np.ndarray] = None,
        *,
        y_survival: Optional[np.ndarray] = None,
    ) -> "Preprocessor":
        """Fit transformers on training data only.

        Args:
            clinical: Clinical training DataFrame.
            molecular: Molecular training DataFrame.
            y_proxy: Observed times for the original mutual-information selector.
            y_survival: Structured event and time outcomes for Cox feature selection.
        """
        clin = self._prepare_clinical(clinical)
        self._top_genes = pick_top_genes(molecular, self._cfg.top_k_genes)
        if self._cfg.min_gene_patients is not None:
            patient_counts = molecular.groupby("GENE")["ID"].nunique()
            common_genes = patient_counts.index[patient_counts >= self._cfg.min_gene_patients]
            self._top_genes = [gene for gene in self._top_genes if gene in common_genes]
        _, self._effect_categories = aggregate_molecular(
            molecular=molecular,
            top_genes=self._top_genes,
            clip_vaf_min=self._cfg.clip_vaf_min,
            clip_vaf_max=self._cfg.clip_vaf_max,
            effect_categories=None,
        )

        numeric_all = [
            "BM_BLAST", "WBC", "ANC", "MONOCYTES", "HB", "PLT",
            "LOG_WBC", "LOG_ANC", "LOG_MONOCYTES", "LOG_PLT", "LOG_BM_BLAST",
            "RATIO_ANC_WBC", "RATIO_MONO_WBC", "RATIO_PLT_HB",
        ]
        bin_cols = [c for c in self._cfg.binning_cols if c in numeric_all]
        power_cols = [c for c in self._cfg.power_transform_cols if c in numeric_all]
        numeric_cols = [c for c in numeric_all if c not in bin_cols]

        scaler = get_scaler(self._cfg.scaling_method)

        num_steps: List[Tuple[str, Any]] = [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ]
        pt = self._make_power_transformer_if_enabled(clin, power_cols)
        if pt is not None:
            num_steps.append(("power", pt))
        num_steps.append(("scale", scaler))
        numeric_pipe = Pipeline(steps=num_steps)

        transformers: List[Tuple[str, Any, List[str]]] = [("num", numeric_pipe, numeric_cols)]
        if bin_cols:
            bin_pipe = Pipeline(
                steps=[
                    ("impute", SimpleImputer(strategy="median")),
                    ("bin", get_binner(self._cfg.binning_n_bins, self._cfg.binning_strategy, self._cfg.binning_encode)),
                ]
            )
            transformers.append(("bin", bin_pipe, bin_cols))

        cat_pipe = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", _make_onehot()),
            ]
        )
        transformers.append(("cat", cat_pipe, ["CENTER"]))

        self._clinical_transformer = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
        )
        self._clinical_transformer.fit(clin)

        self._cyto_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(self._cfg.cyto_char_ngram_min, self._cfg.cyto_char_ngram_max),
            max_features=self._cfg.cyto_tfidf_max_features,
            lowercase=True,
        )
        self._cyto_vectorizer.fit(clin["CYTOGENETICS"].fillna("").astype(str).tolist())

        x_raw = self._transform_raw(clin, molecular)

        self._var_selector = VarianceThreshold(threshold=self._cfg.variance_threshold)
        self._var_selector.fit(x_raw)
        x_var = self._var_selector.transform(x_raw)

        self._kbest = None
        self._survival_feature_indices = None
        if self._cfg.kbest_k is not None:
            k = min(self._cfg.kbest_k, x_var.shape[1])
            if self._cfg.kbest_method == "cox":
                self._fit_survival_selector(x_var, y_survival, k)
            elif self._cfg.kbest_method == "mutual_info":
                if y_proxy is None or len(y_proxy) != len(x_var):
                    raise ValueError("Feature selection requires one observed time per training patient.")
                score_func = partial(
                    mutual_info_regression, random_state=self._cfg.selection_random_state
                )
                self._kbest = SelectKBest(score_func=score_func, k=k)
                self._kbest.fit(x_var, np.asarray(y_proxy, dtype=float))
            else:
                raise ValueError(f"Unknown kbest_method: {self._cfg.kbest_method}")

        x_sel = self._select_features(x_var)
        if self._cfg.pca_components is not None:
            self._pca = PCA(n_components=self._cfg.pca_components, random_state=self._cfg.pca_random_state)
            self._pca.fit(x_sel)

        return self

    def transform(self, clinical: ClinicalDf, molecular: MolecularDf) -> np.ndarray:
        """Transform clinical+molecular into final dense feature matrix."""
        if self._clinical_transformer is None or self._cyto_vectorizer is None or self._var_selector is None:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")

        clin = self._prepare_clinical(clinical)
        x_raw = self._transform_raw(clin, molecular)
        x_var = self._var_selector.transform(x_raw)

        x_sel = self._select_features(x_var)
        x_sel = x_sel.astype(np.float32, copy=False)

        if self._pca is not None:
            x_sel = self._pca.transform(x_sel).astype(np.float32, copy=False)

        return x_sel

    def _fit_survival_selector(
        self, features: np.ndarray, outcomes: Optional[np.ndarray], k: int
    ) -> None:
        """Rank features by the absolute univariate Cox score statistic."""
        if outcomes is None or len(outcomes) != len(features):
            raise ValueError("Cox feature selection requires an event and time for each patient.")

        # Descending follow-up times let cumulative sums represent Cox risk sets.
        # Each tied time shares one risk set under Breslow's treatment of ties.
        order = np.argsort(-outcomes["time"], kind="stable")
        times = outcomes["time"][order]
        events = outcomes["event"][order]
        ordered = features[order].astype(np.float64)
        starts = np.r_[0, np.flatnonzero(np.diff(times)) + 1]
        ends = np.r_[starts[1:], len(times)]
        event_counts = np.add.reduceat(events.astype(float), starts)
        has_event = event_counts > 0
        at_risk = ends[has_event, None]
        event_counts = event_counts[has_event, None]
        risk_mean = np.cumsum(ordered, axis=0)[ends[has_event] - 1] / at_risk
        risk_square_mean = np.cumsum(ordered ** 2, axis=0)[ends[has_event] - 1] / at_risk
        observed = ordered[events].sum(axis=0)
        expected = (event_counts * risk_mean).sum(axis=0)
        variance = (event_counts * (risk_square_mean - risk_mean ** 2)).sum(axis=0)
        scores = np.divide(
            np.abs(observed - expected),
            np.sqrt(np.maximum(variance, 0)),
            out=np.zeros(features.shape[1]),
            where=variance > 0,
        )
        self._survival_feature_indices = np.sort(np.argsort(-scores, kind="stable")[:k])

    def _select_features(self, features: np.ndarray) -> np.ndarray:
        indices = getattr(self, "_survival_feature_indices", None)
        if indices is not None:
            return features[:, indices]
        if self._kbest is not None:
            return self._kbest.transform(features)
        return features

    def get_state(self) -> Dict[str, Any]:
        """Return serializable metadata about the fitted pipeline."""
        return {
            "top_genes": self._top_genes,
            "effect_categories": self._effect_categories,
            "cfg": self._cfg.__dict__,
            "power_transform_method_used": self._power_transform_method_used,
            "has_binning": bool(self._cfg.binning_cols),
            "has_kbest": self._kbest is not None or getattr(self, "_survival_feature_indices", None) is not None,
            "has_pca": self._pca is not None,
        }

    def _prepare_clinical(self, clinical: ClinicalDf) -> ClinicalDf:
        """Clean + optional outlier treatment + feature engineering."""
        clin = clean_clinical(clinical)
        m = self._cfg.outlier_method.strip().lower()
        cols = [c for c in self._cfg.outlier_columns if c in clin.columns]
        if cols and m != "none":
            if m == "zscore":
                clin = treat_outliers_zscore(clin, cols, z=self._cfg.outlier_z, clip=self._cfg.outlier_clip)
            elif m == "iqr":
                clin = treat_outliers_iqr(clin, cols, k=self._cfg.outlier_iqr_k, clip=self._cfg.outlier_clip)
            else:
                raise ValueError(f"Unknown outlier_method: {self._cfg.outlier_method}")

        return build_clinical_features(clin)

    def _make_power_transformer_if_enabled(
        self,
        clin: ClinicalDf,
        power_cols: List[str],
    ) -> Optional[PowerTransformer]:
        """Create a PowerTransformer step if enabled.

        Uses Box-Cox only if values are strictly positive; else falls back
        to Yeo-Johnson.
        """
        method = self._cfg.power_transform_method.strip().lower()
        if method in ("none", "") or not power_cols:
            self._power_transform_method_used = "none"
            return None

        if method == "box-cox":
            vals = clin[power_cols].to_numpy(dtype=float)
            if np.nanmin(vals) <= 0.0:
                method = "yeo-johnson"

        if method not in ("yeo-johnson", "box-cox"):
            raise ValueError(f"Unknown power_transform_method: {self._cfg.power_transform_method}")

        self._power_transform_method_used = method
        return get_power_transformer(method)

    def _transform_raw(self, clin: ClinicalDf, molecular: MolecularDf) -> np.ndarray:
        """Concatenate clinical + molecular + cytogenetics TF-IDF features."""
        assert self._clinical_transformer is not None
        assert self._cyto_vectorizer is not None

        mol_table, _ = aggregate_molecular(
            molecular=molecular,
            top_genes=self._top_genes,
            clip_vaf_min=self._cfg.clip_vaf_min,
            clip_vaf_max=self._cfg.clip_vaf_max,
            effect_categories=self._effect_categories,
            add_missing_indicators=self._cfg.add_missing_indicators,
            pool_rare_genes=self._cfg.min_gene_patients is not None,
        )
        mol_table = mol_table.reindex(clin["ID"].astype(str).values).fillna(0.0)

        clin_x = self._clinical_transformer.transform(clin).astype(np.float32)
        cyto_x = self._cyto_vectorizer.transform(clin["CYTOGENETICS"].fillna("").astype(str)).toarray().astype(np.float32)
        mol_x = mol_table.to_numpy(dtype=np.float32)

        features = [clin_x, mol_x, cyto_x]
        if self._cfg.add_missing_indicators:
            missing_cyto = clin["CYTOGENETICS"].str.strip().eq("").to_numpy(dtype=np.float32)
            features.append(missing_cyto[:, None])
        return np.concatenate(features, axis=1)
