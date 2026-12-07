"""
Advanced data cleaning and imputation for survival analysis.

Handles:
- Missing value detection and imputation (KNN, Iterative, Simple)
- Outlier detection and treatment (IQR, Isolation Forest, Z-score)
- Data quality validation
- Type consistency
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import LabelEncoder


class DataCleaner:
    """Comprehensive data cleaning with multiple imputation strategies."""

    def __init__(
        self,
        numeric_impute_strategy: str = "knn",  # "knn", "iterative", "median"
        categorical_impute_strategy: str = "mode",  # "mode", "constant"
        outlier_method: str = "iqr",  # "iqr", "isolation_forest", "zscore", None
        outlier_threshold: float = 3.0,
        knn_neighbors: int = 5,
        max_iter: int = 10,
        random_state: int = 42,
    ):
        self.numeric_impute_strategy = numeric_impute_strategy
        self.categorical_impute_strategy = categorical_impute_strategy
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
        self.knn_neighbors = knn_neighbors
        self.max_iter = max_iter
        self.random_state = random_state

        self.numeric_imputer_ = None
        self.categorical_imputer_ = None
        self.outlier_detector_ = None
        self.numeric_cols_ = None
        self.categorical_cols_ = None
        self.label_encoders_ = {}

    def fit(self, df: pd.DataFrame, target_col: Optional[str] = None) -> "DataCleaner":
        """Fit cleaning parameters on training data."""
        df = df.copy()

        # Identify column types (exclude ID and target columns)
        exclude_cols = {"ID"}
        if target_col:
            exclude_cols.add(target_col)
            # Also exclude OS_STATUS if OS_YEARS is the target
            if target_col == "OS_YEARS":
                exclude_cols.add("OS_STATUS")
            elif target_col == "OS_STATUS":
                exclude_cols.add("OS_YEARS")

        self.numeric_cols_ = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col not in exclude_cols
        ]
        self.categorical_cols_ = [
            col
            for col in df.select_dtypes(exclude=[np.number]).columns
            if col not in exclude_cols
        ]

        # Fit numeric imputer
        if self.numeric_cols_:
            numeric_data = df[self.numeric_cols_]

            if self.numeric_impute_strategy == "knn":
                self.numeric_imputer_ = KNNImputer(
                    n_neighbors=self.knn_neighbors, weights="distance"
                )
            elif self.numeric_impute_strategy == "iterative":
                self.numeric_imputer_ = IterativeImputer(
                    max_iter=self.max_iter,
                    random_state=self.random_state,
                    skip_complete=True,
                )
            else:  # median or mean
                strategy = (
                    "mean" if self.numeric_impute_strategy == "mean" else "median"
                )
                self.numeric_imputer_ = SimpleImputer(strategy=strategy)

            # Fit with numpy array to avoid feature name issues
            self.numeric_imputer_.fit(numeric_data.values)

        # Fit categorical imputer
        if self.categorical_cols_:
            # First encode categories
            for col in self.categorical_cols_:
                le = LabelEncoder()
                mask = df[col].notna()
                if mask.any():
                    le.fit(df.loc[mask, col].astype(str))
                    self.label_encoders_[col] = le

            categorical_data = self._encode_categorical(df[self.categorical_cols_])

            strategy = (
                "most_frequent"
                if self.categorical_impute_strategy == "mode"
                else "constant"
            )
            self.categorical_imputer_ = SimpleImputer(
                strategy=strategy, fill_value=-1 if strategy == "constant" else None
            )
            self.categorical_imputer_.fit(categorical_data)

        # Fit outlier detector
        if self.outlier_method == "isolation_forest" and self.numeric_cols_:
            # Only fit on complete cases for outlier detection
            complete_numeric = df[self.numeric_cols_].dropna()
            if len(complete_numeric) > 10:
                self.outlier_detector_ = IsolationForest(
                    contamination=0.1, random_state=self.random_state
                )
                self.outlier_detector_.fit(complete_numeric)

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning transformations."""
        df = df.copy()

        # Filter numeric_cols to only those present in df
        available_numeric_cols = [
            col for col in self.numeric_cols_ if col in df.columns
        ]
        available_categorical_cols = [
            col for col in self.categorical_cols_ if col in df.columns
        ]

        # Handle numeric columns
        if available_numeric_cols and self.numeric_imputer_:
            numeric_data = df[available_numeric_cols]
            # Transform with numpy array to avoid feature name issues
            imputed_numeric = self.numeric_imputer_.transform(numeric_data.values)
            df[available_numeric_cols] = imputed_numeric

            # Handle outliers
            if self.outlier_method:
                df = self._handle_outliers_partial(df, available_numeric_cols)

        # Handle categorical columns
        if available_categorical_cols and self.categorical_imputer_:
            categorical_data = self._encode_categorical_partial(
                df[available_categorical_cols], available_categorical_cols
            )
            imputed_categorical = self.categorical_imputer_.transform(categorical_data)
            df[available_categorical_cols] = self._decode_categorical(
                imputed_categorical, available_categorical_cols
            )

        return df

    def fit_transform(
        self, df: pd.DataFrame, target_col: Optional[str] = None
    ) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df, target_col).transform(df)

    def _encode_categorical(self, cat_df: pd.DataFrame) -> np.ndarray:
        """Encode categorical columns using fitted label encoders."""
        encoded = np.zeros((len(cat_df), len(cat_df.columns)))
        for i, col in enumerate(cat_df.columns):
            if col in self.label_encoders_:
                le = self.label_encoders_[col]
                mask = cat_df[col].notna()
                encoded[mask, i] = le.transform(cat_df.loc[mask, col].astype(str))
                encoded[~mask, i] = -1  # Mark missing
            else:
                encoded[:, i] = -1
        return encoded

    def _decode_categorical(
        self, encoded: np.ndarray, col_names: List[str]
    ) -> np.ndarray:
        """Decode categorical columns back to original labels."""
        decoded = np.empty((len(encoded), len(col_names)), dtype=object)
        for i, col in enumerate(col_names):
            if col in self.label_encoders_:
                le = self.label_encoders_[col]
                # Handle potentially new encoded values
                valid_mask = (encoded[:, i] >= 0) & (encoded[:, i] < len(le.classes_))
                decoded[valid_mask, i] = le.inverse_transform(
                    encoded[valid_mask, i].astype(int)
                )
                decoded[~valid_mask, i] = le.classes_[0]  # Default to first class
            else:
                decoded[:, i] = "unknown"
        return decoded

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect and handle outliers in numeric columns."""
        if not self.numeric_cols_:
            return df

        if self.outlier_method == "iqr":
            for col in self.numeric_cols_:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.outlier_threshold * iqr
                upper = q3 + self.outlier_threshold * iqr
                df[col] = df[col].clip(lower, upper)

        elif self.outlier_method == "zscore":
            for col in self.numeric_cols_:
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    z_scores = np.abs((df[col] - mean) / std)
                    df.loc[z_scores > self.outlier_threshold, col] = mean

        elif self.outlier_method == "isolation_forest" and self.outlier_detector_:
            predictions = self.outlier_detector_.predict(df[self.numeric_cols_])
            outlier_mask = predictions == -1
            # Cap outliers at median
            for col in self.numeric_cols_:
                median_val = df[col].median()
                df.loc[outlier_mask, col] = median_val

        return df

    def _handle_outliers_partial(
        self, df: pd.DataFrame, cols: List[str]
    ) -> pd.DataFrame:
        """Detect and handle outliers in specified numeric columns."""
        if not cols:
            return df

        if self.outlier_method == "iqr":
            for col in cols:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.outlier_threshold * iqr
                upper = q3 + self.outlier_threshold * iqr
                df[col] = df[col].clip(lower, upper)

        elif self.outlier_method == "zscore":
            for col in cols:
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    z_scores = np.abs((df[col] - mean) / std)
                    df.loc[z_scores > self.outlier_threshold, col] = mean

        elif self.outlier_method == "isolation_forest" and self.outlier_detector_:
            # Only apply if we have all the columns used during fit
            if all(col in cols for col in self.numeric_cols_):
                predictions = self.outlier_detector_.predict(df[self.numeric_cols_])
                outlier_mask = predictions == -1
                for col in cols:
                    median_val = df[col].median()
                    df.loc[outlier_mask, col] = median_val

        return df

    def _encode_categorical_partial(
        self, cat_df: pd.DataFrame, cols: List[str]
    ) -> np.ndarray:
        """Encode specified categorical columns using fitted label encoders."""
        encoded = np.zeros((len(cat_df), len(cols)))
        for i, col in enumerate(cols):
            if col in self.label_encoders_:
                le = self.label_encoders_[col]
                mask = cat_df[col].notna()
                # Handle unseen categories
                for idx in cat_df[mask].index:
                    val = str(cat_df.loc[idx, col])
                    if val in le.classes_:
                        encoded[cat_df.index.get_loc(idx), i] = le.transform([val])[0]
                    else:
                        encoded[cat_df.index.get_loc(idx), i] = -1  # Unseen category
                encoded[~mask, i] = -1  # Mark missing
            else:
                encoded[:, i] = -1
        return encoded

    def get_quality_report(self, df: pd.DataFrame) -> Dict:
        """Generate data quality report."""
        report = {
            "total_rows": len(df),
            "total_cols": len(df.columns),
            "numeric_cols": len(self.numeric_cols_) if self.numeric_cols_ else 0,
            "categorical_cols": len(self.categorical_cols_)
            if self.categorical_cols_
            else 0,
            "missing_by_col": df.isnull().sum().to_dict(),
            "missing_pct": (df.isnull().sum() / len(df) * 100).to_dict(),
        }
        return report
