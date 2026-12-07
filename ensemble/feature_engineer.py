"""
Feature engineering and encoding for ensemble survival models.

Includes:
- Target encoding for high-cardinality categoricals
- Ordinal encoding with proper ordering
- One-hot encoding for low-cardinality features
- Interaction features
- Polynomial features
- Domain-specific survival features
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from category_encoders import TargetEncoder
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)


class FeatureEngineer:
    """Advanced feature engineering for survival ensemble models."""

    def __init__(
        self,
        create_interactions: bool = True,
        interaction_degree: int = 2,
        max_interaction_features: int = 50,
        create_polynomials: bool = False,
        polynomial_degree: int = 2,
        target_encode_threshold: int = 10,  # Cardinality threshold
        onehot_max_categories: int = 5,
        create_survival_features: bool = True,
        random_state: int = 42,
    ):
        self.create_interactions = create_interactions
        self.interaction_degree = interaction_degree
        self.max_interaction_features = max_interaction_features
        self.create_polynomials = create_polynomials
        self.polynomial_degree = polynomial_degree
        self.target_encode_threshold = target_encode_threshold
        self.onehot_max_categories = onehot_max_categories
        self.create_survival_features = create_survival_features
        self.random_state = random_state

        self.target_encoder_ = None
        self.onehot_encoder_ = None
        self.ordinal_encoder_ = None
        self.poly_features_ = None
        self.interaction_features_ = None
        self.scaler_ = None

        self.target_encode_cols_ = []
        self.onehot_encode_cols_ = []
        self.ordinal_encode_cols_ = []
        self.numeric_cols_ = []
        self.feature_names_ = []

    def fit(
        self,
        clinical_df: pd.DataFrame,
        molecular_df: pd.DataFrame,
        target: Optional[np.ndarray] = None,
    ) -> "FeatureEngineer":
        """Fit feature engineering transformations."""
        # Ensure IDs are consistent
        if "ID" in clinical_df.columns and "ID" in molecular_df.columns:
            # Verify alignment
            clinical_ids = clinical_df["ID"].values
            molecular_ids = molecular_df["ID"].values

            if not np.array_equal(clinical_ids, molecular_ids):
                raise ValueError(
                    "Clinical and molecular IDs must be aligned. "
                    "Sort both dataframes by ID before passing to FeatureEngineer."
                )

            # Merge on ID but keep only one copy of ID
            df = clinical_df.copy()
            mol_features = molecular_df.drop(columns=["ID"])
            df = pd.concat([df, mol_features], axis=1)
        else:
            # If no ID column, just concatenate
            df = pd.concat([clinical_df, molecular_df], axis=1)

        # Drop ID for feature extraction
        df = df.drop(columns=["ID"], errors="ignore")

        # Separate numeric and categorical
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        # Remove target columns if present
        numeric_cols = [c for c in numeric_cols if c not in ["OS_STATUS", "OS_YEARS"]]
        self.numeric_cols_ = numeric_cols

        # Categorize categorical columns by encoding strategy
        for col in categorical_cols:
            n_unique = df[col].nunique()
            if n_unique > self.target_encode_threshold:
                self.target_encode_cols_.append(col)
            elif n_unique <= self.onehot_max_categories:
                self.onehot_encode_cols_.append(col)
            else:
                self.ordinal_encode_cols_.append(col)

        # Fit target encoder (needs target)
        if self.target_encode_cols_ and target is not None:
            self.target_encoder_ = TargetEncoder(
                cols=self.target_encode_cols_,
                smoothing=1.0,
                min_samples_leaf=1,
            )
            self.target_encoder_.fit(df[self.target_encode_cols_], target)

        # Fit one-hot encoder
        if self.onehot_encode_cols_:
            self.onehot_encoder_ = OneHotEncoder(
                drop="first", sparse_output=False, handle_unknown="ignore"
            )
            self.onehot_encoder_.fit(df[self.onehot_encode_cols_])

        # Fit ordinal encoder
        if self.ordinal_encode_cols_:
            self.ordinal_encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            self.ordinal_encoder_.fit(df[self.ordinal_encode_cols_])

        # Fit interaction features
        if self.create_interactions and len(self.numeric_cols_) > 1:
            self.interaction_features_ = PolynomialFeatures(
                degree=self.interaction_degree,
                interaction_only=True,
                include_bias=False,
            )
            # Fill NaN before fitting
            interaction_data = df[self.numeric_cols_[:10]].fillna(0)
            self.interaction_features_.fit(interaction_data)

        # Fit polynomial features
        if self.create_polynomials and len(self.numeric_cols_) > 0:
            self.poly_features_ = PolynomialFeatures(
                degree=self.polynomial_degree, include_bias=False
            )
            # Fill NaN before fitting
            poly_data = df[self.numeric_cols_[:5]].fillna(0)
            self.poly_features_.fit(poly_data)

        # Fit scaler for numeric features
        self.scaler_ = StandardScaler()
        if self.numeric_cols_:
            # Fill NaN before fitting scaler
            numeric_data_clean = df[self.numeric_cols_].fillna(
                df[self.numeric_cols_].median()
            )
            self.scaler_.fit(numeric_data_clean)

        return self

    def transform(
        self,
        clinical_df: pd.DataFrame,
        molecular_df: pd.DataFrame,
    ) -> np.ndarray:
        """Transform data using fitted encoders."""
        # Ensure IDs are consistent
        if "ID" in clinical_df.columns and "ID" in molecular_df.columns:
            clinical_ids = clinical_df["ID"].values
            molecular_ids = molecular_df["ID"].values

            if not np.array_equal(clinical_ids, molecular_ids):
                raise ValueError(
                    "Clinical and molecular IDs must be aligned. "
                    "Sort both dataframes by ID before passing to FeatureEngineer."
                )

            # Merge on ID but keep only one copy of ID
            df = clinical_df.copy()
            mol_features = molecular_df.drop(columns=["ID"])
            df = pd.concat([df, mol_features], axis=1)
        else:
            # If no ID column, just concatenate
            df = pd.concat([clinical_df, molecular_df], axis=1)

        # Drop ID for feature extraction
        df = df.drop(columns=["ID"], errors="ignore")

        features = []

        # Transform numeric features
        if self.numeric_cols_:
            # Fill missing values with median
            numeric_data = df[self.numeric_cols_].copy()
            for col in self.numeric_cols_:
                if col in numeric_data.columns:
                    numeric_data[col] = numeric_data[col].fillna(
                        numeric_data[col].median()
                    )

            scaled_numeric = self.scaler_.transform(numeric_data)
            features.append(scaled_numeric)

            # Add survival-specific features
            if self.create_survival_features:
                survival_feats = self._create_survival_features(numeric_data)
                features.append(survival_feats)

            # Add interactions
            if self.create_interactions and self.interaction_features_:
                interaction_data = numeric_data.iloc[:, :10].fillna(0).values
                interactions = self.interaction_features_.transform(interaction_data)
                # Remove original features, keep only interactions
                interactions = interactions[:, len(self.numeric_cols_[:10]) :]
                if interactions.shape[1] > self.max_interaction_features:
                    interactions = interactions[:, : self.max_interaction_features]
                features.append(interactions)

            # Add polynomials
            if self.create_polynomials and self.poly_features_:
                poly_data = numeric_data.iloc[:, :5].fillna(0).values
                polys = self.poly_features_.transform(poly_data)
                # Remove original features
                polys = polys[:, len(self.numeric_cols_[:5]) :]
                features.append(polys)

        # Transform categorical features
        if self.target_encode_cols_ and self.target_encoder_:
            target_encoded = self.target_encoder_.transform(
                df[self.target_encode_cols_]
            ).values
            features.append(target_encoded)

        if self.onehot_encode_cols_ and self.onehot_encoder_:
            onehot_encoded = self.onehot_encoder_.transform(
                df[self.onehot_encode_cols_]
            )
            features.append(onehot_encoded)

        if self.ordinal_encode_cols_ and self.ordinal_encoder_:
            ordinal_encoded = self.ordinal_encoder_.transform(
                df[self.ordinal_encode_cols_]
            )
            features.append(ordinal_encoded)

        # Concatenate all features
        X = np.hstack(features) if features else np.array([]).reshape(len(df), 0)

        return X

    def fit_transform(
        self,
        clinical_df: pd.DataFrame,
        molecular_df: pd.DataFrame,
        target: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(clinical_df, molecular_df, target).transform(
            clinical_df, molecular_df
        )

    def _create_survival_features(self, numeric_df: pd.DataFrame) -> np.ndarray:
        """Create domain-specific survival features."""
        features = []

        # Statistical aggregations
        features.append(numeric_df.mean(axis=1).values.reshape(-1, 1))
        features.append(numeric_df.std(axis=1).values.reshape(-1, 1))
        features.append(numeric_df.min(axis=1).values.reshape(-1, 1))
        features.append(numeric_df.max(axis=1).values.reshape(-1, 1))
        features.append(numeric_df.median(axis=1).values.reshape(-1, 1))

        # Count features
        features.append(
            (numeric_df > numeric_df.mean()).sum(axis=1).values.reshape(-1, 1)
        )
        features.append(
            (numeric_df < numeric_df.mean()).sum(axis=1).values.reshape(-1, 1)
        )

        return np.hstack(features)

    def get_feature_names(self) -> List[str]:
        """Get names of all engineered features."""
        names = []

        # Numeric features (scaled)
        if self.numeric_cols_:
            names.extend([f"num_{col}" for col in self.numeric_cols_])

            # Survival features
            if self.create_survival_features:
                names.extend(
                    [
                        "survival_mean",
                        "survival_std",
                        "survival_min",
                        "survival_max",
                        "survival_median",
                        "survival_above_mean_count",
                        "survival_below_mean_count",
                    ]
                )

            # Interaction features
            if self.create_interactions and self.interaction_features_:
                n_interactions = self.interaction_features_.n_output_features_ - len(
                    self.numeric_cols_[:10]
                )
                n_interactions = min(n_interactions, self.max_interaction_features)
                names.extend([f"interaction_{i}" for i in range(n_interactions)])

            # Polynomial features
            if self.create_polynomials and self.poly_features_:
                n_polys = self.poly_features_.n_output_features_ - len(
                    self.numeric_cols_[:5]
                )
                names.extend([f"poly_{i}" for i in range(n_polys)])

        # Target encoded features
        if self.target_encode_cols_:
            names.extend([f"target_{col}" for col in self.target_encode_cols_])

        # One-hot encoded features
        if self.onehot_encode_cols_ and self.onehot_encoder_:
            onehot_names = self.onehot_encoder_.get_feature_names_out(
                self.onehot_encode_cols_
            )
            names.extend(onehot_names)

        # Ordinal encoded features
        if self.ordinal_encode_cols_:
            names.extend([f"ordinal_{col}" for col in self.ordinal_encode_cols_])

        return names
