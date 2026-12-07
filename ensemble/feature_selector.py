"""
Multi-strategy feature selection for survival analysis.

Methods:
- Statistical tests (chi-square, ANOVA, mutual information)
- Recursive Feature Elimination with cross-validation
- Tree-based feature importance
- Correlation-based filtering
- Combined ensemble selection
"""

from typing import List, Optional

import numpy as np
from sklearn.decomposition import PCA, KernelPCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    RFECV,
    SelectKBest,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression


class FeatureSelector:
    """Multi-method feature selection with dimensionality reduction."""

    def __init__(
        self,
        n_features_to_select: Optional[int] = None,
        selection_method: str = "combined",  # "kbest", "rfe", "importance", "combined"
        importance_threshold: float = 0.01,
        correlation_threshold: float = 0.95,
        use_pca: bool = False,
        pca_variance: float = 0.95,
        use_kernel_pca: bool = False,
        kernel_pca_components: int = 50,
        random_state: int = 42,
    ):
        self.n_features_to_select = n_features_to_select
        self.selection_method = selection_method
        self.importance_threshold = importance_threshold
        self.correlation_threshold = correlation_threshold
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.use_kernel_pca = use_kernel_pca
        self.kernel_pca_components = kernel_pca_components
        self.random_state = random_state

        self.selector_ = None
        self.pca_ = None
        self.kernel_pca_ = None
        self.selected_features_ = None
        self.feature_scores_ = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "FeatureSelector":
        """Fit feature selection."""
        if self.selection_method == "kbest":
            self._fit_kbest(X, y)
        elif self.selection_method == "rfe":
            self._fit_rfe(X, y)
        elif self.selection_method == "importance":
            self._fit_importance(X, y)
        elif self.selection_method == "combined":
            self._fit_combined(X, y, feature_names)
        else:
            raise ValueError(f"Unknown selection method: {self.selection_method}")

        # Fit PCA if requested
        if self.use_pca:
            X_selected = self.transform(X)
            self.pca_ = PCA(
                n_components=self.pca_variance, random_state=self.random_state
            )
            self.pca_.fit(X_selected)

        # Fit Kernel PCA if requested
        if self.use_kernel_pca:
            X_selected = self.transform(X)
            self.kernel_pca_ = KernelPCA(
                n_components=min(self.kernel_pca_components, X_selected.shape[1]),
                kernel="rbf",
                random_state=self.random_state,
                n_jobs=-1,
            )
            self.kernel_pca_.fit(X_selected)

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform features using fitted selector."""
        if self.selected_features_ is not None:
            X_selected = X[:, self.selected_features_]
        else:
            X_selected = X

        # Apply PCA if fitted
        if self.pca_ is not None:
            X_selected = self.pca_.transform(X_selected)

        # Apply Kernel PCA if fitted
        if self.kernel_pca_ is not None:
            X_selected = self.kernel_pca_.transform(X_selected)

        return X_selected

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, y, feature_names).transform(X)

    def _fit_kbest(self, X: np.ndarray, y: np.ndarray) -> None:
        """Select K best features using statistical tests."""
        # Use binary target for feature selection
        y_binary = (y > np.median(y)).astype(int)

        k = self.n_features_to_select or min(100, X.shape[1])
        self.selector_ = SelectKBest(mutual_info_classif, k=k)
        self.selector_.fit(X, y_binary)

        self.selected_features_ = np.where(self.selector_.get_support())[0]
        self.feature_scores_ = self.selector_.scores_

    def _fit_rfe(self, X: np.ndarray, y: np.ndarray) -> None:
        """Recursive feature elimination with cross-validation."""
        y_binary = (y > np.median(y)).astype(int)

        estimator = LogisticRegression(
            max_iter=1000, random_state=self.random_state, n_jobs=-1
        )

        if self.n_features_to_select:
            self.selector_ = RFE(
                estimator=estimator,
                n_features_to_select=self.n_features_to_select,
                step=0.1,
            )
        else:
            self.selector_ = RFECV(
                estimator=estimator,
                step=0.1,
                cv=3,
                n_jobs=-1,
                min_features_to_select=10,
            )

        self.selector_.fit(X, y_binary)
        self.selected_features_ = np.where(self.selector_.get_support())[0]
        self.feature_scores_ = self.selector_.ranking_

    def _fit_importance(self, X: np.ndarray, y: np.ndarray) -> None:
        """Select features based on tree importance."""
        y_binary = (y > np.median(y)).astype(int)

        rf = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=self.random_state, n_jobs=-1
        )
        rf.fit(X, y_binary)

        importances = rf.feature_importances_
        threshold = max(self.importance_threshold, np.percentile(importances, 25))

        self.selected_features_ = np.where(importances >= threshold)[0]
        self.feature_scores_ = importances

        # Ensure minimum features
        if len(self.selected_features_) < 10:
            self.selected_features_ = np.argsort(importances)[-10:]

    def _fit_combined(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]],
    ) -> None:
        """Combined selection using multiple methods."""
        y_binary = (y > np.median(y)).astype(int)

        # Method 1: Mutual information
        mi_scores = mutual_info_classif(X, y_binary, random_state=self.random_state)
        mi_selected = set(np.argsort(mi_scores)[-50:])

        # Method 2: Random Forest importance
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=self.random_state, n_jobs=-1
        )
        rf.fit(X, y_binary)
        rf_selected = set(np.argsort(rf.feature_importances_)[-50:])

        # Method 3: Statistical test
        f_scores, _ = f_classif(X, y_binary)
        f_scores = np.nan_to_num(f_scores, nan=0.0)
        f_selected = set(np.argsort(f_scores)[-50:])

        # Vote-based selection: features selected by at least 2 methods
        feature_votes = np.zeros(X.shape[1])
        for idx in range(X.shape[1]):
            if idx in mi_selected:
                feature_votes[idx] += 1
            if idx in rf_selected:
                feature_votes[idx] += 1
            if idx in f_selected:
                feature_votes[idx] += 1

        # Select features with at least 2 votes
        self.selected_features_ = np.where(feature_votes >= 2)[0]

        # If too few features, add top-ranked ones
        if len(self.selected_features_) < 20:
            combined_scores = (
                mi_scores + rf.feature_importances_ + f_scores / f_scores.max()
            )
            self.selected_features_ = np.argsort(combined_scores)[-50:]

        # Remove highly correlated features
        self.selected_features_ = self._remove_correlated(X, self.selected_features_)

        self.feature_scores_ = feature_votes

    def _remove_correlated(
        self,
        X: np.ndarray,
        selected_indices: np.ndarray,
    ) -> np.ndarray:
        """Remove highly correlated features."""
        if len(selected_indices) <= 1:
            return selected_indices

        X_selected = X[:, selected_indices]
        corr_matrix = np.corrcoef(X_selected.T)

        # Find pairs with high correlation
        upper_tri = np.triu(np.abs(corr_matrix), k=1)
        to_drop = set()

        for i in range(len(selected_indices)):
            if i in to_drop:
                continue
            for j in range(i + 1, len(selected_indices)):
                if j in to_drop:
                    continue
                if upper_tri[i, j] > self.correlation_threshold:
                    # Keep feature with higher average correlation with target
                    to_drop.add(j)

        keep_indices = [
            idx for i, idx in enumerate(selected_indices) if i not in to_drop
        ]

        return np.array(keep_indices)

    def get_selected_feature_names(self, feature_names: List[str]) -> List[str]:
        """Get names of selected features."""
        if self.selected_features_ is None:
            return feature_names
        return [feature_names[i] for i in self.selected_features_]
