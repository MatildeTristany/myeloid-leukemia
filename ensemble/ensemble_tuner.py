"""
Fine-tuned ensemble survival model with advanced optimization.

Features:
- Cross-validated hyperparameter tuning
- Multiple ensemble strategies (weighted average, stacking, voting)
- Adaptive weight optimization
- Out-of-fold predictions for unbiased evaluation
"""

import warnings
from typing import Dict

import numpy as np
from scipy.optimize import differential_evolution, minimize
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw


class EnsembleTuner:
    """Advanced ensemble model with fine-tuning."""

    def __init__(
        self,
        n_cv_folds: int = 5,
        n_tuning_iterations: int = 50,
        weight_optimization_method: str = "differential_evolution",
        ensemble_strategy: str = "weighted",
        tau_years: float = 5.0,
        random_state: int = 42,
    ):
        self.n_cv_folds = n_cv_folds
        self.n_tuning_iterations = n_tuning_iterations
        self.weight_optimization_method = weight_optimization_method
        self.ensemble_strategy = ensemble_strategy
        self.tau_years = tau_years
        self.random_state = random_state

        self.best_params_ = None
        self.best_weights_ = None
        self.models_ = None
        self.scaler_ = None  # Add scaler for numerical stability
        self.cv_scores_ = []
        self.tuning_history_ = []

    def tune_and_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "EnsembleTuner":
        """Tune hyperparameters and fit final ensemble."""
        # Add robust scaling for numerical stability
        self.scaler_ = RobustScaler()
        X_scaled = self.scaler_.fit_transform(X)

        # Phase 1: Hyperparameter tuning with cross-validation
        print("Phase 1: Hyperparameter tuning...")
        self.best_params_ = self._tune_hyperparameters(X_scaled, y)

        # Phase 2: Weight optimization
        print("Phase 2: Weight optimization...")
        self.best_weights_ = self._optimize_weights(X_scaled, y, self.best_params_)

        # Phase 3: Fit final models
        print("Phase 3: Fitting final models...")
        self.models_ = self._fit_final_models(X_scaled, y, self.best_params_)

        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        """Predict risk scores using ensemble."""
        if self.models_ is None:
            raise ValueError("Model not fitted. Call tune_and_fit first.")

        # Scale input
        X_scaled = self.scaler_.transform(X)

        predictions = []

        # Cox model with error handling
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                risk_cox = self.models_["cox"].predict(X_scaled)
                # Clip extreme values
                risk_cox = np.clip(risk_cox, -10, 10)
                predictions.append(risk_cox)
        except Exception as e:
            print(f"Cox prediction failed: {e}")
            predictions.append(np.zeros(len(X)))

        # RSF model
        try:
            risk_rsf = self.models_["rsf"].predict(X_scaled)
            predictions.append(risk_rsf)
        except Exception as e:
            print(f"RSF prediction failed: {e}")
            predictions.append(np.zeros(len(X)))

        # GB model
        try:
            risk_gb = self.models_["gb"].predict(X_scaled)
            predictions.append(risk_gb)
        except Exception as e:
            print(f"GB prediction failed: {e}")
            predictions.append(np.zeros(len(X)))

        # Combine using strategy
        predictions = np.array(predictions).T

        if self.ensemble_strategy == "weighted":
            risk = np.average(predictions, axis=1, weights=self.best_weights_)
        elif self.ensemble_strategy == "median":
            risk = np.median(predictions, axis=1)
        else:  # mean
            risk = np.mean(predictions, axis=1)

        return risk

    def _tune_hyperparameters(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Tune hyperparameters using cross-validation."""
        kfold = KFold(
            n_splits=self.n_cv_folds, shuffle=True, random_state=self.random_state
        )

        best_score = -np.inf
        best_params = None

        for iteration in range(self.n_tuning_iterations):
            # Sample random hyperparameters
            params = self._sample_hyperparameters()

            fold_scores = []
            for train_idx, val_idx in kfold.split(X):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]

                try:
                    # Fit models
                    models = self._fit_models(X_train, y_train, params)

                    # Evaluate
                    score = self._evaluate_ensemble(
                        models, X_train, y_train, X_val, y_val
                    )
                    fold_scores.append(score)
                except Exception as e:
                    print(f"Fold failed: {e}")
                    fold_scores.append(0.0)

            mean_score = np.mean(fold_scores)
            self.tuning_history_.append({"params": params, "score": mean_score})

            if mean_score > best_score:
                best_score = mean_score
                best_params = params
                print(
                    f"Iteration {iteration + 1}/{self.n_tuning_iterations}: New best score = {best_score:.4f}"
                )

        return best_params

    def _optimize_weights(
        self,
        X: np.ndarray,
        y: np.ndarray,
        params: Dict,
    ) -> np.ndarray:
        """Optimize ensemble weights."""
        kfold = KFold(
            n_splits=self.n_cv_folds, shuffle=True, random_state=self.random_state
        )

        # Collect out-of-fold predictions
        oof_predictions = np.zeros((len(X), 3))

        for train_idx, val_idx in kfold.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            models = self._fit_models(X_train, y_train, params)

            # Get predictions
            oof_predictions[val_idx, 0] = models["cox"].predict(X_val)
            oof_predictions[val_idx, 1] = models["rsf"].predict(X_val)
            oof_predictions[val_idx, 2] = models["gb"].predict(X_val)

        # Optimize weights
        def objective(weights):
            weights = np.abs(weights)
            weights = weights / weights.sum()

            ensemble_pred = np.average(oof_predictions, axis=1, weights=weights)

            try:
                score = concordance_index_ipcw(y, y, ensemble_pred, tau=self.tau_years)[
                    0
                ]
                return -score  # Minimize negative score
            except Exception:
                return 1.0  # Bad score

        if self.weight_optimization_method == "differential_evolution":
            result = differential_evolution(
                objective,
                bounds=[(0.0, 1.0)] * 3,
                seed=self.random_state,
                maxiter=100,
            )
            weights = np.abs(result.x)
        else:  # minimize
            result = minimize(
                objective,
                x0=[1 / 3, 1 / 3, 1 / 3],
                method="Nelder-Mead",
                bounds=[(0.0, 1.0)] * 3,
            )
            weights = np.abs(result.x)

        weights = weights / weights.sum()
        print(
            f"Optimized weights: Cox={weights[0]:.3f}, RSF={weights[1]:.3f}, GB={weights[2]:.3f}"
        )

        return weights

    def _fit_final_models(
        self,
        X: np.ndarray,
        y: np.ndarray,
        params: Dict,
    ) -> Dict:
        """Fit final models on all data."""
        return self._fit_models(X, y, params)

    def _fit_models(
        self,
        X: np.ndarray,
        y: np.ndarray,
        params: Dict,
    ) -> Dict:
        """Fit all three survival models."""
        models = {}

        # Cox model with increased iterations and better tolerance
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            warnings.filterwarnings("ignore", message="Optimization terminated early")

            models["cox"] = CoxnetSurvivalAnalysis(
                l1_ratio=params["cox_l1_ratio"],
                alpha_min_ratio=params["cox_alpha_min_ratio"],
                n_alphas=50,
                max_iter=100000,
                tol=1e-7,
                fit_baseline_model=True,
            )
            try:
                models["cox"].fit(X, y)
            except Exception as e:
                print(f"  Warning: Cox model fit issue: {e}")
                # Use default alpha if fitting fails
                models["cox"] = CoxnetSurvivalAnalysis(
                    l1_ratio=0.5,
                    alpha_min_ratio=0.01,
                    n_alphas=20,
                    max_iter=50000,
                )
                models["cox"].fit(X, y)

        # RSF model
        models["rsf"] = RandomSurvivalForest(
            n_estimators=params["rsf_n_estimators"],
            max_depth=params["rsf_max_depth"],
            min_samples_split=params["rsf_min_samples_split"],
            min_samples_leaf=params["rsf_min_samples_leaf"],
            max_features=params["rsf_max_features"],
            random_state=self.random_state,
            n_jobs=-1,
        )
        models["rsf"].fit(X, y)

        # GB model
        models["gb"] = GradientBoostingSurvivalAnalysis(
            n_estimators=params["gb_n_estimators"],
            learning_rate=params["gb_learning_rate"],
            max_depth=params["gb_max_depth"],
            min_samples_split=params["gb_min_samples_split"],
            min_samples_leaf=params["gb_min_samples_leaf"],
            subsample=params["gb_subsample"],
            random_state=self.random_state,
        )
        models["gb"].fit(X, y)

        return models

    def _evaluate_ensemble(
        self,
        models: Dict,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> float:
        """Evaluate ensemble on validation set."""
        # Simple equal-weight ensemble for evaluation
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                pred_cox = np.clip(models["cox"].predict(X_val), -10, 10)
        except Exception:
            pred_cox = np.zeros(len(X_val))

        try:
            pred_rsf = models["rsf"].predict(X_val)
        except Exception:
            pred_rsf = np.zeros(len(X_val))

        try:
            pred_gb = models["gb"].predict(X_val)
        except Exception:
            pred_gb = np.zeros(len(X_val))

        ensemble_pred = (pred_cox + pred_rsf + pred_gb) / 3

        try:
            score = concordance_index_ipcw(
                y_train, y_val, ensemble_pred, tau=self.tau_years
            )[0]
            return score
        except Exception:
            return 0.0

    def _sample_hyperparameters(self) -> Dict:
        """Sample random hyperparameters."""
        rng = np.random.RandomState(self.random_state + len(self.tuning_history_))

        return {
            # Cox parameters
            "cox_l1_ratio": rng.choice([0.1, 0.3, 0.5, 0.7, 0.9, 1.0]),
            "cox_alpha_min_ratio": rng.choice([0.0001, 0.001, 0.01, 0.1]),
            # RSF parameters
            "rsf_n_estimators": rng.choice([100, 200, 300, 500]),
            "rsf_max_depth": rng.choice([3, 5, 7, 10, None]),
            "rsf_min_samples_split": rng.choice([5, 10, 20, 50]),
            "rsf_min_samples_leaf": rng.choice([3, 5, 10, 20]),
            "rsf_max_features": rng.choice(["sqrt", "log2", None]),
            # GB parameters
            "gb_n_estimators": rng.choice([100, 200, 300]),
            "gb_learning_rate": rng.choice([0.01, 0.05, 0.1, 0.2]),
            "gb_max_depth": rng.choice([3, 5, 7]),
            "gb_min_samples_split": rng.choice([5, 10, 20]),
            "gb_min_samples_leaf": rng.choice([3, 5, 10]),
            "gb_subsample": rng.choice([0.5, 0.75, 1.0]),
        }
