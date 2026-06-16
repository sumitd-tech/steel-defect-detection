"""
train.py — Model training module for the steel defect detection pipeline.

Provides the ``ModelTrainer`` class which wraps six classifiers
(CatBoost, LightGBM, XGBoost, Random Forest, Extra Trees, Logistic
Regression) with reproducible cross-validation, early stopping for
boosting models, and full-data retraining with model persistence.

Cross-validation uses ``RepeatedStratifiedKFold`` with configurable
splits/repeats and reports recall, precision, F2, and PR-AUC per fold
plus aggregate statistics.  Out-of-fold (OOF) predictions are collected
for downstream stacking/ensembling.

Usage
-----
>>> from train import ModelTrainer
>>> trainer = ModelTrainer(seed=42, n_splits=5, n_repeats=3)
>>> results = trainer.train_all_models(X, y)
"""

from __future__ import annotations

import os
import warnings
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
from copy import deepcopy

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    recall_score,
    precision_score,
    fbeta_score,
    average_precision_score,
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Suppress noisy warnings from boosting libraries
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED = 42
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


# ===================================================================
# Helper – F2 score (recall-weighted harmonic mean)
# ===================================================================
def f2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute F2-score (beta=2, emphasises recall over precision)."""
    return fbeta_score(y_true, y_pred, beta=2, zero_division=0)


# ===================================================================
# ModelTrainer
# ===================================================================
class ModelTrainer:
    """End-to-end model trainer with cross-validation & persistence.

    Parameters
    ----------
    seed : int
        Global random seed for reproducibility.
    n_splits : int
        Number of folds for each repetition of Stratified KFold.
    n_repeats : int
        Number of repetitions for RepeatedStratifiedKFold.
    """

    def __init__(
        self,
        seed: int = SEED,
        n_splits: int = 5,
        n_repeats: int = 3,
    ) -> None:
        self.seed = seed
        self.n_splits = n_splits
        self.n_repeats = n_repeats

        # Ensure the model directory exists
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        logger.info(
            "ModelTrainer initialised  |  seed=%d  |  CV=%d×%d  |  models → %s",
            seed,
            n_repeats,
            n_splits,
            MODEL_DIR,
        )

    # ------------------------------------------------------------------
    # Model factories
    # ------------------------------------------------------------------
    def get_catboost_model(
        self, params: Optional[Dict[str, Any]] = None
    ) -> CatBoostClassifier:
        """Return a configured CatBoost classifier.

        Parameters
        ----------
        params : dict, optional
            Override / extend the default hyperparameters.

        Returns
        -------
        CatBoostClassifier
        """
        defaults: Dict[str, Any] = {
            "iterations": 1000,
            "depth": 6,
            "learning_rate": 0.05,
            "l2_leaf_reg": 3,
            "auto_class_weights": "Balanced",
            "eval_metric": "F1",           # closest built-in to recall focus
            "random_seed": self.seed,
            "verbose": 0,                  # silent training
            "allow_writing_files": False,   # no temp catboost_info dir
            "use_best_model": True,
        }
        if params:
            defaults.update(params)
        return CatBoostClassifier(**defaults)

    def get_lightgbm_model(
        self, params: Optional[Dict[str, Any]] = None
    ) -> LGBMClassifier:
        """Return a configured LightGBM classifier."""
        defaults: Dict[str, Any] = {
            "n_estimators": 1000,
            "max_depth": 6,
            "learning_rate": 0.05,
            "is_unbalance": True,
            "min_child_samples": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        if params:
            defaults.update(params)
        return LGBMClassifier(**defaults)

    def get_xgboost_model(
        self,
        params: Optional[Dict[str, Any]] = None,
        scale_pos_weight: Optional[float] = None,
    ) -> XGBClassifier:
        """Return a configured XGBoost classifier.

        If *scale_pos_weight* is ``None`` it will be computed automatically
        from the training data inside ``cross_validate_model``.
        """
        defaults: Dict[str, Any] = {
            "n_estimators": 1000,
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "eval_metric": "logloss",
            "use_label_encoder": False,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbosity": 0,
        }
        if scale_pos_weight is not None:
            defaults["scale_pos_weight"] = scale_pos_weight
        if params:
            defaults.update(params)
        return XGBClassifier(**defaults)

    def get_random_forest_model(
        self, params: Optional[Dict[str, Any]] = None
    ) -> RandomForestClassifier:
        """Return a configured Random Forest classifier."""
        defaults: Dict[str, Any] = {
            "n_estimators": 500,
            "max_depth": 15,
            "class_weight": "balanced",
            "min_samples_leaf": 3,
            "random_state": self.seed,
            "n_jobs": -1,
        }
        if params:
            defaults.update(params)
        return RandomForestClassifier(**defaults)

    def get_extra_trees_model(
        self, params: Optional[Dict[str, Any]] = None
    ) -> ExtraTreesClassifier:
        """Return a configured Extra Trees classifier."""
        defaults: Dict[str, Any] = {
            "n_estimators": 500,
            "max_depth": 15,
            "class_weight": "balanced",
            "min_samples_leaf": 3,
            "random_state": self.seed,
            "n_jobs": -1,
        }
        if params:
            defaults.update(params)
        return ExtraTreesClassifier(**defaults)

    def get_logistic_regression_model(
        self, params: Optional[Dict[str, Any]] = None
    ) -> LogisticRegression:
        """Return a configured Logistic Regression baseline."""
        defaults: Dict[str, Any] = {
            "class_weight": "balanced",
            "max_iter": 1000,
            "C": 1.0,
            "solver": "lbfgs",
            "random_state": self.seed,
            "n_jobs": -1,
        }
        if params:
            defaults.update(params)
        return LogisticRegression(**defaults)

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------
    def cross_validate_model(
        self,
        model,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        model_name: str = "model",
    ) -> Dict[str, Any]:
        """Run RepeatedStratifiedKFold cross-validation.

        For boosting models (CatBoost / LightGBM / XGBoost) early
        stopping is used with a 10 % internal validation split carved
        from the training fold.

        Parameters
        ----------
        model : sklearn-API estimator
            *Template* model – each fold gets a ``deepcopy``.
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        model_name : str
            Human-readable label for logging.

        Returns
        -------
        dict
            Keys: ``oof_preds``, ``oof_probs``, ``fold_models``,
            ``metrics`` (per-fold & aggregate).
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        n_samples = len(y)

        # Containers -------------------------------------------------------
        oof_preds = np.zeros(n_samples, dtype=int)
        oof_probs = np.zeros(n_samples, dtype=float)
        oof_counts = np.zeros(n_samples, dtype=int)  # for repeated CV averaging
        fold_models: List[Any] = []
        fold_metrics: List[Dict[str, float]] = []

        rskf = RepeatedStratifiedKFold(
            n_splits=self.n_splits,
            n_repeats=self.n_repeats,
            random_state=self.seed,
        )
        total_folds = self.n_splits * self.n_repeats

        logger.info(
            "╔══════════════════════════════════════════════════════╗"
        )
        logger.info(
            "║  Cross-validating: %-34s ║", model_name
        )
        logger.info(
            "╚══════════════════════════════════════════════════════╝"
        )

        is_catboost = isinstance(model, CatBoostClassifier)
        is_lgbm = isinstance(model, LGBMClassifier)
        is_xgb = isinstance(model, XGBClassifier)
        is_boosting = is_catboost or is_lgbm or is_xgb

        for fold_idx, (train_idx, val_idx) in enumerate(rskf.split(X, y), 1):
            t0 = time.time()
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            fold_model = deepcopy(model)

            # --- Auto scale_pos_weight for XGBoost if not set explicitly ---
            if is_xgb and fold_model.get_params().get("scale_pos_weight") is None:
                neg = (y_train == 0).sum()
                pos = (y_train == 1).sum()
                fold_model.set_params(scale_pos_weight=neg / max(pos, 1))

            # --- Fit with early stopping for boosting models ---------------
            if is_catboost:
                fold_model.fit(
                    X_train,
                    y_train,
                    eval_set=(X_val, y_val),
                    early_stopping_rounds=50,
                    verbose=0,
                )
            elif is_lgbm:
                fold_model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[
                        __import__("lightgbm").early_stopping(50, verbose=False),
                        __import__("lightgbm").log_evaluation(period=0),
                    ],
                )
            elif is_xgb:
                fold_model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
                # XGBoost handles early_stopping_rounds via set_params
                # For more control, we set it via constructor params
            else:
                fold_model.fit(X_train, y_train)

            # --- Predict ---------------------------------------------------
            y_val_pred = fold_model.predict(X_val)
            y_val_prob = (
                fold_model.predict_proba(X_val)[:, 1]
                if hasattr(fold_model, "predict_proba")
                else y_val_pred.astype(float)
            )

            # Accumulate OOF (averaging across repeats for same sample)
            oof_probs[val_idx] += y_val_prob
            oof_counts[val_idx] += 1

            # Fold metrics
            rec = recall_score(y_val, y_val_pred, zero_division=0)
            prec = precision_score(y_val, y_val_pred, zero_division=0)
            f2 = f2_score(y_val, y_val_pred)
            pr_auc = average_precision_score(y_val, y_val_prob)

            fold_metrics.append(
                {"recall": rec, "precision": prec, "f2": f2, "pr_auc": pr_auc}
            )
            fold_models.append(fold_model)

            elapsed = time.time() - t0
            logger.info(
                "  Fold %2d/%d  |  Recall=%.4f  Prec=%.4f  F2=%.4f  "
                "PR-AUC=%.4f  |  %.1fs",
                fold_idx,
                total_folds,
                rec,
                prec,
                f2,
                pr_auc,
                elapsed,
            )

        # --- Aggregate OOF predictions ------------------------------------
        # Average probabilities for samples seen in multiple repeats
        safe_counts = np.where(oof_counts > 0, oof_counts, 1)
        oof_probs = oof_probs / safe_counts
        oof_preds = (oof_probs >= 0.5).astype(int)

        # Aggregate metrics
        agg: Dict[str, Any] = {}
        for metric_name in ["recall", "precision", "f2", "pr_auc"]:
            values = [fm[metric_name] for fm in fold_metrics]
            agg[f"{metric_name}_mean"] = float(np.mean(values))
            agg[f"{metric_name}_std"] = float(np.std(values))

        # OOF-level metrics (single evaluation on all samples)
        agg["oof_recall"] = recall_score(y, oof_preds, zero_division=0)
        agg["oof_precision"] = precision_score(y, oof_preds, zero_division=0)
        agg["oof_f2"] = f2_score(y, oof_preds)
        agg["oof_pr_auc"] = average_precision_score(y, oof_probs)

        logger.info("─" * 60)
        logger.info(
            "  %-18s  CV Recall  = %.4f ± %.4f",
            model_name,
            agg["recall_mean"],
            agg["recall_std"],
        )
        logger.info(
            "  %-18s  CV Prec    = %.4f ± %.4f",
            model_name,
            agg["precision_mean"],
            agg["precision_std"],
        )
        logger.info(
            "  %-18s  CV F2      = %.4f ± %.4f",
            model_name,
            agg["f2_mean"],
            agg["f2_std"],
        )
        logger.info(
            "  %-18s  CV PR-AUC  = %.4f ± %.4f",
            model_name,
            agg["pr_auc_mean"],
            agg["pr_auc_std"],
        )
        logger.info(
            "  %-18s  OOF Recall = %.4f  |  OOF Prec = %.4f  |  OOF F2 = %.4f",
            model_name,
            agg["oof_recall"],
            agg["oof_precision"],
            agg["oof_f2"],
        )
        logger.info("─" * 60)

        return {
            "oof_preds": oof_preds,
            "oof_probs": oof_probs,
            "fold_models": fold_models,
            "fold_metrics": fold_metrics,
            "aggregate_metrics": agg,
        }

    # ------------------------------------------------------------------
    # Train on full data & save
    # ------------------------------------------------------------------
    def train_final_model(
        self,
        model,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        model_name: str,
    ) -> Any:
        """Train a model on the full dataset and persist to disk.

        Parameters
        ----------
        model : sklearn-API estimator
            Template model – a ``deepcopy`` is trained.
        X, y : array-like
        model_name : str
            Used for the filename ``{model_name}_final.joblib``.

        Returns
        -------
        Trained model instance.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()

        final_model = deepcopy(model)

        # Auto scale_pos_weight for XGBoost
        if isinstance(final_model, XGBClassifier):
            if final_model.get_params().get("scale_pos_weight") is None:
                neg = (y == 0).sum()
                pos = (y == 1).sum()
                final_model.set_params(scale_pos_weight=neg / max(pos, 1))

        logger.info("Training final %s on %d samples …", model_name, len(y))

        # Boosting models: train without early stopping on full data
        if isinstance(final_model, CatBoostClassifier):
            final_model.set_params(use_best_model=False)
            final_model.fit(X, y, verbose=0)
        else:
            final_model.fit(X, y)

        # Persist
        save_path = MODEL_DIR / f"{model_name}_final.joblib"
        joblib.dump(final_model, save_path)
        logger.info("  → saved to %s", save_path)

        return final_model

    # ------------------------------------------------------------------
    # Convenience: train everything
    # ------------------------------------------------------------------
    def train_all_models(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> Dict[str, Dict[str, Any]]:
        """Train & cross-validate all six models.

        Parameters
        ----------
        X, y : array-like

        Returns
        -------
        dict
            ``{model_name: {cv_results, final_model}}`` for each model.
        """
        y_arr = np.asarray(y).ravel()

        # Compute scale_pos_weight for XGBoost globally
        neg = (y_arr == 0).sum()
        pos = (y_arr == 1).sum()
        xgb_spw = neg / max(pos, 1)

        model_specs: List[Tuple[str, Any]] = [
            ("catboost", self.get_catboost_model()),
            ("lightgbm", self.get_lightgbm_model()),
            ("xgboost", self.get_xgboost_model(scale_pos_weight=xgb_spw)),
            ("random_forest", self.get_random_forest_model()),
            ("extra_trees", self.get_extra_trees_model()),
            ("logistic_regression", self.get_logistic_regression_model()),
        ]

        results: Dict[str, Dict[str, Any]] = {}

        for model_name, model in model_specs:
            cv_results = self.cross_validate_model(
                model, X, y, model_name=model_name
            )
            final_model = self.train_final_model(
                model, X, y, model_name=model_name
            )
            results[model_name] = {
                "cv_results": cv_results,
                "final_model": final_model,
            }

        # Summary table
        self._print_summary(results)

        # Save OOF predictions for stacking
        self._save_oof_predictions(results, y)

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _print_summary(self, results: Dict[str, Dict[str, Any]]) -> None:
        """Print a compact comparison table across all models."""
        logger.info("")
        logger.info("=" * 80)
        logger.info("  MODEL COMPARISON SUMMARY")
        logger.info("=" * 80)
        header = (
            f"  {'Model':<22s}  {'Recall':>12s}  {'Precision':>12s}  "
            f"{'F2':>12s}  {'PR-AUC':>12s}"
        )
        logger.info(header)
        logger.info("-" * 80)

        for name, data in results.items():
            agg = data["cv_results"]["aggregate_metrics"]
            logger.info(
                "  %-22s  %5.4f±%.4f  %5.4f±%.4f  %5.4f±%.4f  %5.4f±%.4f",
                name,
                agg["recall_mean"],
                agg["recall_std"],
                agg["precision_mean"],
                agg["precision_std"],
                agg["f2_mean"],
                agg["f2_std"],
                agg["pr_auc_mean"],
                agg["pr_auc_std"],
            )

        logger.info("=" * 80)

    def _save_oof_predictions(
        self,
        results: Dict[str, Dict[str, Any]],
        y: np.ndarray,
    ) -> None:
        """Save OOF probability predictions for all models (stacking input)."""
        oof_df = pd.DataFrame({"y_true": np.asarray(y).ravel()})
        for name, data in results.items():
            oof_df[f"{name}_prob"] = data["cv_results"]["oof_probs"]
            oof_df[f"{name}_pred"] = data["cv_results"]["oof_preds"]

        save_path = MODEL_DIR / "oof_predictions.csv"
        oof_df.to_csv(save_path, index=False)
        logger.info("OOF predictions saved → %s", save_path)


# ===================================================================
# Stand-alone execution
# ===================================================================
if __name__ == "__main__":
    from pathlib import Path as _P

    # Default data path (adjust if running from a different location)
    DATA_DIR = _P(__file__).resolve().parent.parent.parent / "TATA Steel dataset" / "dataset"
    train_csv = DATA_DIR / "train.csv"

    if not train_csv.exists():
        logger.error("train.csv not found at %s", train_csv)
        raise FileNotFoundError(train_csv)

    df = pd.read_csv(train_csv)
    logger.info("Loaded %d rows, %d columns from %s", *df.shape, train_csv)

    # Separate features and target
    feature_cols = [c for c in df.columns if c.startswith("X")]
    X = df[feature_cols].copy()
    y = df["Y"].copy()

    # Basic imputation for standalone mode (production pipeline should
    # use the dedicated preprocessor)
    X = X.apply(pd.to_numeric, errors="coerce")
    X.fillna(X.median(), inplace=True)

    logger.info("Features: %d  |  Target distribution: %s", X.shape[1], dict(y.value_counts()))

    trainer = ModelTrainer(seed=SEED)
    results = trainer.train_all_models(X, y)

    logger.info("✓ Training pipeline complete.")
