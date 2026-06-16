"""
ensemble.py — Ensemble methods for the TATA Steel defect detection pipeline.

Provides weighted averaging, stacking, voting, threshold optimisation, and
precision-recall analysis.  Every method is designed with a recall-first
philosophy: we never want to miss a defective coil, but we also want
precision ≥ 0.9 to avoid excessive false alarms.

Supported base learners: CatBoost, XGBoost, LightGBM (but the API is
model-agnostic — any estimator exposing `predict_proba` works).

Author : TATA Steel ML Pipeline
Created: 2026-05-23
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED: int = 42
MODELS_DIR: Path = Path(__file__).resolve().parent.parent / "models"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)


# ==========================================================================#
#  EnsembleBuilder                                                          #
# ==========================================================================#
class EnsembleBuilder:
    """Orchestrates ensemble construction and threshold tuning.

    Parameters
    ----------
    seed : int
        Global random seed for reproducibility.
    models_dir : Path or str, optional
        Directory to persist ensemble configuration artefacts.
        Defaults to ``../models/`` relative to this source file.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, seed: int = SEED, models_dir: Optional[Union[str, Path]] = None):
        self.seed: int = seed
        self.models_dir: Path = Path(models_dir) if models_dir else MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # State that gets populated during fitting
        self.optimized_weights_: Optional[Dict[str, float]] = None
        self.optimal_threshold_: Optional[float] = None
        self.meta_learner_: Optional[LogisticRegression] = None
        self.ensemble_config_: Dict[str, Any] = {}

        np.random.seed(self.seed)
        logger.info("EnsembleBuilder initialised (seed=%d, models_dir=%s)",
                     self.seed, self.models_dir)

    # ==================================================================
    # 1.  Weighted-average ensemble
    # ==================================================================
    def weighted_average_ensemble(
        self,
        predictions_dict: Dict[str, np.ndarray],
        weights: Optional[Dict[str, float]] = None,
        y_true: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Combine model probability predictions via weighted average.

        Parameters
        ----------
        predictions_dict : dict[str, ndarray]
            ``{model_name: predicted_probabilities}`` — each array has shape
            ``(n_samples,)`` with values in [0, 1].
        weights : dict[str, float] or None
            Per-model weights.  When *None* **and** ``y_true`` is supplied the
            weights are optimised automatically to maximise F2.  When *None*
            and ``y_true`` is absent, equal weights are used.
        y_true : ndarray or None
            Ground-truth labels.  Required only when ``weights is None`` and
            you want automatic optimisation.

        Returns
        -------
        ndarray
            Blended probability array of shape ``(n_samples,)``.
        """
        model_names = list(predictions_dict.keys())
        preds_matrix = np.column_stack(
            [predictions_dict[name] for name in model_names]
        )  # (n_samples, n_models)

        if weights is None and y_true is not None:
            # Optimise weights for F2
            weights = self.optimize_weights(predictions_dict, y_true, metric="f2")
        elif weights is None:
            # Equal weighting fallback
            equal_w = 1.0 / len(model_names)
            weights = {name: equal_w for name in model_names}
            logger.info("Using equal weights — no y_true provided for optimisation.")

        # Normalise so weights sum to 1
        w_array = np.array([weights[name] for name in model_names])
        w_array = w_array / w_array.sum()

        blended = preds_matrix @ w_array  # (n_samples,)
        logger.info(
            "Weighted-average ensemble: %s",
            {n: round(float(w), 4) for n, w in zip(model_names, w_array)},
        )
        return blended

    # ==================================================================
    # 2.  Weight optimisation (scipy)
    # ==================================================================
    def optimize_weights(
        self,
        predictions_dict: Dict[str, np.ndarray],
        y_true: np.ndarray,
        metric: str = "f2",
        threshold: float = 0.5,
    ) -> Dict[str, float]:
        """Find model weights that maximise *metric* on the training fold.

        The optimisation is done with ``scipy.optimize.minimize`` using the
        Nelder-Mead simplex, which is gradient-free and works well for the
        small number of dimensions we have (number of base learners).

        Parameters
        ----------
        predictions_dict : dict[str, ndarray]
            Model name → predicted probabilities.
        y_true : ndarray
            Ground-truth binary labels.
        metric : str
            ``'f2'`` (default), ``'f1'``, ``'recall'``, or ``'precision'``.
        threshold : float
            Decision threshold for converting probabilities to labels
            when computing the metric.

        Returns
        -------
        dict[str, float]
            Optimised weight per model name (sum ≈ 1).
        """
        model_names = list(predictions_dict.keys())
        n_models = len(model_names)
        preds_matrix = np.column_stack(
            [predictions_dict[name] for name in model_names]
        )

        def _objective(w: np.ndarray) -> float:
            """Negative metric value (we minimise)."""
            w_normed = np.abs(w) / np.abs(w).sum()
            blended = preds_matrix @ w_normed
            y_pred = (blended >= threshold).astype(int)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if metric == "f2":
                    score = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
                elif metric == "f1":
                    score = f1_score(y_true, y_pred, zero_division=0)
                elif metric == "recall":
                    score = recall_score(y_true, y_pred, zero_division=0)
                elif metric == "precision":
                    score = precision_score(y_true, y_pred, zero_division=0)
                else:
                    raise ValueError(f"Unknown metric: {metric}")
            return -score

        # Initial guess: equal weights
        w0 = np.ones(n_models) / n_models

        # Run optimisation with multiple restarts for robustness
        best_result = None
        best_loss = np.inf
        rng = np.random.RandomState(self.seed)

        for trial in range(20):
            if trial == 0:
                init = w0.copy()
            else:
                init = rng.dirichlet(np.ones(n_models))

            result = minimize(
                _objective,
                init,
                method="Nelder-Mead",
                options={"maxiter": 10_000, "xatol": 1e-8, "fatol": 1e-8},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best_result = result

        w_opt = np.abs(best_result.x) / np.abs(best_result.x).sum()
        optimized = {name: float(w) for name, w in zip(model_names, w_opt)}

        self.optimized_weights_ = optimized
        logger.info("Optimised weights (%s): %s  |  best -%s = %.5f",
                     metric,
                     {k: round(v, 4) for k, v in optimized.items()},
                     metric, best_loss)
        return optimized

    # ==================================================================
    # 3.  Stacking ensemble
    # ==================================================================
    def stacking_ensemble(
        self,
        oof_predictions_dict: Dict[str, np.ndarray],
        y_train: np.ndarray,
        test_predictions_dict: Dict[str, np.ndarray],
        meta_learner_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Two-level stacking with OOF predictions as meta-features.

        Level-0 models have already produced out-of-fold (OOF) predictions
        for the training set and full predictions for the test set.  We train
        a Logistic-Regression meta-learner on the OOF matrix, then predict on
        the test meta-feature matrix.

        Parameters
        ----------
        oof_predictions_dict : dict[str, ndarray]
            Model name → OOF predicted probabilities (shape ``(n_train,)``).
        y_train : ndarray
            Ground-truth training labels.
        test_predictions_dict : dict[str, ndarray]
            Model name → test predicted probabilities (shape ``(n_test,)``).
        meta_learner_params : dict or None
            Extra kwargs forwarded to ``LogisticRegression``.

        Returns
        -------
        (oof_stacked, test_stacked) : tuple[ndarray, ndarray]
            OOF and test stacked probabilities.
        """
        model_names = sorted(oof_predictions_dict.keys())

        # Build meta-feature matrices
        X_meta_train = np.column_stack(
            [oof_predictions_dict[n] for n in model_names]
        )
        X_meta_test = np.column_stack(
            [test_predictions_dict[n] for n in model_names]
        )

        # Default meta-learner parameters — tuned toward recall
        default_params: Dict[str, Any] = {
            "C": 1.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 5000,
            "random_state": self.seed,
        }
        if meta_learner_params:
            default_params.update(meta_learner_params)

        meta_clf = LogisticRegression(**default_params)
        meta_clf.fit(X_meta_train, y_train)
        self.meta_learner_ = meta_clf

        # Predict probabilities (class-1)
        oof_stacked = meta_clf.predict_proba(X_meta_train)[:, 1]
        test_stacked = meta_clf.predict_proba(X_meta_test)[:, 1]

        # Evaluate OOF performance
        f2_oof = fbeta_score(y_train, (oof_stacked >= 0.5).astype(int), beta=2)
        logger.info("Stacking meta-learner OOF F2 = %.5f  (features: %s)",
                     f2_oof, model_names)

        return oof_stacked, test_stacked

    # ==================================================================
    # 4.  Voting classifier
    # ==================================================================
    def voting_classifier(
        self,
        models_dict: Dict[str, Any],
        X_test: pd.DataFrame,
        voting: str = "soft",
    ) -> np.ndarray:
        """Aggregate predictions from fitted models via hard or soft voting.

        Parameters
        ----------
        models_dict : dict[str, estimator]
            ``{model_name: fitted_model}`` — each model must expose
            ``predict_proba`` (soft) or ``predict`` (hard).
        X_test : DataFrame
            Test features.
        voting : str
            ``'soft'`` — average predicted probabilities.
            ``'hard'`` — majority vote on binary predictions.

        Returns
        -------
        ndarray
            Aggregated predictions (probabilities for soft, labels for hard).
        """
        model_names = list(models_dict.keys())
        n_models = len(model_names)

        if voting == "soft":
            prob_stack = np.zeros((len(X_test), n_models))
            for i, name in enumerate(model_names):
                model = models_dict[name]
                prob_stack[:, i] = self._get_proba(model, X_test)
            result = prob_stack.mean(axis=1)
            logger.info("Soft voting from %d models.", n_models)
        elif voting == "hard":
            vote_stack = np.zeros((len(X_test), n_models), dtype=int)
            for i, name in enumerate(model_names):
                model = models_dict[name]
                vote_stack[:, i] = self._get_prediction(model, X_test)
            result = (vote_stack.sum(axis=1) >= (n_models / 2)).astype(int)
            logger.info("Hard voting from %d models.", n_models)
        else:
            raise ValueError(f"voting must be 'soft' or 'hard', got '{voting}'")

        return result

    # ==================================================================
    # 5.  Full ensemble pipeline
    # ==================================================================
    def build_ensemble(
        self,
        oof_dict: Dict[str, np.ndarray],
        test_dict: Dict[str, np.ndarray],
        y_train: np.ndarray,
    ) -> Dict[str, Any]:
        """Run the complete ensemble pipeline and return the best blend.

        Steps
        -----
        1. Optimise per-model weights → weighted-average ensemble.
        2. Train a stacking meta-learner on OOF predictions.
        3. Optimise thresholds for both strategies.
        4. Pick the strategy with the highest F2 on OOF.
        5. Save configuration to ``models_dir``.

        Parameters
        ----------
        oof_dict : dict[str, ndarray]
            Model name → OOF probabilities (training set).
        test_dict : dict[str, ndarray]
            Model name → test probabilities.
        y_train : ndarray
            Training labels.

        Returns
        -------
        dict
            Keys: ``'method'``, ``'oof_probs'``, ``'test_probs'``,
            ``'threshold'``, ``'oof_preds'``, ``'test_preds'``,
            ``'metrics'``.
        """
        results: Dict[str, Dict[str, Any]] = {}

        # --- A. Weighted average -------------------------------------------
        logger.info("=" * 60)
        logger.info("Building weighted-average ensemble …")
        wa_probs_oof = self.weighted_average_ensemble(
            oof_dict, weights=None, y_true=y_train,
        )
        wa_weights = self.optimized_weights_
        wa_probs_test = self.weighted_average_ensemble(
            test_dict, weights=wa_weights,
        )
        wa_threshold = self.optimize_threshold(wa_probs_oof, y_train)
        wa_preds_oof = self.apply_threshold(wa_probs_oof, wa_threshold)
        wa_metrics = self._compute_metrics(y_train, wa_preds_oof, wa_probs_oof)

        results["weighted_average"] = {
            "oof_probs": wa_probs_oof,
            "test_probs": wa_probs_test,
            "threshold": wa_threshold,
            "oof_preds": wa_preds_oof,
            "metrics": wa_metrics,
            "weights": wa_weights,
        }
        logger.info("Weighted-avg  →  F2=%.5f  Recall=%.5f  Prec=%.5f  (thr=%.4f)",
                     wa_metrics["f2"], wa_metrics["recall"],
                     wa_metrics["precision"], wa_threshold)

        # --- B. Stacking ---------------------------------------------------
        logger.info("=" * 60)
        logger.info("Building stacking ensemble …")
        stk_oof, stk_test = self.stacking_ensemble(
            oof_dict, y_train, test_dict,
        )
        stk_threshold = self.optimize_threshold(stk_oof, y_train)
        stk_preds_oof = self.apply_threshold(stk_oof, stk_threshold)
        stk_metrics = self._compute_metrics(y_train, stk_preds_oof, stk_oof)

        results["stacking"] = {
            "oof_probs": stk_oof,
            "test_probs": stk_test,
            "threshold": stk_threshold,
            "oof_preds": stk_preds_oof,
            "metrics": stk_metrics,
        }
        logger.info("Stacking      →  F2=%.5f  Recall=%.5f  Prec=%.5f  (thr=%.4f)",
                     stk_metrics["f2"], stk_metrics["recall"],
                     stk_metrics["precision"], stk_threshold)

        # --- C. Pick best --------------------------------------------------
        best_method = max(results, key=lambda m: results[m]["metrics"]["f2"])
        best = results[best_method]
        logger.info("=" * 60)
        logger.info("Best ensemble method: %s  (F2=%.5f)", best_method,
                     best["metrics"]["f2"])

        # --- D. Persist config ---------------------------------------------
        self.ensemble_config_ = {
            "best_method": best_method,
            "threshold": float(best["threshold"]),
            "metrics": {k: float(v) for k, v in best["metrics"].items()},
            "seed": self.seed,
        }
        if best_method == "weighted_average":
            self.ensemble_config_["weights"] = {
                k: float(v) for k, v in wa_weights.items()
            }

        self._save_config(self.ensemble_config_)

        return {
            "method": best_method,
            "oof_probs": best["oof_probs"],
            "test_probs": best["test_probs"],
            "threshold": best["threshold"],
            "oof_preds": best["oof_preds"],
            "test_preds": self.apply_threshold(best["test_probs"], best["threshold"]),
            "metrics": best["metrics"],
            "all_results": results,
        }

    # ==================================================================
    # 6.  Threshold utilities
    # ==================================================================
    def apply_threshold(
        self, probabilities: np.ndarray, threshold: float = 0.5,
    ) -> np.ndarray:
        """Convert probabilities to binary predictions.

        Parameters
        ----------
        probabilities : ndarray
            Predicted probabilities in [0, 1].
        threshold : float
            Decision boundary.

        Returns
        -------
        ndarray of int
            Binary labels (0 or 1).
        """
        return (probabilities >= threshold).astype(int)

    def optimize_threshold(
        self,
        probabilities: np.ndarray,
        y_true: np.ndarray,
        min_precision: float = 0.90,
        n_thresholds: int = 2000,
    ) -> float:
        """Find the threshold that maximises recall with precision ≥ *min_precision*.

        Strategy
        --------
        1. Scan a fine grid of thresholds from 0.01 to 0.99.
        2. Among thresholds where precision ≥ ``min_precision``, pick the one
           with the highest recall.
        3. If no threshold satisfies the precision constraint, fall back to
           maximising the F2-score.

        Parameters
        ----------
        probabilities : ndarray
            Predicted probabilities.
        y_true : ndarray
            Ground-truth labels.
        min_precision : float
            Minimum acceptable precision (default 0.90).
        n_thresholds : int
            Number of candidate thresholds to scan.

        Returns
        -------
        float
            Optimal threshold.
        """
        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        best_thr = 0.5
        best_recall = -1.0
        best_f2_fallback = -1.0
        fallback_thr = 0.5

        for thr in thresholds:
            y_pred = (probabilities >= thr).astype(int)

            # Skip degenerate predictions (all-zero or all-one)
            if y_pred.sum() == 0 or y_pred.sum() == len(y_pred):
                continue

            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)

            # Primary objective: max recall with precision ≥ constraint
            if prec >= min_precision and rec > best_recall:
                best_recall = rec
                best_thr = thr

            # Fallback: max F2 if precision constraint can't be met
            if f2 > best_f2_fallback:
                best_f2_fallback = f2
                fallback_thr = thr

        if best_recall < 0:
            logger.warning(
                "No threshold satisfies precision ≥ %.2f. "
                "Falling back to F2-maximising threshold (%.4f).",
                min_precision, fallback_thr,
            )
            best_thr = fallback_thr

        self.optimal_threshold_ = best_thr
        logger.info("Optimal threshold = %.4f  (recall=%.4f | precision constraint=%.2f)",
                     best_thr, best_recall, min_precision)
        return best_thr

    # ==================================================================
    # 7.  Precision-Recall curve analysis
    # ==================================================================
    def precision_recall_analysis(
        self,
        probabilities: np.ndarray,
        y_true: np.ndarray,
        model_name: str = "ensemble",
        save_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Compute and optionally save precision-recall curve data.

        Parameters
        ----------
        probabilities : ndarray
            Predicted probabilities.
        y_true : ndarray
            Ground-truth labels.
        model_name : str
            Identifier used for logging and file naming.
        save_path : path-like or None
            If given, save a CSV of (precision, recall, threshold) to this
            path.  Otherwise saves to ``models_dir/pr_curve_{model_name}.csv``.

        Returns
        -------
        dict
            ``'precision'``, ``'recall'``, ``'thresholds'``,
            ``'auc_pr'`` (area under the PR curve), ``'best_f2_threshold'``.
        """
        precision_arr, recall_arr, thresholds_arr = precision_recall_curve(
            y_true, probabilities,
        )
        # AUC-PR via trapezoidal rule (recall is x-axis)
        # np.trapezoid is the NumPy ≥ 2.0 replacement for np.trapz
        _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        auc_pr = float(-_trapz(precision_arr, recall_arr))

        # Best F2 from the curve
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # precision_recall_curve returns len(thresholds) = len(precision) - 1
            f2_scores = (
                (1 + 4) * precision_arr[:-1] * recall_arr[:-1]
                / (4 * precision_arr[:-1] + recall_arr[:-1] + 1e-12)
            )
        best_idx = int(np.argmax(f2_scores))
        best_f2_thr = float(thresholds_arr[best_idx])

        logger.info(
            "[%s] AUC-PR = %.5f | Best-F2 threshold = %.4f "
            "(P=%.4f, R=%.4f, F2=%.4f)",
            model_name,
            auc_pr,
            best_f2_thr,
            precision_arr[best_idx],
            recall_arr[best_idx],
            f2_scores[best_idx],
        )

        # Save PR data to CSV
        if save_path is None:
            save_path = self.models_dir / f"pr_curve_{model_name}.csv"
        else:
            save_path = Path(save_path)

        pr_df = pd.DataFrame({
            "precision": precision_arr[:-1],
            "recall": recall_arr[:-1],
            "threshold": thresholds_arr,
            "f2": f2_scores,
        })
        pr_df.to_csv(save_path, index=False)
        logger.info("PR-curve data saved to %s", save_path)

        return {
            "precision": precision_arr,
            "recall": recall_arr,
            "thresholds": thresholds_arr,
            "auc_pr": auc_pr,
            "best_f2_threshold": best_f2_thr,
        }

    def find_recall_precision_tradeoff(
        self,
        probabilities: np.ndarray,
        y_true: np.ndarray,
        target_recall: float = 1.0,
        min_precision: float = 0.90,
    ) -> Dict[str, float]:
        """Locate the operating point closest to *target_recall* and *min_precision*.

        Useful for answering: "What is the lowest threshold I can set to hit
        100 % recall while keeping precision above 90 %?"

        Returns
        -------
        dict
            ``'threshold'``, ``'precision'``, ``'recall'``, ``'f2'``.
        """
        precision_arr, recall_arr, thresholds_arr = precision_recall_curve(
            y_true, probabilities,
        )

        # Candidates meeting the precision floor
        mask = precision_arr[:-1] >= min_precision
        if mask.any():
            # Among those, pick the one closest to target_recall
            diffs = np.abs(recall_arr[:-1][mask] - target_recall)
            idx_in_mask = int(np.argmin(diffs))
            idx = np.where(mask)[0][idx_in_mask]
        else:
            # Relax: pick threshold with best F2
            f2_scores = (
                5 * precision_arr[:-1] * recall_arr[:-1]
                / (4 * precision_arr[:-1] + recall_arr[:-1] + 1e-12)
            )
            idx = int(np.argmax(f2_scores))
            logger.warning("Cannot meet precision ≥ %.2f; using best-F2 point.",
                           min_precision)

        thr = float(thresholds_arr[idx])
        prec = float(precision_arr[idx])
        rec = float(recall_arr[idx])
        f2 = float(
            5 * prec * rec / (4 * prec + rec + 1e-12)
        )

        logger.info(
            "Trade-off point: threshold=%.4f  precision=%.4f  recall=%.4f  F2=%.4f",
            thr, prec, rec, f2,
        )
        return {"threshold": thr, "precision": prec, "recall": rec, "f2": f2}

    # ==================================================================
    #  Private helpers
    # ==================================================================
    @staticmethod
    def _get_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
        """Extract class-1 probabilities from a fitted estimator."""
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            # Handle both (n,) and (n, 2) shapes
            if proba.ndim == 2:
                return proba[:, 1]
            return proba
        raise AttributeError(
            f"{type(model).__name__} does not expose `predict_proba`."
        )

    @staticmethod
    def _get_prediction(model: Any, X: pd.DataFrame) -> np.ndarray:
        """Get hard predictions from a fitted estimator."""
        return model.predict(X).astype(int)

    @staticmethod
    def _compute_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Calculate the standard metric suite."""
        metrics = {
            "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        }
        if y_prob is not None:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
            except ValueError:
                metrics["roc_auc"] = float("nan")
        return metrics

    def _save_config(self, config: Dict[str, Any]) -> Path:
        """Persist ensemble configuration as JSON."""
        out_path = self.models_dir / "ensemble_config.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2, default=str)
        logger.info("Ensemble config saved → %s", out_path)
        return out_path

    # ==================================================================
    #  Repr
    # ==================================================================
    def __repr__(self) -> str:
        return (
            f"EnsembleBuilder(seed={self.seed}, "
            f"models_dir='{self.models_dir}')"
        )


# ==========================================================================#
#  Convenience entry point                                                  #
# ==========================================================================#
def quick_ensemble(
    oof_dict: Dict[str, np.ndarray],
    test_dict: Dict[str, np.ndarray],
    y_train: np.ndarray,
    seed: int = SEED,
) -> Dict[str, Any]:
    """One-liner to build, optimise, and return the best ensemble.

    >>> result = quick_ensemble(oof, test, y_train)
    >>> submission_preds = result['test_preds']
    """
    builder = EnsembleBuilder(seed=seed)
    return builder.build_ensemble(oof_dict, test_dict, y_train)


# ==========================================================================#
#  Module-level demo / smoke test                                           #
# ==========================================================================#
if __name__ == "__main__":
    print("=" * 60)
    print("  ensemble.py — smoke test")
    print("=" * 60)

    np.random.seed(SEED)
    N_TRAIN, N_TEST = 500, 100

    # Synthetic ground truth
    y_train = np.random.binomial(1, 0.3, size=N_TRAIN)

    # Fake OOF / test probabilities for three "models"
    oof = {
        "catboost": np.clip(y_train + np.random.normal(0, 0.3, N_TRAIN), 0, 1),
        "xgboost": np.clip(y_train + np.random.normal(0, 0.35, N_TRAIN), 0, 1),
        "lightgbm": np.clip(y_train + np.random.normal(0, 0.25, N_TRAIN), 0, 1),
    }
    test = {
        name: np.random.uniform(0, 1, N_TEST) for name in oof
    }

    builder = EnsembleBuilder(seed=SEED)

    # Weighted average
    wa = builder.weighted_average_ensemble(oof, y_true=y_train)
    print(f"\nWeighted-avg OOF shape: {wa.shape}")

    # Threshold optimisation
    thr = builder.optimize_threshold(wa, y_train)
    print(f"Optimal threshold: {thr:.4f}")

    # PR analysis
    pr = builder.precision_recall_analysis(wa, y_train, model_name="smoke_test")
    print(f"AUC-PR: {pr['auc_pr']:.4f}")

    # Full pipeline
    result = builder.build_ensemble(oof, test, y_train)
    print(f"\nBest method : {result['method']}")
    print(f"Test preds  : {result['test_preds'].sum()} / {N_TEST} flagged as defective")
    print(f"Metrics     : {result['metrics']}")
    print("\n✓ Smoke test passed.")
