"""
evaluation.py — Model Evaluation & Error Analysis for Steel Defect Detection
=============================================================================

Provides:
  • ModelEvaluator class with comprehensive metrics, visualisations, and
    diagnostic utilities tailored to a recall-first binary-classification
    pipeline (steel coil defect detection).
  • Standalone F2-score / F-beta helpers.

All plots default to publication-quality settings (300 dpi, tight layout,
Seaborn "whitegrid" style).

Author : TATA Steel ML Pipeline
Created: 2026-05-23
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # non-interactive backend – safe for scripts & notebooks
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix as sk_confusion_matrix,
    f1_score,
    fbeta_score as sk_fbeta_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils import resample

# ── Global constants ──────────────────────────────────────────────────────────
SEED: int = 42
DEFAULT_SAVE_DIR: str = os.path.join("..", "notebooks")
DPI: int = 300
FIG_FORMAT: str = "png"

# Consistent style
sns.set_style("whitegrid")
plt.rcParams.update(
    {
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
    }
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Standalone helpers
# ═══════════════════════════════════════════════════════════════════════════════

def f2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute F2-score (beta=2).

    F2 weighs recall higher than precision, suitable for defect-detection
    scenarios where missing a defect is far more costly than a false alarm.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth binary labels.
    y_pred : array-like of shape (n_samples,)
        Predicted binary labels.

    Returns
    -------
    float
        The F2-score in [0, 1].
    """
    return sk_fbeta_score(np.asarray(y_true), np.asarray(y_pred), beta=2, zero_division=0)


def fbeta_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    beta: float = 2.0,
) -> float:
    """Thin wrapper around sklearn's ``fbeta_score`` with sane defaults.

    Parameters
    ----------
    y_true : array-like
        Ground-truth binary labels.
    y_pred : array-like
        Predicted binary labels.
    beta : float, default=2.0
        Weight of recall in the harmonic mean.

    Returns
    -------
    float
        The F-beta score.
    """
    return sk_fbeta_score(
        np.asarray(y_true),
        np.asarray(y_pred),
        beta=beta,
        zero_division=0,
    )


def _ensure_dir(path: Union[str, Path]) -> Path:
    """Create *path* (and parents) if it does not exist.  Returns a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = SEED,
) -> Tuple[float, float, float]:
    """Compute *metric_fn(y_true, y_score)* with bootstrap confidence intervals.

    Returns
    -------
    (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        yt, ys = y_true[idx], y_score[idx]
        # Skip degenerate bootstrap samples (single class)
        if len(np.unique(yt)) < 2:
            continue
        try:
            scores.append(metric_fn(yt, ys))
        except Exception:
            continue
    if not scores:
        point = metric_fn(y_true, y_score)
        return point, point, point
    alpha = (1 - ci) / 2
    lower = np.percentile(scores, 100 * alpha)
    upper = np.percentile(scores, 100 * (1 - alpha))
    point = metric_fn(y_true, y_score)
    return float(point), float(lower), float(upper)


# ═══════════════════════════════════════════════════════════════════════════════
#  ModelEvaluator
# ═══════════════════════════════════════════════════════════════════════════════

class ModelEvaluator:
    """End-to-end evaluation toolkit for the steel defect detection pipeline.

    Usage
    -----
    >>> evaluator = ModelEvaluator()
    >>> metrics = evaluator.compute_metrics(y_true, y_pred, y_prob)
    >>> evaluator.print_classification_report(y_true, y_pred, y_prob)
    >>> evaluator.generate_error_report(X, y_true, y_pred, y_prob,
    ...                                 feature_names, save_dir="reports/")
    """

    # ── initialisation ────────────────────────────────────────────────────
    def __init__(self) -> None:
        """Initialise the evaluator (stateless – keeps no mutable state)."""
        self.seed: int = SEED

    # ── core metrics ──────────────────────────────────────────────────────

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compute a comprehensive dictionary of classification metrics.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,)
            Ground-truth binary labels (0 = No Defect, 1 = Defect).
        y_pred : array-like of shape (n_samples,)
            Predicted binary labels.
        y_prob : array-like of shape (n_samples,), optional
            Predicted probability for the positive class.

        Returns
        -------
        dict
            Keys: recall, precision, f1, f2, accuracy, specificity,
            mcc, pr_auc, roc_auc, log_loss, confusion_matrix,
            and optionally *_ci_lower / *_ci_upper for probabilistic metrics.
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        cm = sk_confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        metrics: Dict[str, Any] = {
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "f2": f2_score(y_true, y_pred),
            "accuracy": accuracy_score(y_true, y_pred),
            "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
            "mcc": matthews_corrcoef(y_true, y_pred),
            "confusion_matrix": cm,
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        }

        if y_prob is not None:
            y_prob = np.asarray(y_prob)
            # ROC-AUC with CI
            roc_pt, roc_lo, roc_hi = _bootstrap_ci(
                y_true, y_prob, roc_auc_score
            )
            metrics["roc_auc"] = roc_pt
            metrics["roc_auc_ci_lower"] = roc_lo
            metrics["roc_auc_ci_upper"] = roc_hi

            # PR-AUC with CI
            pr_pt, pr_lo, pr_hi = _bootstrap_ci(
                y_true, y_prob, average_precision_score
            )
            metrics["pr_auc"] = pr_pt
            metrics["pr_auc_ci_lower"] = pr_lo
            metrics["pr_auc_ci_upper"] = pr_hi

            # Log-loss
            try:
                metrics["log_loss"] = log_loss(y_true, y_prob)
            except Exception:
                metrics["log_loss"] = None
        else:
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None
            metrics["log_loss"] = None

        return metrics

    # ── pretty-print ──────────────────────────────────────────────────────

    def print_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Pretty-print all metrics and return the metrics dict.

        Parameters
        ----------
        y_true, y_pred, y_prob : see ``compute_metrics``.

        Returns
        -------
        dict
            Same as ``compute_metrics`` output.
        """
        metrics = self.compute_metrics(y_true, y_pred, y_prob)

        print("=" * 65)
        print("  STEEL DEFECT DETECTION -- CLASSIFICATION REPORT")
        print("=" * 65)

        # Confusion matrix
        cm = metrics["confusion_matrix"]
        print(f"\n  Confusion Matrix:")
        print(f"  {'':>15} Pred=0   Pred=1")
        print(f"  {'Actual=0':>15}  {cm[0, 0]:>5}    {cm[0, 1]:>5}")
        print(f"  {'Actual=1':>15}  {cm[1, 0]:>5}    {cm[1, 1]:>5}")

        # Core metrics
        print(f"\n  {'Metric':<22} {'Value':>10}")
        print("  " + "-" * 34)
        print(f"  {'Recall (^ first):':<22} {metrics['recall']:>10.4f}")
        print(f"  {'Precision (> 90%):':<22} {metrics['precision']:>10.4f}")
        print(f"  {'F1-score:':<22} {metrics['f1']:>10.4f}")
        print(f"  {'F2-score (primary):':<22} {metrics['f2']:>10.4f}")
        print(f"  {'Accuracy:':<22} {metrics['accuracy']:>10.4f}")
        print(f"  {'Specificity:':<22} {metrics['specificity']:>10.4f}")
        print(f"  {'MCC:':<22} {metrics['mcc']:>10.4f}")

        if metrics["roc_auc"] is not None:
            lo = metrics.get("roc_auc_ci_lower", metrics["roc_auc"])
            hi = metrics.get("roc_auc_ci_upper", metrics["roc_auc"])
            print(f"  {'ROC-AUC:':<22} {metrics['roc_auc']:>10.4f}  "
                  f"[{lo:.4f}, {hi:.4f}]")
        if metrics["pr_auc"] is not None:
            lo = metrics.get("pr_auc_ci_lower", metrics["pr_auc"])
            hi = metrics.get("pr_auc_ci_upper", metrics["pr_auc"])
            print(f"  {'PR-AUC:':<22} {metrics['pr_auc']:>10.4f}  "
                  f"[{lo:.4f}, {hi:.4f}]")
        if metrics.get("log_loss") is not None:
            print(f"  {'Log-loss:':<22} {metrics['log_loss']:>10.4f}")

        # Sklearn report
        print("\n  Detailed sklearn report:")
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=["No Defect (0)", "Defect (1)"],
                digits=4,
            )
        )

        # Pass / fail banner
        recall_ok = metrics["recall"] >= 1.0 - 1e-9
        prec_ok = metrics["precision"] >= 0.90
        status = "[PASS]" if (recall_ok and prec_ok) else "[FAIL]"
        print(f"  Recall = 100%: {'YES' if recall_ok else 'NO'}")
        print(f"  Precision > 90%: {'YES' if prec_ok else 'NO'}")
        print(f"  Overall status: {status}")
        print("=" * 65)

        return metrics

    # -- Confusion matrix plot ---------------------------------------------

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot an annotated confusion matrix heatmap.

        Parameters
        ----------
        y_true : array-like
        y_pred : array-like
        save_path : str, optional
            If provided, figure is saved to this path.

        Returns
        -------
        matplotlib.figure.Figure
        """
        cm = sk_confusion_matrix(y_true, y_pred)
        cm_pct = cm.astype(float) / cm.sum() * 100

        fig, ax = plt.subplots(figsize=(7, 5.5))

        # Annotation: count + percentage
        annot = np.array(
            [
                [f"{val}\n({pct:.1f}%)" for val, pct in zip(row_v, row_p)]
                for row_v, row_p in zip(cm, cm_pct)
            ]
        )

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=["Pred: No Defect", "Pred: Defect"],
            yticklabels=["True: No Defect", "True: Defect"],
            linewidths=1.5,
            linecolor="white",
            cbar_kws={"label": "Count"},
            ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontweight="bold")
        ax.set_ylabel("True Label", fontweight="bold")
        ax.set_title("Confusion Matrix — Steel Defect Detection", fontweight="bold")

        # Highlight FN cell in red border
        fn_row, fn_col = 1, 0  # FN position
        ax.add_patch(
            plt.Rectangle(
                (fn_col, fn_row), 1, 1,
                fill=False, edgecolor="red", linewidth=3,
            )
        )
        ax.annotate(
            "<- FN (critical)",
            xy=(fn_col + 0.5, fn_row + 0.9),
            fontsize=9,
            color="red",
            ha="center",
        )

        plt.tight_layout()
        if save_path:
            _ensure_dir(Path(save_path).parent)
            fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
            print(f"  [INFO] Confusion matrix saved -> {save_path}")
        plt.close(fig)
        return fig

    # -- Precision-Recall curve --------------------------------------------

    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot Precision-Recall curve with threshold annotations.

        Parameters
        ----------
        y_true : array-like
        y_prob : array-like — predicted probabilities for positive class.
        save_path : str, optional

        Returns
        -------
        matplotlib.figure.Figure
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)

        precision_arr, recall_arr, thresholds = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall_arr, precision_arr, lw=2.0, color="#1f77b4",
                label=f"PR Curve (AP = {ap:.4f})")
        ax.fill_between(recall_arr, precision_arr, alpha=0.15, color="#1f77b4")

        # Annotate specific threshold points
        target_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        for t in target_thresholds:
            idx = np.argmin(np.abs(thresholds - t))
            ax.scatter(recall_arr[idx], precision_arr[idx], s=50, zorder=5,
                       color="red", edgecolors="black", linewidths=0.5)
            ax.annotate(
                f"t={t:.1f}",
                (recall_arr[idx], precision_arr[idx]),
                textcoords="offset points",
                xytext=(8, 8),
                fontsize=8,
                color="darkred",
            )

        # Reference lines
        ax.axhline(y=0.90, color="green", linestyle="--", alpha=0.6,
                    label="Precision = 90% target")
        ax.axvline(x=1.0, color="orange", linestyle="--", alpha=0.6,
                    label="Recall = 100% target")

        # Find best F2 threshold
        f2_scores = (5 * precision_arr[:-1] * recall_arr[:-1]) / (
            4 * precision_arr[:-1] + recall_arr[:-1] + 1e-12
        )
        best_f2_idx = np.argmax(f2_scores)
        best_thresh = thresholds[best_f2_idx]
        ax.scatter(
            recall_arr[best_f2_idx], precision_arr[best_f2_idx],
            s=150, marker="*", color="gold", edgecolors="black",
            zorder=6, label=f"Best F2 threshold = {best_thresh:.3f}",
        )

        ax.set_xlabel("Recall", fontweight="bold")
        ax.set_ylabel("Precision", fontweight="bold")
        ax.set_title("Precision-Recall Curve — Steel Defect Detection",
                      fontweight="bold")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.05])
        ax.legend(loc="lower left", fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            _ensure_dir(Path(save_path).parent)
            fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
            print(f"  [INFO] PR curve saved -> {save_path}")
        plt.close(fig)
        return fig

    # -- ROC curve ---------------------------------------------------------

    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot ROC curve with AUC and confidence interval.

        Parameters
        ----------
        y_true : array-like
        y_prob : array-like
        save_path : str, optional

        Returns
        -------
        matplotlib.figure.Figure
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)

        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        roc_auc_val = auc(fpr, tpr)

        # Bootstrap CI
        _, ci_lo, ci_hi = _bootstrap_ci(y_true, y_prob, roc_auc_score)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, lw=2.0, color="#d62728",
                label=f"ROC (AUC = {roc_auc_val:.4f} [{ci_lo:.4f}, {ci_hi:.4f}])")
        ax.fill_between(fpr, tpr, alpha=0.12, color="#d62728")
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random")

        # Youden's J – best operating point
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        ax.scatter(
            fpr[best_idx], tpr[best_idx], s=120, marker="*",
            color="gold", edgecolors="black", zorder=6,
            label=f"Youden's J (t={thresholds[best_idx]:.3f})",
        )

        ax.set_xlabel("False Positive Rate", fontweight="bold")
        ax.set_ylabel("True Positive Rate", fontweight="bold")
        ax.set_title("ROC Curve — Steel Defect Detection", fontweight="bold")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.05])
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            _ensure_dir(Path(save_path).parent)
            fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
            print(f"  [INFO] ROC curve saved -> {save_path}")
        plt.close(fig)
        return fig

    # -- False-negative analysis -------------------------------------------

    def analyze_false_negatives(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        feature_names: List[str],
    ) -> pd.DataFrame:
        """Analyse false-negative samples: which features differ from TN.

        For each FN sample, compute how many standard deviations each feature
        is from the True-Negative mean.  Returns a DataFrame sorted by mean
        absolute z-score (most anomalous FN first).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y_true, y_pred : binary arrays
        y_prob : predicted positive-class probabilities
        feature_names : list of feature column names

        Returns
        -------
        pd.DataFrame
            One row per FN sample with z-scores per feature, predicted
            probability, and mean absolute z-score.
        """
        X = np.asarray(X)
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        y_prob = np.asarray(y_prob)

        fn_mask = (y_true == 1) & (y_pred == 0)
        tn_mask = (y_true == 0) & (y_pred == 0)

        if fn_mask.sum() == 0:
            print("  [INFO] No false negatives found -- perfect recall!")
            return pd.DataFrame()

        # TN statistics
        tn_mean = X[tn_mask].mean(axis=0)
        tn_std = X[tn_mask].std(axis=0) + 1e-12  # avoid div-by-zero

        # Z-score FN samples w.r.t. TN distribution
        fn_X = X[fn_mask]
        z_scores = (fn_X - tn_mean) / tn_std

        df = pd.DataFrame(z_scores, columns=[f"z_{f}" for f in feature_names])
        df["pred_prob"] = y_prob[fn_mask]
        df["mean_abs_z"] = np.abs(z_scores).mean(axis=1)
        df = df.sort_values("mean_abs_z", ascending=False).reset_index(drop=True)

        # Summary statistics
        print(f"\n  False Negative Analysis")
        print(f"  {'-' * 50}")
        print(f"  Total FN samples : {fn_mask.sum()}")
        print(f"  Mean pred prob   : {y_prob[fn_mask].mean():.4f}")
        print(f"  Max  pred prob   : {y_prob[fn_mask].max():.4f}")
        print(f"  Min  pred prob   : {y_prob[fn_mask].min():.4f}")

        # Top features with largest mean |z-score| across all FNs
        mean_abs_z_per_feature = np.abs(z_scores).mean(axis=0)
        top_indices = np.argsort(mean_abs_z_per_feature)[::-1][:10]
        print(f"\n  Top 10 features distinguishing FN from TN:")
        for i, idx in enumerate(top_indices, 1):
            print(f"    {i:>2}. {feature_names[idx]:<10}  "
                  f"mean |z| = {mean_abs_z_per_feature[idx]:.3f}")

        return df

    # -- Hardest samples ---------------------------------------------------

    def analyze_hardest_samples(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        feature_names: List[str],
        n: int = 20,
    ) -> pd.DataFrame:
        """Find samples with the highest prediction uncertainty.

        Uncertainty is measured as proximity of ``y_prob`` to 0.5.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y_true : binary array
        y_prob : predicted probabilities
        feature_names : list of feature names
        n : int, default=20
            Number of hardest samples to return.

        Returns
        -------
        pd.DataFrame
            Hardest samples with features, true label, predicted prob,
            and uncertainty score.
        """
        X = np.asarray(X)
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)

        uncertainty = 1.0 - np.abs(y_prob - 0.5) * 2  # 1 = most uncertain
        top_idx = np.argsort(uncertainty)[::-1][:n]

        df = pd.DataFrame(X[top_idx], columns=feature_names)
        df.insert(0, "true_label", y_true[top_idx])
        df.insert(1, "pred_prob", y_prob[top_idx])
        df.insert(2, "uncertainty", uncertainty[top_idx])
        df = df.reset_index(drop=True)

        print(f"\n  Hardest {n} Samples (highest uncertainty)")
        print(f"  {'-' * 55}")
        print(f"  Uncertainty range: [{uncertainty[top_idx].min():.4f}, "
              f"{uncertainty[top_idx].max():.4f}]")
        label_counts = pd.Series(y_true[top_idx]).value_counts()
        for label, count in label_counts.items():
            print(f"    Class {int(label)}: {count} samples")

        return df

    # -- Calibration analysis ----------------------------------------------

    def calibration_analysis(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        save_path: Optional[str] = None,
        n_bins: int = 10,
    ) -> plt.Figure:
        """Plot reliability (calibration) diagram.

        Parameters
        ----------
        y_true : array-like
        y_prob : array-like
        save_path : str, optional
        n_bins : int, default=10

        Returns
        -------
        matplotlib.figure.Figure
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob)

        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_prob, n_bins=n_bins, strategy="uniform"
        )

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}
        )

        # Reliability diagram
        ax1.plot(
            mean_predicted_value,
            fraction_of_positives,
            "s-",
            color="#2ca02c",
            lw=2.0,
            label="Model",
        )
        ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Perfectly calibrated")
        ax1.set_xlabel("Mean Predicted Probability")
        ax1.set_ylabel("Fraction of Positives")
        ax1.set_title("Calibration Plot — Steel Defect Detection", fontweight="bold")
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([-0.02, 1.02])
        ax1.set_ylim([-0.02, 1.05])

        # Histogram of predicted probabilities
        ax2.hist(y_prob, bins=50, color="#1f77b4", alpha=0.7, edgecolor="black",
                 linewidth=0.5)
        ax2.set_xlabel("Predicted Probability")
        ax2.set_ylabel("Count")
        ax2.set_title("Distribution of Predicted Probabilities")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            _ensure_dir(Path(save_path).parent)
            fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
            print(f"  [INFO] Calibration plot saved -> {save_path}")
        plt.close(fig)
        return fig

    # -- Class-separation analysis -----------------------------------------

    def class_separation_analysis(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        save_path: Optional[str] = None,
        top_k: int = 16,
    ) -> plt.Figure:
        """KDE + violin plots showing feature distributions by class.

        Only the ``top_k`` most discriminative features (ranked by absolute
        difference of class means, normalised by pooled std) are shown.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : binary labels
        feature_names : list of str
        save_path : str, optional
        top_k : int, default=16

        Returns
        -------
        matplotlib.figure.Figure
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        # Rank features by standardised mean difference (Cohen's d approx)
        class_0 = X[y == 0]
        class_1 = X[y == 1]
        mean_diff = np.abs(class_1.mean(axis=0) - class_0.mean(axis=0))
        pooled_std = np.sqrt(
            (class_0.std(axis=0) ** 2 + class_1.std(axis=0) ** 2) / 2 + 1e-12
        )
        d_scores = mean_diff / pooled_std
        top_indices = np.argsort(d_scores)[::-1][:top_k]

        n_cols = 4
        n_rows = int(np.ceil(top_k / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = axes.flatten()

        for i, feat_idx in enumerate(top_indices):
            ax = axes[i]
            feat_name = feature_names[feat_idx]
            data_0 = class_0[:, feat_idx]
            data_1 = class_1[:, feat_idx]

            # KDE overlay
            sns.kdeplot(data_0, ax=ax, fill=True, alpha=0.35, color="#1f77b4",
                        label="No Defect", warn_singular=False)
            sns.kdeplot(data_1, ax=ax, fill=True, alpha=0.35, color="#d62728",
                        label="Defect", warn_singular=False)

            ax.set_title(f"{feat_name}  (d={d_scores[feat_idx]:.2f})", fontsize=10)
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, alpha=0.2)

        # Turn off unused axes
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle(
            f"Class-Separation Analysis -- Top {top_k} Features (by Cohen's d)",
            fontweight="bold",
            fontsize=14,
            y=1.01,
        )
        plt.tight_layout()

        if save_path:
            _ensure_dir(Path(save_path).parent)
            fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
            print(f"  [INFO] Class separation plot saved -> {save_path}")
        plt.close(fig)
        return fig

    # -- Model comparison --------------------------------------------------

    def compare_models(
        self,
        results_dict: Dict[str, Dict[str, Any]],
    ) -> pd.DataFrame:
        """Compare multiple models side by side in a formatted table.

        Parameters
        ----------
        results_dict : dict
            ``{model_name: metrics_dict}`` where *metrics_dict* has the keys
            produced by ``compute_metrics``.

        Returns
        -------
        pd.DataFrame
            Comparison table sorted by F2-score descending.
        """
        rows = []
        display_cols = [
            "recall", "precision", "f1", "f2", "accuracy",
            "specificity", "mcc", "roc_auc", "pr_auc",
        ]

        for name, m in results_dict.items():
            row = {"Model": name}
            for col in display_cols:
                val = m.get(col, None)
                row[col] = round(val, 4) if val is not None else "—"
            row["FN"] = m.get("fn", "—")
            row["FP"] = m.get("fp", "—")
            rows.append(row)

        df = pd.DataFrame(rows)

        # Sort by F2 descending (treating '—' as -1)
        sort_key = df["f2"].apply(lambda x: x if isinstance(x, (int, float)) else -1)
        df = df.sort_values(by="f2", key=lambda _: sort_key, ascending=False)
        df = df.reset_index(drop=True)

        # Pretty print
        print("\n" + "=" * 120)
        print("  MODEL COMPARISON — Steel Defect Detection Pipeline")
        print("=" * 120)
        with pd.option_context(
            "display.max_columns", None,
            "display.width", 130,
            "display.float_format", "{:.4f}".format,
        ):
            print(df.to_string(index=False))
        print("=" * 120)

        # Highlight best per metric
        print("\n  Best per metric:")
        for col in display_cols:
            numeric = pd.to_numeric(df[col], errors="coerce")
            if numeric.notna().any():
                best_idx = numeric.idxmax()
                print(f"    {col:<14}  ->  {df.loc[best_idx, 'Model']}"
                      f"  ({numeric[best_idx]:.4f})")

        return df

    # -- Full diagnostic report --------------------------------------------

    def generate_error_report(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        feature_names: List[str],
        save_dir: str = DEFAULT_SAVE_DIR,
    ) -> Dict[str, Any]:
        """Generate a full diagnostic report: metrics + all plots + analyses.

        Saves all artefacts into *save_dir*.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y_true : binary array
        y_pred : binary array
        y_prob : predicted probabilities
        feature_names : list of feature names
        save_dir : str
            Directory to save all plots and CSV outputs.

        Returns
        -------
        dict
            ``{"metrics": ..., "fn_analysis": ..., "hardest_samples": ...}``
        """
        save_dir_path = _ensure_dir(save_dir)
        report: Dict[str, Any] = {}

        print("\n" + "=" * 65)
        print("  FULL DIAGNOSTIC REPORT -- Steel Defect Detection")
        print("=" * 65)

        # 1. Metrics & report
        print("\n[1/7] Computing metrics ...")
        metrics = self.print_classification_report(y_true, y_pred, y_prob)
        report["metrics"] = metrics

        # 2. Confusion matrix
        print("\n[2/7] Plotting confusion matrix ...")
        self.plot_confusion_matrix(
            y_true, y_pred,
            save_path=str(save_dir_path / "confusion_matrix.png"),
        )

        # 3. PR curve
        print("\n[3/7] Plotting precision-recall curve ...")
        self.plot_precision_recall_curve(
            y_true, y_prob,
            save_path=str(save_dir_path / "pr_curve.png"),
        )

        # 4. ROC curve
        print("\n[4/7] Plotting ROC curve ...")
        self.plot_roc_curve(
            y_true, y_prob,
            save_path=str(save_dir_path / "roc_curve.png"),
        )

        # 5. Calibration
        print("\n[5/7] Calibration analysis ...")
        self.calibration_analysis(
            y_true, y_prob,
            save_path=str(save_dir_path / "calibration.png"),
        )

        # 6. False-negative analysis
        print("\n[6/7] Analysing false negatives ...")
        fn_df = self.analyze_false_negatives(
            X, y_true, y_pred, y_prob, feature_names
        )
        if not fn_df.empty:
            fn_csv = str(save_dir_path / "false_negatives.csv")
            fn_df.to_csv(fn_csv, index=False)
            print(f"  [INFO] FN analysis saved -> {fn_csv}")
        report["fn_analysis"] = fn_df

        # 7. Hardest samples
        print("\n[7/7] Identifying hardest samples ...")
        hard_df = self.analyze_hardest_samples(
            X, y_true, y_prob, feature_names, n=20
        )
        hard_csv = str(save_dir_path / "hardest_samples.csv")
        hard_df.to_csv(hard_csv, index=False)
        print(f"  [INFO] Hardest samples saved -> {hard_csv}")
        report["hardest_samples"] = hard_df

        print("\n" + "=" * 65)
        print(f"  Report complete.  All artefacts saved in: {save_dir_path}")
        print("=" * 65 + "\n")

        return report


# ===============================================================================
#  Quick smoke-test
# ===============================================================================

if __name__ == "__main__":
    print("Running smoke-test for evaluation module ...\n")

    rng = np.random.RandomState(SEED)
    n = 200
    y_true = rng.binomial(1, 0.3, size=n)
    y_prob = np.clip(y_true + rng.normal(0, 0.3, size=n), 0, 1)
    y_pred = (y_prob >= 0.5).astype(int)

    feature_names = [f"X{i}" for i in range(1, 11)]
    X = rng.randn(n, 10)

    evaluator = ModelEvaluator()

    # Compute & print
    evaluator.print_classification_report(y_true, y_pred, y_prob)

    # Individual plots (not saved)
    evaluator.plot_confusion_matrix(y_true, y_pred)
    evaluator.plot_precision_recall_curve(y_true, y_prob)
    evaluator.plot_roc_curve(y_true, y_prob)
    evaluator.calibration_analysis(y_true, y_prob)

    # FN & hardest
    evaluator.analyze_false_negatives(X, y_true, y_pred, y_prob, feature_names)
    evaluator.analyze_hardest_samples(X, y_true, y_prob, feature_names)

    # Model comparison
    m1 = evaluator.compute_metrics(y_true, y_pred, y_prob)
    m2 = evaluator.compute_metrics(y_true, (y_prob >= 0.4).astype(int), y_prob)
    evaluator.compare_models({"Threshold=0.5": m1, "Threshold=0.4": m2})

    print("\n[OK] Smoke-test passed.")
