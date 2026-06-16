"""
feature_engineering.py
======================
Advanced feature engineering for the TATA Steel defect detection pipeline.

This module provides a FeatureEngineer class that computes a rich set of
derived features from the raw process measurements (X1-X49).  Every fitted
object (KMeans, PCA, IsolationForest) is trained **only** on the training
data and then applied to both train and test splits so there is no data
leakage.  Fitted artefacts are persisted to ``../models/`` via joblib for
later inference.

Feature groups
--------------
1. Row-wise statistical features (mean, std, min, max, range, median,
   skewness, kurtosis)
2. Pairwise interaction features for the top-10 most important feature pairs
   (product, ratio, difference)
3. Stage-level aggregates reflecting the three manufacturing stages
   (rolling → X1-X15, cooling → X16-X33, down-cooler → X34-X49)
4. KMeans cluster labels + centroid distances
5. Isolation Forest anomaly scores
6. PCA components

Author : TATA Steel ML Pipeline
Seed   : 42
"""

from __future__ import annotations

import os
import warnings
from itertools import combinations
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED: int = 42
ID_COL: str = "CoilID"
TARGET_COL: str = "Y"

# Raw feature column names
FEATURE_COLS: List[str] = [f"X{i}" for i in range(1, 50)]

# Manufacturing process stages
STAGE_1_COLS: List[str] = [f"X{i}" for i in range(1, 16)]    # rolling
STAGE_2_COLS: List[str] = [f"X{i}" for i in range(16, 34)]   # cooling
STAGE_3_COLS: List[str] = [f"X{i}" for i in range(34, 50)]   # down-cooler

# Default path for persisted model artefacts (relative to *this* file)
DEFAULT_MODEL_DIR: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "models"
)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def _safe_ratio(a: pd.Series, b: pd.Series, fill: float = 0.0) -> pd.Series:
    """Element-wise ratio ``a / b`` that replaces inf / NaN with *fill*."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = a / b
    result = result.replace([np.inf, -np.inf], np.nan).fillna(fill)
    return result


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class FeatureEngineer:
    """End-to-end feature engineering pipeline.

    Parameters
    ----------
    model_dir : str, optional
        Directory where fitted artefacts (KMeans, PCA, …) are persisted.
        Defaults to ``../models/`` relative to this source file.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        model_dir: str = DEFAULT_MODEL_DIR,
        seed: int = SEED,
    ) -> None:
        self.model_dir = model_dir
        self.seed = seed

        # Fitted objects (populated during training)
        self._kmeans: Optional[KMeans] = None
        self._kmeans_scaler: Optional[StandardScaler] = None
        self._iso_forest: Optional[IsolationForest] = None
        self._iso_scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._pca_scaler: Optional[StandardScaler] = None

        # Ensure models directory exists
        Path(self.model_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Row-wise statistical features
    # ------------------------------------------------------------------
    def compute_statistical_features(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
    ) -> pd.DataFrame:
        """Add row-wise summary statistics across *feature_cols*.

        New columns
        -----------
        stat_mean, stat_std, stat_min, stat_max, stat_range,
        stat_median, stat_skew, stat_kurtosis

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe (modified **in-place** and returned).
        feature_cols : list[str]
            Columns to aggregate row-wise.

        Returns
        -------
        pd.DataFrame
            The dataframe with new statistical columns appended.
        """
        subset = df[feature_cols].astype(float)

        df["stat_mean"] = subset.mean(axis=1)
        df["stat_std"] = subset.std(axis=1)
        df["stat_min"] = subset.min(axis=1)
        df["stat_max"] = subset.max(axis=1)
        df["stat_range"] = df["stat_max"] - df["stat_min"]
        df["stat_median"] = subset.median(axis=1)

        # Skewness and kurtosis (Fisher definition) – computed row-wise
        df["stat_skew"] = subset.apply(
            lambda row: scipy_skew(row.dropna(), bias=False)
            if row.dropna().shape[0] > 2
            else 0.0,
            axis=1,
        )
        df["stat_kurtosis"] = subset.apply(
            lambda row: scipy_kurtosis(row.dropna(), fisher=True, bias=False)
            if row.dropna().shape[0] > 3
            else 0.0,
            axis=1,
        )

        return df

    # ------------------------------------------------------------------
    # 2. Interaction features (top-10 pairs)
    # ------------------------------------------------------------------
    def compute_interaction_features(
        self,
        df: pd.DataFrame,
        top_features: List[str],
    ) -> pd.DataFrame:
        """Create product, ratio, and difference features for the **top-10**
        most important feature pairs.

        The pairs are formed from the ordered *top_features* list by taking
        combinations of the first ``min(len(top_features), 5)`` features,
        yielding at most C(5,2)=10 pairs.

        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe (modified in-place).
        top_features : list[str]
            Features ranked by importance (most important first).

        Returns
        -------
        pd.DataFrame
        """
        # Take up to 5 features → up to 10 pairs
        selected = top_features[: min(len(top_features), 5)]
        pairs = list(combinations(selected, 2))[:10]

        for f1, f2 in pairs:
            tag = f"{f1}_{f2}"
            df[f"inter_mul_{tag}"] = df[f1].astype(float) * df[f2].astype(float)
            df[f"inter_ratio_{tag}"] = _safe_ratio(
                df[f1].astype(float), df[f2].astype(float)
            )
            df[f"inter_diff_{tag}"] = df[f1].astype(float) - df[f2].astype(float)

        return df

    # ------------------------------------------------------------------
    # 3. Stage aggregates
    # ------------------------------------------------------------------
    def compute_stage_aggregates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute per-stage (rolling / cooling / down-cooler) statistics and
        cross-stage interaction features.

        New columns (per stage)
        -----------------------
        stage{N}_mean, stage{N}_std

        Cross-stage interactions
        ------------------------
        stage_12_mean_diff, stage_23_mean_diff, stage_13_mean_diff,
        stage_12_mean_ratio, stage_23_mean_ratio, stage_13_mean_ratio,
        stage_12_std_ratio, stage_23_std_ratio, stage_13_std_ratio

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        stages = {
            1: STAGE_1_COLS,
            2: STAGE_2_COLS,
            3: STAGE_3_COLS,
        }

        # Per-stage mean & std
        for stage_id, cols in stages.items():
            valid_cols = [c for c in cols if c in df.columns]
            subset = df[valid_cols].astype(float)
            df[f"stage{stage_id}_mean"] = subset.mean(axis=1)
            df[f"stage{stage_id}_std"] = subset.std(axis=1)

        # Cross-stage interactions: differences
        df["stage_12_mean_diff"] = df["stage1_mean"] - df["stage2_mean"]
        df["stage_23_mean_diff"] = df["stage2_mean"] - df["stage3_mean"]
        df["stage_13_mean_diff"] = df["stage1_mean"] - df["stage3_mean"]

        # Cross-stage interactions: mean ratios
        df["stage_12_mean_ratio"] = _safe_ratio(df["stage1_mean"], df["stage2_mean"])
        df["stage_23_mean_ratio"] = _safe_ratio(df["stage2_mean"], df["stage3_mean"])
        df["stage_13_mean_ratio"] = _safe_ratio(df["stage1_mean"], df["stage3_mean"])

        # Cross-stage interactions: std ratios
        df["stage_12_std_ratio"] = _safe_ratio(df["stage1_std"], df["stage2_std"])
        df["stage_23_std_ratio"] = _safe_ratio(df["stage2_std"], df["stage3_std"])
        df["stage_13_std_ratio"] = _safe_ratio(df["stage1_std"], df["stage3_std"])

        return df

    # ------------------------------------------------------------------
    # 4. KMeans clustering features
    # ------------------------------------------------------------------
    def compute_clustering_features(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        n_clusters: int = 5,
        *,
        is_train: bool = True,
    ) -> pd.DataFrame:
        """Add KMeans cluster labels and distance-to-centroid features.

        During training the KMeans model and its associated StandardScaler
        are fitted and persisted.  At test time the previously fitted objects
        are loaded.

        Parameters
        ----------
        df : pd.DataFrame
        feature_cols : list[str]
        n_clusters : int
        is_train : bool
            ``True`` → fit + transform; ``False`` → transform only.

        Returns
        -------
        pd.DataFrame
        """
        subset = df[feature_cols].astype(float).copy()
        # Fill any residual NaN with column median (train values used at test
        # time through the scaler's transform which expects no NaN).
        subset = subset.fillna(subset.median())

        if is_train:
            # Fit scaler
            self._kmeans_scaler = StandardScaler()
            scaled = self._kmeans_scaler.fit_transform(subset)

            # Fit KMeans
            self._kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=self.seed,
                n_init=10,
                max_iter=300,
            )
            self._kmeans.fit(scaled)

            # Persist
            joblib.dump(
                self._kmeans_scaler,
                os.path.join(self.model_dir, "kmeans_scaler.pkl"),
            )
            joblib.dump(
                self._kmeans,
                os.path.join(self.model_dir, "kmeans_model.pkl"),
            )
        else:
            # Load fitted objects when not in training mode
            if self._kmeans_scaler is None:
                self._kmeans_scaler = joblib.load(
                    os.path.join(self.model_dir, "kmeans_scaler.pkl")
                )
            if self._kmeans is None:
                self._kmeans = joblib.load(
                    os.path.join(self.model_dir, "kmeans_model.pkl")
                )
            scaled = self._kmeans_scaler.transform(subset)

        # Cluster labels
        df["cluster_label"] = self._kmeans.predict(scaled)

        # Distances to each centroid
        distances = self._kmeans.transform(scaled)  # shape (n, n_clusters)
        for k in range(n_clusters):
            df[f"cluster_dist_{k}"] = distances[:, k]

        # Distance to the assigned centroid (min distance)
        df["cluster_dist_min"] = distances.min(axis=1)

        return df

    # ------------------------------------------------------------------
    # 5. Isolation Forest anomaly scores
    # ------------------------------------------------------------------
    def compute_anomaly_scores(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        *,
        is_train: bool = True,
    ) -> pd.DataFrame:
        """Compute Isolation Forest anomaly scores.

        Scores are the ``decision_function`` output (lower = more anomalous).
        A binary flag ``is_anomaly`` is also added based on the model's
        ``predict`` output.

        Parameters
        ----------
        df : pd.DataFrame
        feature_cols : list[str]
        is_train : bool

        Returns
        -------
        pd.DataFrame
        """
        subset = df[feature_cols].astype(float).copy()
        subset = subset.fillna(subset.median())

        if is_train:
            self._iso_scaler = StandardScaler()
            scaled = self._iso_scaler.fit_transform(subset)

            self._iso_forest = IsolationForest(
                n_estimators=200,
                contamination=0.1,
                random_state=self.seed,
                n_jobs=-1,
            )
            self._iso_forest.fit(scaled)

            # Persist
            joblib.dump(
                self._iso_scaler,
                os.path.join(self.model_dir, "iso_scaler.pkl"),
            )
            joblib.dump(
                self._iso_forest,
                os.path.join(self.model_dir, "iso_forest.pkl"),
            )
        else:
            if self._iso_scaler is None:
                self._iso_scaler = joblib.load(
                    os.path.join(self.model_dir, "iso_scaler.pkl")
                )
            if self._iso_forest is None:
                self._iso_forest = joblib.load(
                    os.path.join(self.model_dir, "iso_forest.pkl")
                )
            scaled = self._iso_scaler.transform(subset)

        df["anomaly_score"] = self._iso_forest.decision_function(scaled)
        df["is_anomaly"] = (self._iso_forest.predict(scaled) == -1).astype(int)

        return df

    # ------------------------------------------------------------------
    # 6. PCA features
    # ------------------------------------------------------------------
    def compute_pca_features(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        n_components: int = 5,
        *,
        is_train: bool = True,
    ) -> pd.DataFrame:
        """Add the first *n_components* PCA projections as new features.

        Parameters
        ----------
        df : pd.DataFrame
        feature_cols : list[str]
        n_components : int
        is_train : bool

        Returns
        -------
        pd.DataFrame
        """
        subset = df[feature_cols].astype(float).copy()
        subset = subset.fillna(subset.median())

        if is_train:
            self._pca_scaler = StandardScaler()
            scaled = self._pca_scaler.fit_transform(subset)

            self._pca = PCA(
                n_components=n_components,
                random_state=self.seed,
            )
            self._pca.fit(scaled)

            # Persist
            joblib.dump(
                self._pca_scaler,
                os.path.join(self.model_dir, "pca_scaler.pkl"),
            )
            joblib.dump(
                self._pca,
                os.path.join(self.model_dir, "pca_model.pkl"),
            )
        else:
            if self._pca_scaler is None:
                self._pca_scaler = joblib.load(
                    os.path.join(self.model_dir, "pca_scaler.pkl")
                )
            if self._pca is None:
                self._pca = joblib.load(
                    os.path.join(self.model_dir, "pca_model.pkl")
                )
            scaled = self._pca_scaler.transform(subset)

        components = self._pca.transform(scaled)
        for i in range(n_components):
            df[f"pca_{i+1}"] = components[:, i]

        return df

    # ------------------------------------------------------------------
    # 7. Full pipeline
    # ------------------------------------------------------------------
    def apply_feature_engineering(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None,
        top_features: Optional[List[str]] = None,
        n_clusters: int = 5,
        n_pca_components: int = 5,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Apply the complete feature engineering pipeline.

        The pipeline is:
        1. Statistical features (row-wise)
        2. Stage aggregates (manufacturing process)
        3. Interaction features (top important pairs)
        4. KMeans clustering features
        5. Isolation Forest anomaly scores
        6. PCA components

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data (must contain *feature_cols* and optionally TARGET).
        test_df : pd.DataFrame
            Test data (must contain *feature_cols*).
        feature_cols : list[str] | None
            Raw feature columns.  Defaults to ``X1`` … ``X49``.
        top_features : list[str] | None
            Features ordered by importance for interaction engineering.
            If ``None`` a sensible default is used.
        n_clusters : int
            Number of KMeans clusters.
        n_pca_components : int
            Number of PCA components to retain.

        Returns
        -------
        (train_df, test_df) : tuple[pd.DataFrame, pd.DataFrame]
            Enhanced copies with all engineered features appended.
        """
        if feature_cols is None:
            feature_cols = FEATURE_COLS
        if top_features is None:
            # Default: use the first five raw features as a fallback
            # (the caller should supply actual importance-ranked features)
            top_features = feature_cols[:5]
            warnings.warn(
                "top_features not provided – using first 5 raw features as "
                "placeholder for interaction engineering.",
                UserWarning,
                stacklevel=2,
            )

        # Work on copies to avoid mutating the caller's data
        train_df = train_df.copy()
        test_df = test_df.copy()

        # 1. Statistical features ----------------------------------------
        print("[FE] Computing statistical features …")
        train_df = self.compute_statistical_features(train_df, feature_cols)
        test_df = self.compute_statistical_features(test_df, feature_cols)

        # 2. Stage aggregates --------------------------------------------
        print("[FE] Computing stage aggregates …")
        train_df = self.compute_stage_aggregates(train_df)
        test_df = self.compute_stage_aggregates(test_df)

        # 3. Interaction features ----------------------------------------
        print("[FE] Computing interaction features …")
        train_df = self.compute_interaction_features(train_df, top_features)
        test_df = self.compute_interaction_features(test_df, top_features)

        # 4. KMeans clustering -------------------------------------------
        print("[FE] Computing clustering features …")
        train_df = self.compute_clustering_features(
            train_df, feature_cols, n_clusters=n_clusters, is_train=True
        )
        test_df = self.compute_clustering_features(
            test_df, feature_cols, n_clusters=n_clusters, is_train=False
        )

        # 5. Anomaly scores ----------------------------------------------
        print("[FE] Computing anomaly scores …")
        train_df = self.compute_anomaly_scores(
            train_df, feature_cols, is_train=True
        )
        test_df = self.compute_anomaly_scores(
            test_df, feature_cols, is_train=False
        )

        # 6. PCA features ------------------------------------------------
        print("[FE] Computing PCA features …")
        train_df = self.compute_pca_features(
            train_df, feature_cols, n_components=n_pca_components, is_train=True
        )
        test_df = self.compute_pca_features(
            test_df, feature_cols, n_components=n_pca_components, is_train=False
        )

        n_new = len(train_df.columns) - len(feature_cols) - (
            1 if ID_COL in train_df.columns else 0
        ) - (1 if TARGET_COL in train_df.columns else 0)
        print(f"[FE] Feature engineering complete – {n_new} new features added.")
        print(f"[FE] Train shape: {train_df.shape}  |  Test shape: {test_df.shape}")

        return train_df, test_df


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    DATA_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "TATA Steel dataset",
        "dataset",
    )

    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if os.path.exists(train_path) and os.path.exists(test_path):
        print("Loading data for smoke test …")
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)

        fe = FeatureEngineer()
        train_fe, test_fe = fe.apply_feature_engineering(train, test)

        print("\n--- Train (sample) ---")
        print(train_fe.head())
        print("\n--- Test (sample) ---")
        print(test_fe.head())
    else:
        print(f"Data files not found at {DATA_DIR}. Skipping smoke test.")
