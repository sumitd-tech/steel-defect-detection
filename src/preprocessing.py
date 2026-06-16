"""
preprocessing.py - Data Preprocessing Module for Steel Defect Detection Pipeline
=================================================================================

This module provides the `DataPreprocessor` class that handles all data
preprocessing steps for the binary classification pipeline (Defect vs No Defect).

Key design principles:
  - ALL transformers are fitted on the training set ONLY, then applied to both
    train and test sets to prevent data leakage.
  - Fitted transformers are persisted via joblib for reproducible inference.
  - Every method is idempotent and logs its actions for traceability.

Author : Steel Defect Detection Team
Date   : 2026-05-23
"""

from __future__ import annotations

import os
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler, PowerTransformer

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
SEED: int = 42
ID_COL: str = "CoilID"
TARGET_COL: str = "Y"
FEATURE_COLS: List[str] = [f"X{i}" for i in range(1, 50)]  # X1 … X49

# Default paths (relative to *this* file's location: project/src/)
_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR: Path = _THIS_DIR / ".." / ".." / "TATA Steel dataset" / "dataset"
DEFAULT_MODELS_DIR: Path = _THIS_DIR / ".." / "models"

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("preprocessing")


# ──────────────────────────────────────────────────────────────────────────────
# DataPreprocessor
# ──────────────────────────────────────────────────────────────────────────────
class DataPreprocessor:
    """End-to-end preprocessing for the steel defect detection dataset.

    Attributes
    ----------
    seed : int
        Random seed for reproducibility.
    id_col : str
        Name of the identifier column (``CoilID``).
    target_col : str
        Name of the target column (``Y``).
    feature_cols : list[str]
        Ordered list of feature column names ``X1`` … ``X49``.
    models_dir : Path
        Directory where fitted transformers are persisted.
    state : dict
        Dictionary that accumulates fitted transformer artefacts so they can
        be saved / loaded for inference.
    """

    def __init__(
        self,
        data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
        models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
        seed: int = SEED,
    ) -> None:
        self.seed = seed
        self.id_col = ID_COL
        self.target_col = TARGET_COL
        self.feature_cols = FEATURE_COLS.copy()
        self.data_dir = Path(data_dir).resolve()
        self.models_dir = Path(models_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Internal state — stores fitted transformers for persistence
        self.state: Dict[str, object] = {}

        np.random.seed(self.seed)
        logger.info(
            "DataPreprocessor initialised  |  data_dir=%s  |  models_dir=%s  |  seed=%d",
            self.data_dir, self.models_dir, self.seed,
        )

    # ──────────────────────────────────────────────────────────────────────
    # 1. Data Loading
    # ──────────────────────────────────────────────────────────────────────
    def load_data(
        self,
        train_path: Optional[Union[str, Path]] = None,
        test_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load train and test CSVs.

        Blank / whitespace-only cells are treated as ``NaN``.  All feature
        columns are cast to ``float64`` to surface hidden non-numeric entries.

        Parameters
        ----------
        train_path, test_path : path-like, optional
            Override default CSV locations.

        Returns
        -------
        train_df, test_df : pd.DataFrame
        """
        train_path = Path(train_path) if train_path else self.data_dir / "train.csv"
        test_path = Path(test_path) if test_path else self.data_dir / "test.csv"

        logger.info("Loading training data from %s", train_path)
        train_df = pd.read_csv(train_path, na_values=["", " ", "  ", "NA", "N/A", "nan", "NaN"])

        logger.info("Loading test data from %s", test_path)
        test_df = pd.read_csv(test_path, na_values=["", " ", "  ", "NA", "N/A", "nan", "NaN"])

        # Coerce all feature columns to float64 (catches any stray strings)
        for col in self.feature_cols:
            if col in train_df.columns:
                train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
            if col in test_df.columns:
                test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

        logger.info(
            "Loaded  |  train: %s  |  test: %s",
            train_df.shape, test_df.shape,
        )
        return train_df, test_df

    # ──────────────────────────────────────────────────────────────────────
    # 2. Missing-Value Analysis
    # ──────────────────────────────────────────────────────────────────────
    def analyze_missing(self, df: pd.DataFrame, name: str = "DataFrame") -> pd.DataFrame:
        """Report missing values per column.

        Parameters
        ----------
        df : pd.DataFrame
        name : str
            Label used in log messages (e.g. ``"train"`` or ``"test"``).

        Returns
        -------
        pd.DataFrame
            Columns: ``column``, ``missing_count``, ``missing_pct``.
            Only columns with at least one missing value are returned.
        """
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            logger.info("[%s] No missing values detected.", name)
            return pd.DataFrame(columns=["column", "missing_count", "missing_pct"])

        report = pd.DataFrame({
            "column": missing.index,
            "missing_count": missing.values,
            "missing_pct": (missing.values / len(df) * 100).round(2),
        }).sort_values("missing_count", ascending=False).reset_index(drop=True)

        logger.info("[%s] Missing-value report:\n%s", name, report.to_string(index=False))
        return report

    # ──────────────────────────────────────────────────────────────────────
    # 3. Handle Missing Values (Median Imputation fitted on train)
    # ──────────────────────────────────────────────────────────────────────
    def handle_missing(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Impute missing values using **median** fitted on the training set.

        Known columns with missing values: ``X15``, ``X42``, ``X47``.
        The method is robust to additional missingness discovered at runtime.

        Parameters
        ----------
        train_df, test_df : pd.DataFrame

        Returns
        -------
        train_df, test_df : pd.DataFrame  (copies — originals untouched)
        """
        train_df = train_df.copy()
        test_df = test_df.copy()

        # Identify columns with missing values in either split
        feature_cols_present = [c for c in self.feature_cols if c in train_df.columns]
        cols_with_missing = [
            c for c in feature_cols_present
            if train_df[c].isnull().any() or test_df[c].isnull().any()
        ]

        if not cols_with_missing:
            logger.info("No missing feature values to impute.")
            return train_df, test_df

        # Compute medians on training data only
        medians: Dict[str, float] = {}
        for col in cols_with_missing:
            medians[col] = float(train_df[col].median())

        logger.info(
            "Imputing %d columns with train medians: %s",
            len(medians),
            {k: round(v, 4) for k, v in medians.items()},
        )

        # Apply
        for col, med in medians.items():
            train_missing = train_df[col].isnull().sum()
            test_missing = test_df[col].isnull().sum()
            train_df[col].fillna(med, inplace=True)
            if col in test_df.columns:
                test_df[col].fillna(med, inplace=True)
            logger.debug(
                "  %s → median=%.4f  |  train_filled=%d  |  test_filled=%d",
                col, med, train_missing, test_missing,
            )

        # Persist medians for inference
        self.state["impute_medians"] = medians
        return train_df, test_df

    # ──────────────────────────────────────────────────────────────────────
    # 4. Remove Duplicates
    # ──────────────────────────────────────────────────────────────────────
    def remove_duplicates(self, df: pd.DataFrame, name: str = "DataFrame") -> pd.DataFrame:
        """Drop exact duplicate rows (all columns including CoilID).

        Parameters
        ----------
        df : pd.DataFrame
        name : str
            Label for logging.

        Returns
        -------
        pd.DataFrame  (copy with duplicates removed)
        """
        n_before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        n_dropped = n_before - len(df)
        logger.info("[%s] Removed %d duplicate rows (%d → %d).", name, n_dropped, n_before, len(df))
        return df

    # ──────────────────────────────────────────────────────────────────────
    # 5. Outlier Handling
    # ──────────────────────────────────────────────────────────────────────
    def handle_outliers(
        self,
        df: pd.DataFrame,
        features: Optional[List[str]] = None,
        method: str = "iqr",
        iqr_factor: float = 1.5,
        winsor_limits: Tuple[float, float] = (0.01, 0.01),
    ) -> pd.DataFrame:
        """Cap outliers in-place using the chosen method.

        Parameters
        ----------
        df : pd.DataFrame
        features : list[str] | None
            Columns to treat.  Defaults to all numeric feature columns.
        method : ``'iqr'`` | ``'winsorize'``
            * ``'iqr'``       – clip values outside ``[Q1 - k*IQR, Q3 + k*IQR]``
            * ``'winsorize'`` – clip at specified percentiles
        iqr_factor : float
            Multiplier *k* for the IQR method (default ``1.5``).
        winsor_limits : tuple[float, float]
            Lower and upper proportions for Winsorisation.

        Returns
        -------
        pd.DataFrame  (copy)
        """
        df = df.copy()
        if features is None:
            features = [c for c in self.feature_cols if c in df.columns]

        outlier_bounds: Dict[str, Tuple[float, float]] = {}

        for col in features:
            if col not in df.columns:
                continue

            if method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - iqr_factor * iqr
                upper = q3 + iqr_factor * iqr
            elif method == "winsorize":
                lower = df[col].quantile(winsor_limits[0])
                upper = df[col].quantile(1 - winsor_limits[1])
            else:
                raise ValueError(f"Unknown outlier method: {method!r}. Use 'iqr' or 'winsorize'.")

            n_clipped = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = df[col].clip(lower=lower, upper=upper)
            outlier_bounds[col] = (float(lower), float(upper))

            if n_clipped > 0:
                logger.debug("  %s: clipped %d values to [%.4f, %.4f]", col, n_clipped, lower, upper)

        # Save bounds so we can apply same clipping at inference time
        self.state["outlier_bounds"] = outlier_bounds
        total_cols = len([c for c in features if c in df.columns])
        logger.info("Outlier handling (%s) applied to %d features.", method, total_cols)
        return df

    # ──────────────────────────────────────────────────────────────────────
    # 6. Skewness Correction
    # ──────────────────────────────────────────────────────────────────────
    def correct_skewness(
        self,
        df: pd.DataFrame,
        features: Optional[List[str]] = None,
        threshold: float = 1.0,
    ) -> pd.DataFrame:
        """Reduce skewness of highly skewed features using ``log1p``.

        For features where all values are non-negative, ``np.log1p`` is used.
        For features containing negative values, ``np.sign(x) * np.log1p(|x|)``
        (signed log) is applied instead.

        Parameters
        ----------
        df : pd.DataFrame
        features : list[str] | None
            Defaults to all numeric feature columns.
        threshold : float
            Absolute skewness above which correction is applied.

        Returns
        -------
        pd.DataFrame  (copy)
        """
        df = df.copy()
        if features is None:
            features = [c for c in self.feature_cols if c in df.columns]

        transformed_cols: Dict[str, Dict[str, float]] = {}

        for col in features:
            if col not in df.columns:
                continue
            skew_before = float(df[col].skew())
            if abs(skew_before) <= threshold:
                continue

            min_val = df[col].min()
            if min_val >= 0:
                # Standard log1p for non-negative data
                df[col] = np.log1p(df[col])
                transform_type = "log1p"
            else:
                # Signed log transform for data that can be negative
                df[col] = np.sign(df[col]) * np.log1p(np.abs(df[col]))
                transform_type = "signed_log1p"

            skew_after = float(df[col].skew())
            transformed_cols[col] = {
                "skew_before": round(skew_before, 4),
                "skew_after": round(skew_after, 4),
                "transform": transform_type,
            }
            logger.debug(
                "  %s: skew %.4f → %.4f  (%s)", col, skew_before, skew_after, transform_type,
            )

        self.state["skewness_transforms"] = transformed_cols
        logger.info(
            "Skewness correction applied to %d / %d features (threshold=%.2f).",
            len(transformed_cols), len(features), threshold,
        )
        return df

    # ──────────────────────────────────────────────────────────────────────
    # 7. Feature Scaling (fitted on train)
    # ──────────────────────────────────────────────────────────────────────
    def scale_features(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        features: Optional[List[str]] = None,
        method: str = "robust",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Scale features — fitted on ``train_df``, applied to both.

        Parameters
        ----------
        train_df, test_df : pd.DataFrame
        features : list[str] | None
            Defaults to all feature columns present in ``train_df``.
        method : ``'robust'`` | ``'standard'`` | ``'minmax'``

        Returns
        -------
        train_df, test_df : pd.DataFrame  (copies)
        """
        train_df = train_df.copy()
        test_df = test_df.copy()
        if features is None:
            features = [c for c in self.feature_cols if c in train_df.columns]

        scaler_map = {
            "robust": RobustScaler,
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
        }
        if method not in scaler_map:
            raise ValueError(f"Unknown scaling method: {method!r}. Choose from {list(scaler_map)}.")

        scaler = scaler_map[method]()

        # Fit on train
        train_df[features] = scaler.fit_transform(train_df[features])
        # Transform test
        test_df[features] = scaler.transform(test_df[features])

        # Persist
        self.state["scaler"] = scaler
        self.state["scaler_features"] = features
        self.state["scaler_method"] = method

        logger.info(
            "Feature scaling (%s) fitted on train and applied to %d features.",
            method, len(features),
        )
        return train_df, test_df

    # ──────────────────────────────────────────────────────────────────────
    # 8. Near-Zero Variance Filter
    # ──────────────────────────────────────────────────────────────────────
    def variance_filter(
        self,
        df: pd.DataFrame,
        threshold: float = 0.01,
        features: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Remove features whose variance is below ``threshold``.

        Parameters
        ----------
        df : pd.DataFrame
        threshold : float
        features : list[str] | None

        Returns
        -------
        df : pd.DataFrame  (copy with low-variance columns removed)
        dropped_cols : list[str]
        """
        df = df.copy()
        if features is None:
            features = [c for c in self.feature_cols if c in df.columns]

        variances = df[features].var()
        low_var_cols = variances[variances < threshold].index.tolist()

        if low_var_cols:
            df.drop(columns=low_var_cols, inplace=True)
            logger.info(
                "Variance filter (threshold=%.4f): dropped %d columns → %s",
                threshold, len(low_var_cols), low_var_cols,
            )
        else:
            logger.info("Variance filter (threshold=%.4f): no columns dropped.", threshold)

        # Update internal feature list
        self.state["dropped_low_variance"] = low_var_cols
        return df, low_var_cols

    # ──────────────────────────────────────────────────────────────────────
    # 9. Dtype Optimisation
    # ──────────────────────────────────────────────────────────────────────
    def optimize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Downcast numeric columns to the smallest feasible dtype.

        Integer-like features (e.g. ``X11``, ``X34``–``X40``) are cast to the
        smallest ``int`` type; remaining floats are downcast to ``float32``
        where precision loss is negligible.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame  (copy)
        """
        df = df.copy()
        mem_before = df.memory_usage(deep=True).sum() / 1024**2  # MB

        for col in df.select_dtypes(include=["float64", "float32"]).columns:
            col_data = df[col]
            # Check if column is integer-like (no fractional parts)
            if col_data.dropna().apply(lambda x: x == int(x)).all():
                df[col] = pd.to_numeric(df[col], downcast="integer")
            else:
                df[col] = pd.to_numeric(df[col], downcast="float")

        # Downcast any int columns
        for col in df.select_dtypes(include=["int64", "int32"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="integer")

        mem_after = df.memory_usage(deep=True).sum() / 1024**2
        logger.info(
            "Dtype optimisation: %.2f MB → %.2f MB  (saved %.1f%%).",
            mem_before, mem_after, (1 - mem_after / mem_before) * 100 if mem_before > 0 else 0,
        )
        return df

    # ──────────────────────────────────────────────────────────────────────
    # 10. Full Preprocessing Pipeline
    # ──────────────────────────────────────────────────────────────────────
    def get_preprocessing_pipeline(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        *,
        handle_outliers: bool = True,
        outlier_method: str = "iqr",
        correct_skew: bool = True,
        skew_threshold: float = 1.0,
        scale: bool = True,
        scale_method: str = "robust",
        variance_thresh: float = 0.01,
        optimize_mem: bool = False,
        save_state: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Execute the full preprocessing pipeline.

        Ordering
        --------
        1. Analyse missing values (report only)
        2. Handle missing values (median imputation)
        3. Remove duplicates (train only — test rows must be preserved)
        4. Outlier handling (fitted on train, bounds applied to both)
        5. Skewness correction (fitted on train, mapping applied to both)
        6. Variance filter (fitted on train, columns dropped from both)
        7. Feature scaling (fitted on train, applied to both)
        8. Dtype optimisation (optional, independent per df)

        Parameters
        ----------
        train_df, test_df : pd.DataFrame
            Raw dataframes as returned by :meth:`load_data`.
        handle_outliers : bool
        outlier_method : str
        correct_skew : bool
        skew_threshold : float
        scale : bool
        scale_method : str
        variance_thresh : float
        optimize_mem : bool
            Disable by default — scaling produces floats that shouldn't be
            aggressively downcast.
        save_state : bool
            Whether to persist the preprocessor state to disk.

        Returns
        -------
        train_processed, test_processed : pd.DataFrame
        """
        logger.info("=" * 70)
        logger.info("STARTING FULL PREPROCESSING PIPELINE")
        logger.info("=" * 70)

        # ── Step 1: Missing-value report ──────────────────────────────────
        logger.info("Step 1/8: Analysing missing values …")
        self.analyze_missing(train_df, name="train")
        self.analyze_missing(test_df, name="test")

        # ── Step 2: Impute missing values ─────────────────────────────────
        logger.info("Step 2/8: Imputing missing values …")
        train_df, test_df = self.handle_missing(train_df, test_df)

        # ── Step 3: Remove duplicates (train only) ────────────────────────
        logger.info("Step 3/8: Removing duplicate rows …")
        train_df = self.remove_duplicates(train_df, name="train")
        # NOTE: We do NOT remove duplicates from test — every test row needs
        # a prediction.

        # Determine feature columns actually present after loading
        feature_cols = [c for c in self.feature_cols if c in train_df.columns]

        # ── Step 4: Outlier handling ──────────────────────────────────────
        if handle_outliers:
            logger.info("Step 4/8: Handling outliers (%s) …", outlier_method)
            # Fit bounds on train
            train_df = self.handle_outliers(train_df, features=feature_cols, method=outlier_method)
            # Apply the same bounds to test
            if "outlier_bounds" in self.state:
                test_df = test_df.copy()
                for col, (lo, hi) in self.state["outlier_bounds"].items():
                    if col in test_df.columns:
                        test_df[col] = test_df[col].clip(lower=lo, upper=hi)
                logger.info("  Applied train-fitted outlier bounds to test set.")
        else:
            logger.info("Step 4/8: Outlier handling SKIPPED.")

        # ── Step 5: Skewness correction ───────────────────────────────────
        if correct_skew:
            logger.info("Step 5/8: Correcting skewness (threshold=%.2f) …", skew_threshold)
            # Identify skewed columns on train
            train_df = self.correct_skewness(train_df, features=feature_cols, threshold=skew_threshold)
            # Apply the SAME transforms to test
            if "skewness_transforms" in self.state:
                test_df = test_df.copy()
                for col, info in self.state["skewness_transforms"].items():
                    if col not in test_df.columns:
                        continue
                    if info["transform"] == "log1p":
                        test_df[col] = np.log1p(test_df[col])
                    elif info["transform"] == "signed_log1p":
                        test_df[col] = np.sign(test_df[col]) * np.log1p(np.abs(test_df[col]))
                logger.info("  Applied train-fitted skewness transforms to test set.")
        else:
            logger.info("Step 5/8: Skewness correction SKIPPED.")

        # ── Step 6: Variance filter ───────────────────────────────────────
        logger.info("Step 6/8: Applying variance filter (threshold=%.4f) …", variance_thresh)
        train_df, dropped = self.variance_filter(train_df, threshold=variance_thresh, features=feature_cols)
        if dropped:
            test_df = test_df.drop(columns=[c for c in dropped if c in test_df.columns], errors="ignore")
            # Update feature list after dropping
            feature_cols = [c for c in feature_cols if c not in dropped]

        # ── Step 7: Feature scaling ───────────────────────────────────────
        if scale:
            logger.info("Step 7/8: Scaling features (%s) …", scale_method)
            train_df, test_df = self.scale_features(
                train_df, test_df, features=feature_cols, method=scale_method,
            )
        else:
            logger.info("Step 7/8: Feature scaling SKIPPED.")

        # ── Step 8: Dtype optimisation ────────────────────────────────────
        if optimize_mem:
            logger.info("Step 8/8: Optimising dtypes …")
            train_df = self.optimize_dtypes(train_df)
            test_df = self.optimize_dtypes(test_df)
        else:
            logger.info("Step 8/8: Dtype optimisation SKIPPED (post-scaling floats).")

        # ── Persist state ─────────────────────────────────────────────────
        if save_state:
            self.save_state()

        # ── Final summary ─────────────────────────────────────────────────
        logger.info("=" * 70)
        logger.info(
            "PIPELINE COMPLETE  |  train: %s  |  test: %s",
            train_df.shape, test_df.shape,
        )
        logger.info(
            "Features retained: %d  |  Transformers saved: %s",
            len(feature_cols), list(self.state.keys()),
        )
        logger.info("=" * 70)

        return train_df, test_df

    # ──────────────────────────────────────────────────────────────────────
    # Persistence Helpers
    # ──────────────────────────────────────────────────────────────────────
    def save_state(self, filename: str = "preprocessor_state.joblib") -> Path:
        """Persist all fitted transformers / metadata to disk.

        Parameters
        ----------
        filename : str
            File name inside ``self.models_dir``.

        Returns
        -------
        Path to the saved file.
        """
        path = self.models_dir / filename
        joblib.dump(self.state, path)
        logger.info("Preprocessor state saved → %s", path)
        return path

    def load_state(self, filename: str = "preprocessor_state.joblib") -> None:
        """Load a previously saved preprocessor state from disk.

        Parameters
        ----------
        filename : str
        """
        path = self.models_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Preprocessor state not found at {path}")
        self.state = joblib.load(path)
        logger.info("Preprocessor state loaded ← %s  (keys=%s)", path, list(self.state.keys()))

    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply previously fitted transformations to new / inference data.

        The preprocessor state must have been loaded via :meth:`load_state`
        or built during :meth:`get_preprocessing_pipeline`.

        Parameters
        ----------
        df : pd.DataFrame
            Raw data (same schema as test.csv, without the target column).

        Returns
        -------
        pd.DataFrame  (transformed copy)
        """
        df = df.copy()

        # 1. Impute missing values
        if "impute_medians" in self.state:
            for col, med in self.state["impute_medians"].items():
                if col in df.columns:
                    df[col].fillna(med, inplace=True)

        # 2. Clip outliers
        if "outlier_bounds" in self.state:
            for col, (lo, hi) in self.state["outlier_bounds"].items():
                if col in df.columns:
                    df[col] = df[col].clip(lower=lo, upper=hi)

        # 3. Skewness transforms
        if "skewness_transforms" in self.state:
            for col, info in self.state["skewness_transforms"].items():
                if col not in df.columns:
                    continue
                if info["transform"] == "log1p":
                    df[col] = np.log1p(df[col])
                elif info["transform"] == "signed_log1p":
                    df[col] = np.sign(df[col]) * np.log1p(np.abs(df[col]))

        # 4. Drop low-variance columns
        if "dropped_low_variance" in self.state:
            cols_to_drop = [c for c in self.state["dropped_low_variance"] if c in df.columns]
            df.drop(columns=cols_to_drop, inplace=True)

        # 5. Scale
        if "scaler" in self.state and "scaler_features" in self.state:
            scaler = self.state["scaler"]
            feats = [f for f in self.state["scaler_features"] if f in df.columns]
            if feats:
                df[feats] = scaler.transform(df[feats])

        logger.info("Inference transform applied  |  shape=%s", df.shape)
        return df

    # ──────────────────────────────────────────────────────────────────────
    # Utility / Convenience
    # ──────────────────────────────────────────────────────────────────────
    def get_feature_target_split(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Split a dataframe into features ``X`` and target ``y``.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        X : pd.DataFrame
            Feature columns only (``CoilID`` excluded).
        y : pd.Series | None
            Target column if present, else ``None``.
        """
        feature_cols = [c for c in df.columns if c not in (self.id_col, self.target_col)]
        X = df[feature_cols]
        y = df[self.target_col] if self.target_col in df.columns else None
        return X, y

    def __repr__(self) -> str:
        return (
            f"DataPreprocessor(data_dir={self.data_dir!r}, "
            f"models_dir={self.models_dir!r}, seed={self.seed})"
        )


# ──────────────────────────────────────────────────────────────────────────────
# CLI / Quick Smoke Test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("Steel Defect Detection — Preprocessing Smoke Test")
    print("=" * 70)

    preprocessor = DataPreprocessor()

    # Load data
    train_df, test_df = preprocessor.load_data()

    # Run full pipeline
    train_processed, test_processed = preprocessor.get_preprocessing_pipeline(
        train_df,
        test_df,
        handle_outliers=True,
        outlier_method="iqr",
        correct_skew=True,
        skew_threshold=1.0,
        scale=True,
        scale_method="robust",
        variance_thresh=0.01,
        optimize_mem=False,
        save_state=True,
    )

    # Feature / target split
    X_train, y_train = preprocessor.get_feature_target_split(train_processed)
    X_test, _ = preprocessor.get_feature_target_split(test_processed)

    print(f"\nX_train shape : {X_train.shape}")
    print(f"y_train shape : {y_train.shape}")
    print(f"X_test  shape : {X_test.shape}")
    print(f"y_train distribution:\n{y_train.value_counts()}")
    print(f"\nPreprocessor state keys: {list(preprocessor.state.keys())}")
    print("=" * 70)
    print("Smoke test PASSED ✓")
