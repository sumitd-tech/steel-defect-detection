"""
inference.py – Inference & Batch Inference Pipeline for Steel Defect Detection
=========================================================================

Provides two main classes:

* **InferencePipeline** – end-to-end prediction on unseen test data:
    load saved models / preprocessors / FE artefacts → transform raw test
    data → generate ensemble predictions → emit a predictions CSV.

* **PseudoLabeler** – semi-supervised pseudo-labeling:
    take a trained model, predict on test data, select high-confidence
    samples and feed them back into the training set.

Usage
-----
    >>> from inference import InferencePipeline
    >>> pipe = InferencePipeline(models_dir="../models/")
    >>> pipe.load_models()
    >>> pipe.load_preprocessor()
    >>> pipe.load_feature_engineer()
    >>> pipe.load_ensemble_config()
    >>> test_df = pd.read_csv("../data/test.csv")
    >>> pipe.generate_predictions(test_df)
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("inference")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EXPECTED_TEST_ROWS: int = 339
PREDICTION_COLUMNS: List[str] = ["CoilID", "Y"]
ID_COLUMN: str = "CoilID"
TARGET_COLUMN: str = "Y"


# ======================================================================== #
#                          InferencePipeline                                #
# ======================================================================== #
class InferencePipeline:
    """End-to-end inference pipeline for steel defect binary classification.

    Orchestrates model loading, preprocessing, feature engineering, ensemble
    prediction and predictions file generation.  Every step is deterministic
    when the same artefacts are loaded.
    """

    def __init__(
        self,
        models_dir: str = "../models/",
        seed: int = SEED,
    ) -> None:
        """Initialise the inference pipeline.

        Parameters
        ----------
        models_dir : str
            Directory that contains saved model artefacts (.joblib / .pkl).
        seed : int
            Random seed for any stochastic operations during inference.
        """
        self.models_dir: Path = Path(models_dir).resolve()
        self.seed: int = seed
        np.random.seed(self.seed)

        # Internal stores – populated by the various ``load_*`` methods.
        self.models: Dict[str, Any] = {}
        self.preprocessor: Dict[str, Any] = {}  # scaler, imputer, etc.
        self.feature_engineer: Dict[str, Any] = {}  # PCA, KMeans, IF, etc.
        self.ensemble_config: Dict[str, Any] = {}  # weights, threshold
        self.feature_columns: Optional[List[str]] = None  # columns expected by models

        logger.info(
            "InferencePipeline initialised  |  models_dir=%s  |  seed=%d",
            self.models_dir,
            self.seed,
        )

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    def load_models(
        self,
        model_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Load serialised models from ``self.models_dir``.

        Parameters
        ----------
        model_names : list[str] or None
            Basenames (without extension) of the models to load.  If *None*,
            every ``.joblib`` / ``.pkl`` file in ``models_dir`` whose name
            starts with ``"model_"`` is loaded.

        Returns
        -------
        dict[str, model]
            Mapping of model-name → deserialised estimator.
        """
        if not self.models_dir.exists():
            raise FileNotFoundError(
                f"Models directory does not exist: {self.models_dir}"
            )

        if model_names is not None:
            # Load specifically requested models
            for name in model_names:
                model_path = self._resolve_model_path(name)
                if model_path is None:
                    logger.warning("Model file not found for '%s' – skipped.", name)
                    continue
                self.models[name] = joblib.load(model_path)
                logger.info("Loaded model '%s' from %s", name, model_path)
        else:
            # Auto-discover all model_* files
            extensions = (".joblib", ".pkl")
            candidates = sorted(
                p
                for p in self.models_dir.iterdir()
                if p.suffix in extensions and p.stem.startswith("model_")
            )
            if not candidates:
                logger.warning(
                    "No model files (model_*.joblib / model_*.pkl) found in %s",
                    self.models_dir,
                )
            for path in candidates:
                name = path.stem  # e.g. "model_lgbm"
                self.models[name] = joblib.load(path)
                logger.info("Loaded model '%s' from %s", name, path)

        logger.info("Total models loaded: %d", len(self.models))
        return self.models

    def _resolve_model_path(self, name: str) -> Optional[Path]:
        """Try to find a model file for *name* in ``models_dir``."""
        for ext in (".joblib", ".pkl"):
            candidate = self.models_dir / f"{name}{ext}"
            if candidate.exists():
                return candidate
            # Also try with model_ prefix
            candidate_prefixed = self.models_dir / f"model_{name}{ext}"
            if candidate_prefixed.exists():
                return candidate_prefixed
        return None

    # ------------------------------------------------------------------ #
    # Preprocessor loading
    # ------------------------------------------------------------------ #
    def load_preprocessor(self) -> Dict[str, Any]:
        """Load saved preprocessing objects (scaler, imputer, etc.).

        Expects a single ``preprocessor.joblib`` (or ``.pkl``) bundle in
        ``models_dir`` **or** individual files named ``scaler.*``,
        ``imputer.*``, ``encoder.*``, etc.

        Returns
        -------
        dict[str, Any]
            Keys are component names (e.g. ``"scaler"``, ``"imputer"``),
            values are the fitted transformer objects.
        """
        bundle_path = self._find_artefact("preprocessor")
        if bundle_path is not None:
            bundle = joblib.load(bundle_path)
            if isinstance(bundle, dict):
                self.preprocessor = bundle
            else:
                # Single transformer saved directly
                self.preprocessor["pipeline"] = bundle
            logger.info("Loaded preprocessor bundle from %s", bundle_path)
        else:
            # Try loading individual components
            for component_name in ("scaler", "imputer", "encoder", "preprocessor_pipeline"):
                comp_path = self._find_artefact(component_name)
                if comp_path is not None:
                    self.preprocessor[component_name] = joblib.load(comp_path)
                    logger.info("Loaded %s from %s", component_name, comp_path)

        if not self.preprocessor:
            logger.warning("No preprocessor artefacts found in %s", self.models_dir)

        # Also attempt to load feature column list
        cols_path = self._find_artefact("feature_columns")
        if cols_path is not None:
            self.feature_columns = joblib.load(cols_path)
            logger.info(
                "Loaded feature_columns list (%d features)", len(self.feature_columns)
            )

        return self.preprocessor

    # ------------------------------------------------------------------ #
    # Feature-engineering loader
    # ------------------------------------------------------------------ #
    def load_feature_engineer(self) -> Dict[str, Any]:
        """Load saved feature-engineering objects (PCA, KMeans, IsolationForest, etc.).

        Expects a ``feature_engineer.joblib`` bundle or individual files.

        Returns
        -------
        dict[str, Any]
        """
        bundle_path = self._find_artefact("feature_engineer")
        if bundle_path is not None:
            bundle = joblib.load(bundle_path)
            if isinstance(bundle, dict):
                self.feature_engineer = bundle
            else:
                self.feature_engineer["pipeline"] = bundle
            logger.info("Loaded feature_engineer bundle from %s", bundle_path)
        else:
            for comp_name in (
                "pca",
                "kmeans",
                "isolation_forest",
                "poly_features",
                "feature_selector",
                "fe_pipeline",
            ):
                comp_path = self._find_artefact(comp_name)
                if comp_path is not None:
                    self.feature_engineer[comp_name] = joblib.load(comp_path)
                    logger.info("Loaded %s from %s", comp_name, comp_path)

        if not self.feature_engineer:
            logger.warning(
                "No feature-engineering artefacts found in %s", self.models_dir
            )

        return self.feature_engineer

    # ------------------------------------------------------------------ #
    # Ensemble config loader
    # ------------------------------------------------------------------ #
    def load_ensemble_config(self) -> Dict[str, Any]:
        """Load ensemble weights and classification threshold.

        Expected file: ``ensemble_config.joblib`` containing a dict like::

            {
                "weights": {"model_lgbm": 0.4, "model_xgb": 0.35, ...},
                "threshold": 0.35,
                "method": "weighted_average",      # optional
            }

        Returns
        -------
        dict[str, Any]
        """
        cfg_path = self._find_artefact("ensemble_config")
        if cfg_path is not None:
            self.ensemble_config = joblib.load(cfg_path)
            logger.info("Loaded ensemble config from %s", cfg_path)
            logger.info(
                "  Threshold : %.4f",
                self.ensemble_config.get("threshold", 0.5),
            )
            logger.info(
                "  Weights   : %s",
                self.ensemble_config.get("weights", "equal"),
            )
        else:
            # Defaults – equal weight, 0.5 threshold (conservative)
            self.ensemble_config = {
                "weights": {},
                "threshold": 0.5,
                "method": "weighted_average",
            }
            logger.warning(
                "No ensemble_config found – using defaults (equal weights, "
                "threshold=0.5)."
            )

        return self.ensemble_config

    # ------------------------------------------------------------------ #
    # Test-data preprocessing
    # ------------------------------------------------------------------ #
    def preprocess_test_data(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Apply saved preprocessing transforms to raw test data.

        Steps applied (in order):
        1. Drop CoilID (kept separately).
        2. Handle missing values via fitted imputer.
        3. Scale features via fitted scaler.
        4. Any additional transforms stored in the preprocessor bundle.

        Parameters
        ----------
        test_df : pd.DataFrame
            Raw test dataframe (339 rows × 50 cols incl. CoilID).

        Returns
        -------
        pd.DataFrame
            Preprocessed feature matrix (339 rows).
        """
        logger.info("Preprocessing test data  |  shape=%s", test_df.shape)
        df = test_df.copy()

        # ---- Separate identifier -------------------------------------------
        if ID_COLUMN in df.columns:
            df = df.drop(columns=[ID_COLUMN])

        # ---- Drop target if accidentally present ----------------------------
        if TARGET_COLUMN in df.columns:
            df = df.drop(columns=[TARGET_COLUMN])

        # ---- Full pipeline (if saved as a single object) --------------------
        if "pipeline" in self.preprocessor:
            transformed = self.preprocessor["pipeline"].transform(df)
            if isinstance(transformed, np.ndarray):
                cols = self.feature_columns if self.feature_columns else df.columns
                df = pd.DataFrame(transformed, columns=cols, index=df.index)
            else:
                df = pd.DataFrame(transformed, columns=df.columns, index=df.index)
            logger.info("Applied preprocessor pipeline  |  shape=%s", df.shape)
            return df

        if "preprocessor_pipeline" in self.preprocessor:
            transformed = self.preprocessor["preprocessor_pipeline"].transform(df)
            if isinstance(transformed, np.ndarray):
                cols = self.feature_columns if self.feature_columns else df.columns
                df = pd.DataFrame(transformed, columns=cols, index=df.index)
            else:
                df = pd.DataFrame(transformed, columns=df.columns, index=df.index)
            logger.info("Applied preprocessor_pipeline  |  shape=%s", df.shape)
            return df

        # ---- Step-by-step ---------------------------------------------------
        # 1. Imputation (handles NaN in X15, X42, X47)
        if "imputer" in self.preprocessor:
            imputer = self.preprocessor["imputer"]
            imputed_vals = imputer.transform(df)
            df = pd.DataFrame(imputed_vals, columns=df.columns, index=df.index)
            logger.info("Imputed missing values.")

        # 2. Scaling
        if "scaler" in self.preprocessor:
            scaler = self.preprocessor["scaler"]
            scaled_vals = scaler.transform(df)
            df = pd.DataFrame(scaled_vals, columns=df.columns, index=df.index)
            logger.info("Scaled features.")

        # 3. Encoding (if any categorical encoding exists)
        if "encoder" in self.preprocessor:
            encoder = self.preprocessor["encoder"]
            df = pd.DataFrame(
                encoder.transform(df), columns=df.columns, index=df.index
            )
            logger.info("Applied encoder.")

        logger.info("Preprocessing complete  |  shape=%s", df.shape)
        return df

    # ------------------------------------------------------------------ #
    # Test-data feature engineering
    # ------------------------------------------------------------------ #
    def engineer_test_features(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Apply saved feature-engineering transforms to preprocessed test data.

        Parameters
        ----------
        test_df : pd.DataFrame
            **Already preprocessed** test feature matrix.

        Returns
        -------
        pd.DataFrame
            Feature-engineered test matrix.
        """
        logger.info("Engineering test features  |  shape=%s", test_df.shape)
        df = test_df.copy()

        # ---- Full FE pipeline -----------------------------------------------
        if "pipeline" in self.feature_engineer:
            transformed = self.feature_engineer["pipeline"].transform(df)
            if isinstance(transformed, np.ndarray):
                cols = (
                    self.feature_columns
                    if self.feature_columns and len(self.feature_columns) == transformed.shape[1]
                    else [f"feat_{i}" for i in range(transformed.shape[1])]
                )
                df = pd.DataFrame(transformed, columns=cols, index=df.index)
            else:
                df = pd.DataFrame(transformed, index=df.index)
            logger.info("Applied FE pipeline  |  shape=%s", df.shape)
            return df

        if "fe_pipeline" in self.feature_engineer:
            transformed = self.feature_engineer["fe_pipeline"].transform(df)
            if isinstance(transformed, np.ndarray):
                cols = [f"feat_{i}" for i in range(transformed.shape[1])]
                df = pd.DataFrame(transformed, columns=cols, index=df.index)
            else:
                df = pd.DataFrame(transformed, index=df.index)
            logger.info("Applied fe_pipeline  |  shape=%s", df.shape)
            return df

        # ---- Step-by-step components ----------------------------------------
        # Polynomial features
        if "poly_features" in self.feature_engineer:
            poly = self.feature_engineer["poly_features"]
            poly_vals = poly.transform(df)
            poly_cols = (
                poly.get_feature_names_out(df.columns)
                if hasattr(poly, "get_feature_names_out")
                else [f"poly_{i}" for i in range(poly_vals.shape[1])]
            )
            df = pd.DataFrame(poly_vals, columns=poly_cols, index=df.index)
            logger.info("Applied polynomial features  |  shape=%s", df.shape)

        # PCA components (appended as new features)
        if "pca" in self.feature_engineer:
            pca = self.feature_engineer["pca"]
            pca_components = pca.transform(df)
            n_pca = pca_components.shape[1]
            pca_cols = [f"PCA_{i+1}" for i in range(n_pca)]
            pca_df = pd.DataFrame(pca_components, columns=pca_cols, index=df.index)
            df = pd.concat([df, pca_df], axis=1)
            logger.info("Appended %d PCA components  |  shape=%s", n_pca, df.shape)

        # KMeans cluster assignment (appended as new feature)
        if "kmeans" in self.feature_engineer:
            kmeans = self.feature_engineer["kmeans"]
            cluster_labels = kmeans.predict(df.iloc[:, : kmeans.n_features_in_])
            df["cluster"] = cluster_labels
            logger.info("Appended KMeans cluster labels  |  shape=%s", df.shape)

        # Isolation Forest anomaly score (appended as new feature)
        if "isolation_forest" in self.feature_engineer:
            iso_forest = self.feature_engineer["isolation_forest"]
            anomaly_scores = iso_forest.decision_function(
                df.iloc[:, : iso_forest.n_features_in_]
            )
            df["anomaly_score"] = anomaly_scores
            logger.info("Appended anomaly scores  |  shape=%s", df.shape)

        # Feature selection (must be last)
        if "feature_selector" in self.feature_engineer:
            selector = self.feature_engineer["feature_selector"]
            selected = selector.transform(df)
            if hasattr(selector, "get_feature_names_out"):
                sel_cols = selector.get_feature_names_out(df.columns)
            else:
                mask = selector.get_support()
                sel_cols = df.columns[mask]
            df = pd.DataFrame(selected, columns=sel_cols, index=df.index)
            logger.info("Applied feature selection  |  shape=%s", df.shape)

        logger.info("Feature engineering complete  |  shape=%s", df.shape)
        return df

    # ------------------------------------------------------------------ #
    # Single-model prediction
    # ------------------------------------------------------------------ #
    def predict_single_model(
        self,
        model: Any,
        X_test: pd.DataFrame,
        model_name: str = "unnamed",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Obtain predicted probabilities and hard labels from a single model.

        Parameters
        ----------
        model : estimator
            Fitted scikit-learn / xgboost / lightgbm estimator.
        X_test : pd.DataFrame
            Feature matrix for the test set.
        model_name : str
            Human-readable model identifier (for logging).

        Returns
        -------
        (probabilities, predictions) : tuple[np.ndarray, np.ndarray]
            * probabilities – P(Y=1) for each row.
            * predictions – hard 0/1 labels (using ensemble threshold).
        """
        threshold = self.ensemble_config.get("threshold", 0.5)

        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            # SVMs, etc.  Normalise to [0, 1] via sigmoid.
            raw = model.decision_function(X_test)
            probas = 1.0 / (1.0 + np.exp(-raw))
        else:
            # Fall back to hard predictions
            probas = model.predict(X_test).astype(float)

        preds = (probas >= threshold).astype(int)

        logger.info(
            "Model %-25s  |  threshold=%.4f  |  positive_rate=%.3f",
            model_name,
            threshold,
            preds.mean(),
        )
        return probas, preds

    # ------------------------------------------------------------------ #
    # Ensemble prediction
    # ------------------------------------------------------------------ #
    def predict_ensemble(
        self,
        X_test: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate ensemble predictions using saved config (weights + threshold).

        The ensemble method is determined by ``self.ensemble_config["method"]``:
        * ``"weighted_average"`` – weighted average of predicted probabilities.
        * ``"voting"`` – majority / weighted majority voting on hard labels.
        * ``"stacking"`` – a meta-learner stored in ``ensemble_config["meta_learner"]``.

        Parameters
        ----------
        X_test : pd.DataFrame
            Feature-engineered test matrix.

        Returns
        -------
        (probabilities, predictions) : tuple[np.ndarray, np.ndarray]
        """
        if not self.models:
            raise RuntimeError("No models loaded. Call load_models() first.")

        method: str = self.ensemble_config.get("method", "weighted_average")
        threshold: float = self.ensemble_config.get("threshold", 0.5)
        weights_cfg: Dict[str, float] = self.ensemble_config.get("weights", {})

        n_samples = len(X_test)
        all_probas: Dict[str, np.ndarray] = {}

        for name, model in self.models.items():
            probas, _ = self.predict_single_model(model, X_test, model_name=name)
            all_probas[name] = probas

        if method == "stacking" and "meta_learner" in self.ensemble_config:
            # Stack base-model probas and predict via meta-learner
            meta_input = np.column_stack(
                [all_probas[n] for n in sorted(all_probas)]
            )
            meta_learner = self.ensemble_config["meta_learner"]
            if hasattr(meta_learner, "predict_proba"):
                ensemble_probas = meta_learner.predict_proba(meta_input)[:, 1]
            else:
                ensemble_probas = meta_learner.predict(meta_input).astype(float)
            logger.info("Stacking meta-learner applied.")

        elif method == "voting":
            # Weighted majority voting on hard predictions
            vote_matrix = np.zeros(n_samples, dtype=float)
            total_weight = 0.0
            for name, probas in all_probas.items():
                w = weights_cfg.get(name, 1.0)
                vote_matrix += (probas >= threshold).astype(float) * w
                total_weight += w
            ensemble_probas = vote_matrix / total_weight
            logger.info("Weighted voting applied  |  total_weight=%.2f", total_weight)

        else:
            # Weighted average of probabilities (default)
            weighted_sum = np.zeros(n_samples, dtype=float)
            total_weight = 0.0
            for name, probas in all_probas.items():
                w = weights_cfg.get(name, 1.0)
                weighted_sum += probas * w
                total_weight += w
            ensemble_probas = weighted_sum / total_weight
            logger.info(
                "Weighted-average ensemble  |  total_weight=%.2f", total_weight
            )

        ensemble_preds = (ensemble_probas >= threshold).astype(int)

        logger.info(
            "Ensemble result  |  method=%s  |  threshold=%.4f  |  "
            "positive_rate=%.3f  |  n_models=%d",
            method,
            threshold,
            ensemble_preds.mean(),
            len(self.models),
        )
        return ensemble_probas, ensemble_preds

    # ------------------------------------------------------------------ #
    # Predictions generation
    # ------------------------------------------------------------------ #
    def generate_predictions(
        self,
        test_df: pd.DataFrame,
        output_path: str = "../predictions/predictions.csv",
    ) -> pd.DataFrame:
        """Full inference pipeline: preprocess → FE → predict → write CSV.

        Parameters
        ----------
        test_df : pd.DataFrame
            Raw test dataframe as read from ``test.csv``.
        output_path : str
            Where to save the predictions CSV.

        Returns
        -------
        pd.DataFrame
            The predictions dataframe (CoilID, Y).
        """
        logger.info("=" * 70)
        logger.info("GENERATING SUBMISSION")
        logger.info("=" * 70)

        # ---- Extract CoilIDs ------------------------------------------------
        if ID_COLUMN not in test_df.columns:
            raise ValueError(
                f"Test dataframe must contain '{ID_COLUMN}' column."
            )
        coil_ids = test_df[ID_COLUMN].values.copy()

        # ---- Preprocess -----------------------------------------------------
        X_test = self.preprocess_test_data(test_df)

        # ---- Feature engineering --------------------------------------------
        if self.feature_engineer:
            X_test = self.engineer_test_features(X_test)

        # ---- Align columns with training feature set ------------------------
        if self.feature_columns is not None:
            missing_cols = set(self.feature_columns) - set(X_test.columns)
            extra_cols = set(X_test.columns) - set(self.feature_columns)
            if missing_cols:
                logger.warning(
                    "Missing %d columns in test – adding zeros: %s",
                    len(missing_cols),
                    sorted(missing_cols)[:10],
                )
                for col in missing_cols:
                    X_test[col] = 0.0
            if extra_cols:
                logger.warning(
                    "Dropping %d extra columns in test: %s",
                    len(extra_cols),
                    sorted(extra_cols)[:10],
                )
                X_test = X_test.drop(columns=list(extra_cols))
            # Reorder to match training column order
            X_test = X_test[self.feature_columns]

        # ---- Predict --------------------------------------------------------
        if len(self.models) > 1:
            _, predictions = self.predict_ensemble(X_test)
        elif len(self.models) == 1:
            model_name, model = next(iter(self.models.items()))
            _, predictions = self.predict_single_model(
                model, X_test, model_name=model_name
            )
        else:
            raise RuntimeError("No models loaded. Call load_models() first.")

        # ---- Build predictions -----------------------------------------------
        predictions = pd.DataFrame(
            {
                ID_COLUMN: coil_ids,
                TARGET_COLUMN: predictions.astype(int),
            }
        )

        # ---- Validate -------------------------------------------------------
        self.validate_predictions(predictions, test_df)

        # ---- Save -----------------------------------------------------------
        out_path = Path(output_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(out_path, index=False)
        logger.info("Predictions saved to %s", out_path)
        logger.info(
            "Predictions shape: %s  |  Y distribution: %s",
            predictions.shape,
            predictions[TARGET_COLUMN].value_counts().to_dict(),
        )
        logger.info("=" * 70)

        return predictions

    # ------------------------------------------------------------------ #
    # Predictions validation
    # ------------------------------------------------------------------ #
    @staticmethod
    def validate_predictions(
        predictions_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> bool:
        """Validate that predictions is correctly formatted.

        Checks:
        1. Exactly the expected number of rows (339).
        2. Columns are [CoilID, Y].
        3. Y values are integers in {0, 1}.
        4. CoilIDs match those in the test set.
        5. No duplicate CoilIDs.
        6. No NaN values.

        Parameters
        ----------
        predictions_df : pd.DataFrame
        test_df : pd.DataFrame

        Returns
        -------
        bool
            ``True`` if all checks pass.

        Raises
        ------
        ValueError
            If any validation check fails.
        """
        errors: List[str] = []

        # 1. Row count
        n_rows = len(predictions_df)
        expected = EXPECTED_TEST_ROWS
        if n_rows != expected:
            errors.append(
                f"Row count mismatch: got {n_rows}, expected {expected}."
            )

        # 2. Column names
        if list(predictions_df.columns) != PREDICTION_COLUMNS:
            errors.append(
                f"Column mismatch: got {list(predictions_df.columns)}, "
                f"expected {PREDICTION_COLUMNS}."
            )

        # 3. Y values are 0 or 1
        if TARGET_COLUMN in predictions_df.columns:
            unique_y = set(predictions_df[TARGET_COLUMN].unique())
            if not unique_y.issubset({0, 1}):
                errors.append(
                    f"Y contains invalid values: {unique_y - {0, 1}}."
                )
            if predictions_df[TARGET_COLUMN].dtype not in (
                np.int32,
                np.int64,
                int,
            ):
                errors.append(
                    f"Y dtype should be int, got {predictions_df[TARGET_COLUMN].dtype}."
                )

        # 4. CoilID match
        if ID_COLUMN in predictions_df.columns and ID_COLUMN in test_df.columns:
            sub_ids = set(predictions_df[ID_COLUMN])
            test_ids = set(test_df[ID_COLUMN])
            if sub_ids != test_ids:
                missing = test_ids - sub_ids
                extra = sub_ids - test_ids
                if missing:
                    errors.append(f"Missing CoilIDs: {sorted(missing)[:10]}...")
                if extra:
                    errors.append(f"Extra CoilIDs: {sorted(extra)[:10]}...")

        # 5. Duplicates
        if ID_COLUMN in predictions_df.columns:
            n_dup = predictions_df[ID_COLUMN].duplicated().sum()
            if n_dup > 0:
                errors.append(f"Found {n_dup} duplicate CoilID(s).")

        # 6. NaN
        if predictions_df.isna().any().any():
            nan_cols = predictions_df.columns[predictions_df.isna().any()].tolist()
            errors.append(f"NaN values found in columns: {nan_cols}.")

        if errors:
            for e in errors:
                logger.error("VALIDATION FAIL: %s", e)
            raise ValueError(
                "Predictions validation failed:\n" + "\n".join(f"  • {e}" for e in errors)
            )

        logger.info("✓ Predictions validation passed (all checks OK).")
        return True

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #
    def _find_artefact(self, name: str) -> Optional[Path]:
        """Search ``models_dir`` for an artefact file by base name."""
        for ext in (".joblib", ".pkl"):
            candidate = self.models_dir / f"{name}{ext}"
            if candidate.exists():
                return candidate
        return None


# ======================================================================== #
#                            PseudoLabeler                                 #
# ======================================================================== #
class PseudoLabeler:
    """Semi-supervised pseudo-labeling for steel defect detection.

    High-confidence predictions on the test set are treated as additional
    training samples to improve model generalisation – especially helpful
    when labelled data is scarce (1 352 training rows).
    """

    def __init__(
        self,
        confidence_threshold: float = 0.95,
        seed: int = SEED,
    ) -> None:
        """
        Parameters
        ----------
        confidence_threshold : float
            Minimum predicted probability (for either class) to accept a
            pseudo-label.  A value of 0.95 means only samples where the model
            predicts P(Y=1) ≥ 0.95 or P(Y=0) ≥ 0.95 will be used.
        seed : int
            Random seed for reproducibility.
        """
        if not 0.5 < confidence_threshold <= 1.0:
            raise ValueError(
                "confidence_threshold must be in (0.5, 1.0], "
                f"got {confidence_threshold}."
            )
        self.confidence_threshold: float = confidence_threshold
        self.seed: int = seed
        np.random.seed(self.seed)

        logger.info(
            "PseudoLabeler initialised  |  confidence_threshold=%.3f  |  seed=%d",
            self.confidence_threshold,
            self.seed,
        )

    # ------------------------------------------------------------------ #
    # Generate pseudo labels
    # ------------------------------------------------------------------ #
    def generate_pseudo_labels(
        self,
        model: Any,
        X_test: pd.DataFrame,
        test_ids: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict on test data and select high-confidence pseudo-labels.

        Parameters
        ----------
        model : estimator
            A fitted classifier with ``predict_proba``.
        X_test : pd.DataFrame
            Feature matrix for the test set.
        test_ids : np.ndarray
            CoilIDs corresponding to each row of ``X_test``.

        Returns
        -------
        (pseudo_labels, pseudo_mask, probas) :
            * pseudo_labels – integer 0/1 labels for *all* test rows
              (only the high-confidence ones should actually be used).
            * pseudo_mask – boolean array; True for rows above the
              confidence threshold.
            * probas – raw P(Y=1) for every test row.
        """
        if not hasattr(model, "predict_proba"):
            raise TypeError(
                "Model must have `predict_proba` for pseudo-labeling. "
                f"Got: {type(model).__name__}"
            )

        probas = model.predict_proba(X_test)[:, 1]
        pseudo_labels = (probas >= 0.5).astype(int)

        # Confidence = max(P(Y=1), P(Y=0)) for each sample
        confidence = np.maximum(probas, 1.0 - probas)
        pseudo_mask = confidence >= self.confidence_threshold

        n_selected = pseudo_mask.sum()
        n_pos = (pseudo_labels[pseudo_mask] == 1).sum() if n_selected > 0 else 0
        n_neg = n_selected - n_pos

        logger.info(
            "Pseudo-labeling  |  threshold=%.3f  |  selected=%d/%d  "
            "(%.1f%%)  |  pos=%d  neg=%d",
            self.confidence_threshold,
            n_selected,
            len(X_test),
            100.0 * n_selected / max(len(X_test), 1),
            n_pos,
            n_neg,
        )

        return pseudo_labels, pseudo_mask, probas

    # ------------------------------------------------------------------ #
    # Augment training data
    # ------------------------------------------------------------------ #
    @staticmethod
    def augment_training_data(
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        pseudo_labels: np.ndarray,
        pseudo_ids: np.ndarray,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Combine original training data with pseudo-labelled test samples.

        Parameters
        ----------
        X_train : pd.DataFrame
            Original training feature matrix.
        y_train : np.ndarray
            Original training labels.
        X_test : pd.DataFrame
            Feature matrix for pseudo-labelled test rows (already filtered
            to high-confidence only).
        pseudo_labels : np.ndarray
            Pseudo-labels for the selected test rows.
        pseudo_ids : np.ndarray
            CoilIDs of the selected rows (for logging / traceability).

        Returns
        -------
        (X_augmented, y_augmented) : tuple[pd.DataFrame, np.ndarray]
        """
        if len(X_test) == 0:
            logger.warning("No pseudo-labelled samples to augment – returning original data.")
            return X_train.copy(), y_train.copy()

        # Ensure columns match
        if set(X_test.columns) != set(X_train.columns):
            logger.warning(
                "Column mismatch between X_train and pseudo X_test – "
                "aligning to X_train columns."
            )
            common = [c for c in X_train.columns if c in X_test.columns]
            X_test = X_test[common]
            X_train = X_train[common]

        X_augmented = pd.concat([X_train, X_test], axis=0, ignore_index=True)
        y_augmented = np.concatenate([y_train, pseudo_labels])

        logger.info(
            "Augmented training set  |  original=%d  |  pseudo=%d  |  "
            "total=%d  |  pseudo_ids=%s...",
            len(X_train),
            len(X_test),
            len(X_augmented),
            pseudo_ids[:5].tolist() if len(pseudo_ids) >= 5 else pseudo_ids.tolist(),
        )
        return X_augmented, y_augmented

    # ------------------------------------------------------------------ #
    # Full pseudo-label cycle
    # ------------------------------------------------------------------ #
    def pseudo_label_pipeline(
        self,
        model: Any,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_test: pd.DataFrame,
        test_ids: np.ndarray,
    ) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
        """Complete pseudo-labeling cycle: predict → filter → augment.

        Parameters
        ----------
        model : estimator
            Fitted model used to generate pseudo-labels.
        X_train : pd.DataFrame
            Original training feature matrix.
        y_train : np.ndarray
            Original training labels.
        X_test : pd.DataFrame
            Feature-engineered test matrix.
        test_ids : np.ndarray
            CoilIDs for test rows.

        Returns
        -------
        (X_augmented, y_augmented, info) : tuple
            * X_augmented, y_augmented – combined datasets.
            * info – dict with pseudo-labeling statistics::

                {
                    "n_total_test": int,
                    "n_selected": int,
                    "n_positive": int,
                    "n_negative": int,
                    "selected_ids": np.ndarray,
                    "threshold": float,
                }
        """
        logger.info("-" * 60)
        logger.info("PSEUDO-LABELING PIPELINE START")
        logger.info("-" * 60)

        # Step 1 – Generate pseudo labels
        pseudo_labels, pseudo_mask, probas = self.generate_pseudo_labels(
            model, X_test, test_ids
        )

        # Step 2 – Filter high-confidence samples
        X_pseudo = X_test[pseudo_mask].copy()
        y_pseudo = pseudo_labels[pseudo_mask]
        ids_pseudo = test_ids[pseudo_mask]

        n_pos = int((y_pseudo == 1).sum())
        n_neg = int((y_pseudo == 0).sum())

        # Step 3 – Augment
        X_augmented, y_augmented = self.augment_training_data(
            X_train, y_train, X_pseudo, y_pseudo, ids_pseudo
        )

        info: Dict[str, Any] = {
            "n_total_test": len(X_test),
            "n_selected": int(pseudo_mask.sum()),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "selected_ids": ids_pseudo,
            "threshold": self.confidence_threshold,
            "probas": probas,
        }

        logger.info(
            "PSEUDO-LABELING PIPELINE DONE  |  augmented_size=%d  |  "
            "new_positive=%d  new_negative=%d",
            len(X_augmented),
            n_pos,
            n_neg,
        )
        logger.info("-" * 60)

        return X_augmented, y_augmented, info


# ======================================================================== #
#                          CLI / Quick-run Entry Point                      #
# ======================================================================== #
def main() -> None:
    """Quick-run entry point for generating a predictions from the command line.

    Usage::

        python inference.py --test_path ../data/test.csv --models_dir ../models/ \
                            --output ../predictions/predictions.csv
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Steel Defect Detection – Inference Pipeline"
    )
    parser.add_argument(
        "--test_path",
        type=str,
        default="../data/test.csv",
        help="Path to the raw test CSV (default: ../data/test.csv)",
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="../models/",
        help="Directory containing saved model artefacts (default: ../models/)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../predictions/predictions.csv",
        help="Path for the output predictions CSV (default: ../predictions/predictions.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed (default: {SEED})",
    )
    args = parser.parse_args()

    # --- Load test data ------------------------------------------------------
    test_path = Path(args.test_path).resolve()
    if not test_path.exists():
        logger.error("Test file not found: %s", test_path)
        sys.exit(1)

    logger.info("Reading test data from %s", test_path)
    test_df = pd.read_csv(test_path)
    logger.info("Test data loaded  |  shape=%s", test_df.shape)

    # --- Run pipeline --------------------------------------------------------
    pipe = InferencePipeline(models_dir=args.models_dir, seed=args.seed)
    pipe.load_models()
    pipe.load_preprocessor()
    pipe.load_feature_engineer()
    pipe.load_ensemble_config()

    predictions = pipe.generate_predictions(test_df, output_path=args.output)

    logger.info("Done. Predictions preview:")
    logger.info("\n%s", predictions.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
