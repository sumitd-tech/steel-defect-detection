# Technical Documentation - AI-Powered Quality Control System for Steel Manufacturing

This document provides a comprehensive overview of the code architecture, modular design, pipeline workflow, and step-by-step instructions to reproduce the training and inference pipelines.

---

## 📂 Codebase Directory Structure

```
project/
│
├── README.md                      # Business-focused project homepage
├── PROJECT_REPORT.md              # Methodology, experiment logs, and business results
├── TECHNICAL_DOCUMENTATION.md    # Code structure, workflow, and reproducibility details
├── requirements.txt               # Project dependencies
├── LICENSE                        # Open-source license (MIT)
├── .gitignore                     # Git ignore file
│
├── main_script.py                 # Main orchestration pipeline script
├── main.ipynb                     # Interactive walkthrough Jupyter notebook
│
├── src/                           # Modular codebase
│   ├── __init__.py
│   ├── preprocessing.py           # Missing values, winsorization, skewness, scaling
│   ├── feature_engineering.py     # Statistical, stage zoning, KMeans, PCA, IF features
│   ├── train.py                   # STR K-Fold CV training baseline
│   ├── ensemble.py                # Blending, voting, and meta-learner stacking ensembling
│   ├── inference.py               # Deterministic batch inference pipeline & pseudo-labeling
│   └── evaluation.py              # Diagnostic plotting, performance curves, error analysis
│
├── docs/
│   └── images/                    # Visual assets (confusion matrix, ROC, feature curves, SHAP)
│
├── models/                        # Serialized preprocessors, feature models, and ensembling configs
└── predictions/                   # Generated output prediction files
```

---

## 🛠️ Code Modules

The application is structured into isolated, testable python modules residing in the `src/` directory.

### 1. `src/preprocessing.py`
Defects detection requires robust scaling and imputation to prevent leakage:
* **`DataPreprocessor`**:
  - `load_data(train_path, test_path)`: Loads training and validation datasets.
  - `handle_missing(train_df, test_df)`: Fills missing values (X15, X42, X47 contain blanks) using median imputation fitted *only* on the training partition.
  - `remove_duplicates(df)`: De-duplicates dataset rows.
  - `handle_outliers(df, method='iqr')`: Caps outlier variables using winsorization bounds ($1^{\text{st}}$ and $99^{\text{th}}$ percentiles) fitted on training data.
  - `correct_skewness(df)`: Applies a `log1p` transformation to heavily skewed features (skew $> 2.0$).
  - `scale_features(train_df, test_df, method='robust')`: Standardizes variables using a `RobustScaler` to handle extreme values.

### 2. `src/feature_engineering.py`
Extracts physical characteristics from the hot rolling stages:
* **`FeatureEngineer`**:
  - `compute_statistical_features(df)`: Computes statistical row aggregates (mean, std, min, max, range, median, skew, kurtosis, IQR).
  - `compute_stage_aggregates(df)`: Divides rolling into 3 process stages (Stage 1 Rolling: X1–X15, Stage 2 Cooling: X16–X33, Stage 3 Down-Cooler: X34–X49) and extracts stage means, stds, limits, and ratio indicators.
  - `compute_interaction_features(df, top_pairs)`: Selects top 10 highest correlated feature combinations and engineers cross-product, quotient, and difference interactions.
  - `compute_clustering_features(df)`: Fits a `KMeans` cluster assignment ($k=5$) on the training set and constructs distance-to-centroid features.
  - `compute_anomaly_scores(df)`: Fits an `IsolationForest` anomaly estimator on the training set to identify process irregularities.
  - `compute_pca_features(df)`: Performs dimensionality reduction with `PCA` (5 components) to capture high-variance feature groupings.

### 3. `src/train.py`
Integrates regularized model configurations:
* **`ModelTrainer`**:
  - Interfaces standard estimators: **CatBoost**, **LightGBM**, **XGBoost**, **Random Forest**, and **Extra Trees**.
  - `cross_validate_model(...)`: Runs a Repeated Stratified K-Fold cross-validation (5 folds, 3 repeats) to generate Out-Of-Fold (OOF) prediction probabilities, log CV scores, and collect trained estimators.
  - Utilizes early stopping rounds to prevent overfitting.
  - Supports imbalanced target correction via class weighting (`scale_pos_weight`, `is_unbalance`, and `class_weight='balanced'`).

### 4. `src/ensemble.py`
Ensembles predictions to build robust decision boundaries:
* **`EnsembleBuilder`**:
  - `weighted_average_ensemble(predictions_dict, weights)`: Linearly blends model probabilities.
  - `optimize_weights(predictions_dict, y_true)`: Solves for optimal ensembling weights maximizing F2-score using SciPy's SLSQP optimizer.
  - `voting_classifier(...)`: Combines hard-label votes.
  - `stacking_ensemble(...)`: Stacks base predictions as meta-features and trains a secondary Logistic Regression meta-learner.

### 5. `src/evaluation.py`
Performs validation diagnostics:
* **`ModelEvaluator`**:
  - `compute_metrics(y_true, y_pred, y_prob)`: Generates a metric suite: Recall, Precision, F1, F2, Accuracy, MCC, Specificity, ROC-AUC, and PR-AUC.
  - Generates publication-ready plots: Confusion Heatmap (with critical False Negative indicators), ROC Curves (with bootstrap confidence intervals), Precision-Recall Curves (with threshold markings), and Reliability curves for calibration.

### 6. `src/inference.py`
Runs inference on unseen data:
* **`InferencePipeline`**:
  - Loads serialized preprocessing artifacts (`scaler.pkl`, `imputer.pkl`), feature transformers (`pca.pkl`, `kmeans.pkl`, `iso_forest.pkl`), models, and ensemble weights.
  - Orchestrates the sequential pipeline on raw test CSVs.
  - Runs validation rules to confirm shape, integer range, duplicate coil IDs, and missing values.

---

## 🔄 Execution Workflow

The system runs a structured sequence of operations:

```mermaid
graph TD
    A[Raw Steel Coil Data] --> B[Data Imputation & Winsorization]
    B --> C[Robust Scaler Standardization]
    C --> D[Process Stage Zone Aggregation]
    D --> E[PCA & KMeans Distance Mapping]
    E --> F[Isolation Forest Anomaly Scoring]
    F --> G[15-Fold RSKF Model Training]
    G --> H[OOF Blending & Threshold Tuning]
    H --> I[Production InferencePipeline]
    I --> J[Quality Prediction Outputs]
```

---

## 🎯 Reproducibility Guidelines

To replicate the model training and prediction output precisely:

### Step 1: Python Environment Setup
Ensure Python 3.10+ is installed. Install all dependencies from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Step 2: Input Data Structure
Store data files in a folder `project/data/`:
* `project/data/train.csv` (1,352 records)
* `project/data/test.csv` (339 records)

### Step 3: Run Orchestration Script
Run the main script from the project root:
```bash
python main_script.py
```
This script will execute:
1. Data cleaning, scaling, and 120-feature space creation.
2. Cross-validation ensembling across 15 models (CatBoost, LightGBM, XGBoost).
3. Calibration of decision thresholds for Recall-First and Balanced modes.
4. Exporting serialized model artifacts to `project/models/`.
5. Saving batch predictions to `project/predictions/predictions.csv`.
6. Generating all diagnostic plots under `project/docs/images/`.
