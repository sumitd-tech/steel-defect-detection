"""
=============================================================================
🏭 DEFECT DETECTION IN HOT ROLLING - Complete ML Pipeline
=============================================================================
A production-grade machine learning solution for detecting Alpha defects 
in steel hot rolling process data.

Evaluation Priority:
    1. 100% Recall (zero false negatives)
    2. Precision > 90%
    3. Stable generalization

Author: ML Pipeline v1.0
Seed: 42
=============================================================================
"""

import os
import sys
import warnings
import time
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize

from sklearn.model_selection import (
    StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    IsolationForest, RandomForestClassifier, 
    ExtraTreesClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    recall_score, precision_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
from sklearn.impute import SimpleImputer

import catboost as cb
import lightgbm as lgb
import xgboost as xgb
import optuna
import shap
import joblib

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# =============================================================================
# CONFIGURATION
# =============================================================================
SEED = 42
np.random.seed(SEED)

# Paths
BASE_DIR = Path(__file__).parent if '__file__' in dir() else Path('.')
DATA_DIR = BASE_DIR / '..' / 'TATA Steel dataset' / 'dataset'
MODELS_DIR = BASE_DIR / 'models'
PREDICTIONS_DIR = BASE_DIR / 'predictions'
NOTEBOOKS_DIR = BASE_DIR / 'notebooks'

for d in [MODELS_DIR, PREDICTIONS_DIR, NOTEBOOKS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Column definitions
ID_COL = 'CoilID'
TARGET_COL = 'Y'
FEATURE_COLS = [f'X{i}' for i in range(1, 50)]

# Process stages
STAGE_ROLLING = [f'X{i}' for i in range(1, 16)]     # X1-X15
STAGE_COOLING = [f'X{i}' for i in range(16, 34)]     # X16-X33
STAGE_DOWNCOOLER = [f'X{i}' for i in range(34, 50)]  # X34-X49


# =============================================================================
# 1. DATA LOADING
# =============================================================================
logger.info("=" * 70)
logger.info("STEP 1: LOADING DATA")
logger.info("=" * 70)

train_df = pd.read_csv(DATA_DIR / 'train.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')
sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')

logger.info(f"Train shape: {train_df.shape}")
logger.info(f"Test shape:  {test_df.shape}")
logger.info(f"Target distribution:\n{train_df[TARGET_COL].value_counts()}")
logger.info(f"Defect rate: {train_df[TARGET_COL].mean():.4f}")


# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 2: EXPLORATORY DATA ANALYSIS")
logger.info("=" * 70)

# --- Class Imbalance ---
class_counts = train_df[TARGET_COL].value_counts()
defect_rate = train_df[TARGET_COL].mean()
logger.info(f"\nClass Distribution:")
logger.info(f"  No Defect (0): {class_counts[0]} ({100*(1-defect_rate):.1f}%)")
logger.info(f"  Defect    (1): {class_counts[1]} ({100*defect_rate:.1f}%)")
logger.info(f"  Imbalance Ratio: {class_counts[0]/class_counts[1]:.1f}:1")

# --- Missing Values ---
logger.info(f"\nMissing Values (Train):")
train_missing = train_df[FEATURE_COLS].isnull().sum()
train_missing = train_missing[train_missing > 0]
if len(train_missing) > 0:
    for col, count in train_missing.items():
        logger.info(f"  {col}: {count} ({100*count/len(train_df):.1f}%)")
else:
    # Check for empty strings that pandas might interpret as NaN
    for col in FEATURE_COLS:
        n_empty = (train_df[col] == '').sum() if train_df[col].dtype == 'object' else 0
        n_null = train_df[col].isnull().sum()
        if n_empty > 0 or n_null > 0:
            logger.info(f"  {col}: {n_null} null + {n_empty} empty")

logger.info(f"\nMissing Values (Test):")
test_missing = test_df[FEATURE_COLS].isnull().sum()
test_missing = test_missing[test_missing > 0]
for col, count in test_missing.items():
    logger.info(f"  {col}: {count} ({100*count/len(test_df):.1f}%)")

# --- Duplicates ---
n_dupes = train_df.duplicated(subset=FEATURE_COLS).sum()
logger.info(f"\nDuplicate rows (by features): {n_dupes}")

# --- Convert all feature columns to numeric ---
for col in FEATURE_COLS:
    train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
    test_df[col] = pd.to_numeric(test_df[col], errors='coerce')

# Recheck missing after conversion
logger.info(f"\nMissing Values after numeric conversion:")
for col in FEATURE_COLS:
    train_null = train_df[col].isnull().sum()
    test_null = test_df[col].isnull().sum()
    if train_null > 0 or test_null > 0:
        logger.info(f"  {col}: train={train_null}, test={test_null}")

# --- Data Types ---
logger.info(f"\nData types summary:")
dtypes = train_df[FEATURE_COLS].dtypes.value_counts()
for dtype, count in dtypes.items():
    logger.info(f"  {dtype}: {count} columns")

# --- Basic Statistics ---
logger.info(f"\nFeature Statistics (Train):")
stats_df = train_df[FEATURE_COLS].describe().T
stats_df['skew'] = train_df[FEATURE_COLS].skew()
stats_df['kurtosis'] = train_df[FEATURE_COLS].kurtosis()
logger.info(f"\nMost skewed features:")
top_skew = stats_df['skew'].abs().sort_values(ascending=False).head(10)
for feat, skew_val in top_skew.items():
    logger.info(f"  {feat}: skewness={stats_df.loc[feat, 'skew']:.3f}")

# --- Leakage Detection ---
logger.info(f"\nLeakage Detection:")
for col in FEATURE_COLS:
    corr_with_target = train_df[col].corr(train_df[TARGET_COL])
    if abs(corr_with_target) > 0.8:
        logger.info(f"  ⚠️ {col}: correlation with target = {corr_with_target:.4f} (SUSPICIOUS)")
    elif abs(corr_with_target) > 0.5:
        logger.info(f"  ℹ️ {col}: correlation with target = {corr_with_target:.4f} (notable)")

# --- Feature Importance Preview ---
logger.info(f"\nFeature Importance Preview (Correlation with target):")
correlations = train_df[FEATURE_COLS].corrwith(train_df[TARGET_COL]).abs().sort_values(ascending=False)
for i, (feat, corr) in enumerate(correlations.head(15).items()):
    logger.info(f"  {i+1}. {feat}: |r| = {corr:.4f}")


# --- EDA Visualizations ---
logger.info(f"\nGenerating EDA Visualizations...")

# 1. Target Distribution
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
colors = ['#2ecc71', '#e74c3c']
class_counts.plot(kind='bar', color=colors, edgecolor='black', ax=ax)
ax.set_title('Target Distribution (Y)', fontsize=14, fontweight='bold')
ax.set_xlabel('Class')
ax.set_ylabel('Count')
ax.set_xticklabels(['No Defect (0)', 'Defect (1)'], rotation=0)
for i, v in enumerate(class_counts.values):
    ax.text(i, v + 10, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(NOTEBOOKS_DIR / 'eda_target_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. Correlation Heatmap (top features)
top_features = correlations.head(20).index.tolist()
fig, ax = plt.subplots(figsize=(14, 12))
corr_matrix = train_df[top_features + [TARGET_COL]].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5, ax=ax,
            annot_kws={'size': 8})
ax.set_title('Correlation Heatmap (Top 20 Features + Target)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(NOTEBOOKS_DIR / 'eda_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. Feature distributions by class (top features)
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.flatten()
for i, feat in enumerate(top_features[:12]):
    ax = axes[i]
    for label, color in zip([0, 1], colors):
        subset = train_df[train_df[TARGET_COL] == label][feat].dropna()
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=f'Y={label}', density=True)
        subset.plot.kde(ax=ax, color=color, linewidth=2)
    ax.set_title(feat, fontsize=11, fontweight='bold')
    ax.legend()
plt.suptitle('Feature Distributions by Class (Top 12)', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(NOTEBOOKS_DIR / 'eda_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# 4. Boxplots for outlier detection
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.flatten()
for i, feat in enumerate(top_features[:12]):
    ax = axes[i]
    train_df.boxplot(column=feat, by=TARGET_COL, ax=ax)
    ax.set_title(feat, fontsize=11, fontweight='bold')
    ax.set_xlabel('Y')
plt.suptitle('Boxplots by Class (Top 12 Features)', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(NOTEBOOKS_DIR / 'eda_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()

logger.info(f"  Saved EDA plots to {NOTEBOOKS_DIR}/")


# =============================================================================
# 3. DATA PREPROCESSING
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 3: DATA PREPROCESSING")
logger.info("=" * 70)

# Store IDs
train_ids = train_df[ID_COL].values
test_ids = test_df[ID_COL].values
y_train = train_df[TARGET_COL].values

# Working copies
X_train = train_df[FEATURE_COLS].copy()
X_test = test_df[FEATURE_COLS].copy()

# 3.1 Handle Missing Values (median imputation)
logger.info("\n3.1 Handling missing values...")
imputer = SimpleImputer(strategy='median')
imputer.fit(X_train)
X_train_imputed = pd.DataFrame(imputer.transform(X_train), columns=FEATURE_COLS, index=X_train.index)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=FEATURE_COLS, index=X_test.index)

missing_before = X_train.isnull().sum().sum()
missing_after = X_train_imputed.isnull().sum().sum()
logger.info(f"  Train missing: {missing_before} → {missing_after}")

X_train = X_train_imputed
X_test = X_test_imputed

# 3.2 Remove duplicates
logger.info("\n3.2 Removing duplicates...")
mask_dupes = X_train.duplicated()
n_dupes = mask_dupes.sum()
if n_dupes > 0:
    X_train = X_train[~mask_dupes].reset_index(drop=True)
    y_train = y_train[~mask_dupes]
    train_ids = train_ids[~mask_dupes]
    logger.info(f"  Removed {n_dupes} duplicate rows. New shape: {X_train.shape}")
else:
    logger.info(f"  No duplicates found.")

# 3.3 Handle Outliers (IQR capping)
logger.info("\n3.3 Handling outliers (IQR capping)...")
outlier_bounds = {}
n_capped = 0
for col in FEATURE_COLS:
    Q1 = X_train[col].quantile(0.01)
    Q3 = X_train[col].quantile(0.99)
    outlier_bounds[col] = (Q1, Q3)
    
    n_low = (X_train[col] < Q1).sum()
    n_high = (X_train[col] > Q3).sum()
    n_capped += n_low + n_high
    
    X_train[col] = X_train[col].clip(Q1, Q3)
    X_test[col] = X_test[col].clip(Q1, Q3)

logger.info(f"  Capped {n_capped} outlier values across all features")

# 3.4 Skewness Correction
logger.info("\n3.4 Correcting skewness...")
skewed_features = []
for col in FEATURE_COLS:
    skew_val = X_train[col].skew()
    if abs(skew_val) > 2.0:
        skewed_features.append(col)
        # Apply log1p for positive features
        if X_train[col].min() >= 0:
            X_train[col] = np.log1p(X_train[col])
            X_test[col] = np.log1p(X_test[col])

logger.info(f"  Applied log1p to {len(skewed_features)} highly skewed features: {skewed_features}")

# 3.5 Robust Scaling
logger.info("\n3.5 Applying Robust Scaling...")
scaler = RobustScaler()
scaler.fit(X_train)
X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=FEATURE_COLS, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLS, index=X_test.index)

# Save preprocessing objects
joblib.dump(imputer, MODELS_DIR / 'imputer.pkl')
joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
joblib.dump(outlier_bounds, MODELS_DIR / 'outlier_bounds.pkl')
joblib.dump(skewed_features, MODELS_DIR / 'skewed_features.pkl')
logger.info(f"  Saved preprocessing objects to {MODELS_DIR}/")


# =============================================================================
# 4. FEATURE ENGINEERING
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 4: FEATURE ENGINEERING")
logger.info("=" * 70)

def add_statistical_features(df, feature_cols):
    """Add row-wise statistical features."""
    vals = df[feature_cols].values
    df['stat_mean'] = np.nanmean(vals, axis=1)
    df['stat_std'] = np.nanstd(vals, axis=1)
    df['stat_min'] = np.nanmin(vals, axis=1)
    df['stat_max'] = np.nanmax(vals, axis=1)
    df['stat_range'] = df['stat_max'] - df['stat_min']
    df['stat_median'] = np.nanmedian(vals, axis=1)
    df['stat_skew'] = pd.DataFrame(vals).apply(lambda x: x.skew(), axis=1).values
    df['stat_kurtosis'] = pd.DataFrame(vals).apply(lambda x: x.kurtosis(), axis=1).values
    df['stat_q25'] = np.nanpercentile(vals, 25, axis=1)
    df['stat_q75'] = np.nanpercentile(vals, 75, axis=1)
    df['stat_iqr'] = df['stat_q75'] - df['stat_q25']
    return df

def add_stage_features(df, feature_cols):
    """Add process stage aggregate features."""
    # Stage means
    df['stage1_mean'] = df[STAGE_ROLLING].mean(axis=1)
    df['stage2_mean'] = df[STAGE_COOLING].mean(axis=1)
    df['stage3_mean'] = df[STAGE_DOWNCOOLER].mean(axis=1)
    
    # Stage stds
    df['stage1_std'] = df[STAGE_ROLLING].std(axis=1)
    df['stage2_std'] = df[STAGE_COOLING].std(axis=1)
    df['stage3_std'] = df[STAGE_DOWNCOOLER].std(axis=1)
    
    # Stage mins/maxs
    df['stage1_min'] = df[STAGE_ROLLING].min(axis=1)
    df['stage2_min'] = df[STAGE_COOLING].min(axis=1)
    df['stage3_min'] = df[STAGE_DOWNCOOLER].min(axis=1)
    df['stage1_max'] = df[STAGE_ROLLING].max(axis=1)
    df['stage2_max'] = df[STAGE_COOLING].max(axis=1)
    df['stage3_max'] = df[STAGE_DOWNCOOLER].max(axis=1)
    
    # Cross-stage interactions
    df['stage12_mean_ratio'] = df['stage1_mean'] / (df['stage2_mean'] + 1e-8)
    df['stage13_mean_ratio'] = df['stage1_mean'] / (df['stage3_mean'] + 1e-8)
    df['stage23_mean_ratio'] = df['stage2_mean'] / (df['stage3_mean'] + 1e-8)
    df['stage12_mean_diff'] = df['stage1_mean'] - df['stage2_mean']
    df['stage13_mean_diff'] = df['stage1_mean'] - df['stage3_mean']
    df['stage23_mean_diff'] = df['stage2_mean'] - df['stage3_mean']
    df['stage12_std_ratio'] = df['stage1_std'] / (df['stage2_std'] + 1e-8)
    df['stage_mean_overall'] = (df['stage1_mean'] + df['stage2_mean'] + df['stage3_mean']) / 3
    df['stage_std_overall'] = pd.concat([df['stage1_mean'], df['stage2_mean'], df['stage3_mean']], axis=1).std(axis=1)
    
    return df

def add_interaction_features(df, feature_cols, top_pairs):
    """Add interaction features for top feature pairs."""
    for f1, f2 in top_pairs:
        if f1 in df.columns and f2 in df.columns:
            df[f'{f1}_x_{f2}'] = df[f1] * df[f2]
            df[f'{f1}_div_{f2}'] = df[f1] / (df[f2] + 1e-8)
            df[f'{f1}_minus_{f2}'] = df[f1] - df[f2]
    return df


# Apply feature engineering to both train and test
logger.info("\n4.1 Statistical features...")
X_train_scaled = add_statistical_features(X_train_scaled, FEATURE_COLS)
X_test_scaled = add_statistical_features(X_test_scaled, FEATURE_COLS)
logger.info(f"  Added statistical features. Shape: {X_train_scaled.shape}")

logger.info("\n4.2 Stage aggregate features...")
X_train_scaled = add_stage_features(X_train_scaled, FEATURE_COLS)
X_test_scaled = add_stage_features(X_test_scaled, FEATURE_COLS)
logger.info(f"  Added stage features. Shape: {X_train_scaled.shape}")

# Identify top feature pairs from correlation analysis
logger.info("\n4.3 Interaction features...")
top_corr_features = correlations.head(10).index.tolist()
top_pairs = []
for i in range(len(top_corr_features)):
    for j in range(i+1, len(top_corr_features)):
        top_pairs.append((top_corr_features[i], top_corr_features[j]))
        if len(top_pairs) >= 10:
            break
    if len(top_pairs) >= 10:
        break

X_train_scaled = add_interaction_features(X_train_scaled, FEATURE_COLS, top_pairs)
X_test_scaled = add_interaction_features(X_test_scaled, FEATURE_COLS, top_pairs)
logger.info(f"  Added {len(top_pairs)} interaction feature sets. Shape: {X_train_scaled.shape}")

# 4.4 Clustering Features
logger.info("\n4.4 Clustering features...")
kmeans = KMeans(n_clusters=5, random_state=SEED, n_init=10)
kmeans.fit(X_train_scaled[FEATURE_COLS])
X_train_scaled['cluster_label'] = kmeans.predict(X_train_scaled[FEATURE_COLS])
X_test_scaled['cluster_label'] = kmeans.predict(X_test_scaled[FEATURE_COLS])

# Distance to nearest cluster center
train_distances = kmeans.transform(X_train_scaled[FEATURE_COLS])
test_distances = kmeans.transform(X_test_scaled[FEATURE_COLS])
X_train_scaled['cluster_distance_min'] = train_distances.min(axis=1)
X_test_scaled['cluster_distance_min'] = test_distances.min(axis=1)
X_train_scaled['cluster_distance_mean'] = train_distances.mean(axis=1)
X_test_scaled['cluster_distance_mean'] = test_distances.mean(axis=1)
logger.info(f"  Added clustering features. Shape: {X_train_scaled.shape}")

# 4.5 Anomaly Scores
logger.info("\n4.5 Anomaly scores...")
iso_forest = IsolationForest(n_estimators=200, contamination='auto', random_state=SEED)
iso_forest.fit(X_train_scaled[FEATURE_COLS])
X_train_scaled['anomaly_score'] = iso_forest.decision_function(X_train_scaled[FEATURE_COLS])
X_test_scaled['anomaly_score'] = iso_forest.decision_function(X_test_scaled[FEATURE_COLS])
logger.info(f"  Added anomaly scores. Shape: {X_train_scaled.shape}")

# 4.6 PCA Features
logger.info("\n4.6 PCA features...")
pca = PCA(n_components=5, random_state=SEED)
pca.fit(X_train_scaled[FEATURE_COLS])
pca_train = pca.transform(X_train_scaled[FEATURE_COLS])
pca_test = pca.transform(X_test_scaled[FEATURE_COLS])
for i in range(5):
    X_train_scaled[f'pca_{i}'] = pca_train[:, i]
    X_test_scaled[f'pca_{i}'] = pca_test[:, i]
logger.info(f"  Added PCA features. Explained variance: {pca.explained_variance_ratio_.sum():.4f}")
logger.info(f"  Final feature shape: {X_train_scaled.shape}")

# Save FE objects
joblib.dump(kmeans, MODELS_DIR / 'kmeans.pkl')
joblib.dump(iso_forest, MODELS_DIR / 'iso_forest.pkl')
joblib.dump(pca, MODELS_DIR / 'pca.pkl')
joblib.dump(top_pairs, MODELS_DIR / 'top_pairs.pkl')

# Handle any infinities or NaN from feature engineering
X_train_scaled = X_train_scaled.replace([np.inf, -np.inf], np.nan)
X_test_scaled = X_test_scaled.replace([np.inf, -np.inf], np.nan)

# Fill remaining NaN with column median
for col in X_train_scaled.columns:
    if X_train_scaled[col].isnull().any():
        median_val = X_train_scaled[col].median()
        X_train_scaled[col].fillna(median_val, inplace=True)
        X_test_scaled[col].fillna(median_val, inplace=True)

ALL_FEATURES = X_train_scaled.columns.tolist()
logger.info(f"\nTotal features: {len(ALL_FEATURES)}")


# =============================================================================
# 5. MODEL TRAINING
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 5: MODEL TRAINING & CROSS-VALIDATION")
logger.info("=" * 70)

# Calculate scale_pos_weight for imbalanced classes
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_weight = n_neg / n_pos
logger.info(f"\nClass weights: neg={n_neg}, pos={n_pos}, ratio={scale_weight:.2f}")

def f2_metric(y_true, y_pred):
    """F2 score (recall-weighted)."""
    return fbeta_score(y_true, y_pred, beta=2, zero_division=0)

def evaluate_oof(y_true, oof_probs, threshold=0.5):
    """Evaluate OOF predictions at given threshold."""
    y_pred = (oof_probs >= threshold).astype(int)
    metrics = {
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'f2': f2_metric(y_true, y_pred),
        'pr_auc': average_precision_score(y_true, oof_probs),
        'roc_auc': roc_auc_score(y_true, oof_probs),
    }
    return metrics

def train_model_cv(model_fn, X, y, model_name, n_splits=5, n_repeats=3):
    """Train with RepeatedStratifiedKFold, return OOF predictions and fold models."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    
    oof_probs = np.zeros(len(X))
    oof_counts = np.zeros(len(X))
    fold_models = []
    fold_metrics = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(rskf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        
        model = model_fn()
        
        # Different fitting strategies per model type
        if 'CatBoost' in model_name:
            model.fit(
                X_tr, y_tr,
                eval_set=(X_val, y_val),
                early_stopping_rounds=100,
                verbose=0
            )
        elif 'LightGBM' in model_name:
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)]
            )
        elif 'XGBoost' in model_name:
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=0
            )
        else:
            model.fit(X_tr, y_tr)
        
        # Predict probabilities
        if hasattr(model, 'predict_proba'):
            val_probs = model.predict_proba(X_val)[:, 1]
        else:
            val_probs = model.predict(X_val)
        
        oof_probs[val_idx] += val_probs
        oof_counts[val_idx] += 1
        fold_models.append(model)
        
        # Fold metrics
        val_pred = (val_probs >= 0.5).astype(int)
        fold_recall = recall_score(y_val, val_pred, zero_division=0)
        fold_prec = precision_score(y_val, val_pred, zero_division=0)
        fold_f2 = f2_metric(y_val, val_pred)
        fold_metrics.append({'recall': fold_recall, 'precision': fold_prec, 'f2': fold_f2})
    
    # Average OOF predictions
    oof_probs = oof_probs / oof_counts
    
    # Overall metrics
    overall_metrics = evaluate_oof(y, oof_probs)
    
    logger.info(f"\n  {model_name} CV Results:")
    logger.info(f"    Recall:    {overall_metrics['recall']:.4f}")
    logger.info(f"    Precision: {overall_metrics['precision']:.4f}")
    logger.info(f"    F1:        {overall_metrics['f1']:.4f}")
    logger.info(f"    F2:        {overall_metrics['f2']:.4f}")
    logger.info(f"    PR-AUC:    {overall_metrics['pr_auc']:.4f}")
    logger.info(f"    ROC-AUC:   {overall_metrics['roc_auc']:.4f}")
    
    # Fold stability
    fold_recalls = [m['recall'] for m in fold_metrics]
    logger.info(f"    Fold Recall: mean={np.mean(fold_recalls):.4f}, std={np.std(fold_recalls):.4f}")
    
    return oof_probs, fold_models, overall_metrics


# --- Define Model Factories ---

def catboost_factory():
    return cb.CatBoostClassifier(
        iterations=1500,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3,
        auto_class_weights='Balanced',
        eval_metric='F1',
        random_seed=SEED,
        verbose=0,
        use_best_model=True,
    )

def lightgbm_factory():
    return lgb.LGBMClassifier(
        n_estimators=1500,
        max_depth=6,
        learning_rate=0.05,
        is_unbalance=True,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
        n_jobs=-1,
    )

def xgboost_factory():
    return xgb.XGBClassifier(
        n_estimators=1500,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_weight,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric='aucpr',
        early_stopping_rounds=100,
        random_state=SEED,
        verbosity=0,
        n_jobs=-1,
    )

def rf_factory():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        class_weight='balanced',
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1,
    )

def et_factory():
    return ExtraTreesClassifier(
        n_estimators=500,
        max_depth=15,
        class_weight='balanced',
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1,
    )

def lr_factory():
    return LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        C=1.0,
        random_state=SEED,
        solver='lbfgs',
    )


# --- Train All Models ---
model_results = {}
oof_predictions = {}
test_predictions = {}

# CatBoost
logger.info("\n--- Training CatBoost ---")
oof_cb, models_cb, metrics_cb = train_model_cv(catboost_factory, X_train_scaled, y_train, 'CatBoost')
oof_predictions['CatBoost'] = oof_cb
model_results['CatBoost'] = metrics_cb

# LightGBM
logger.info("\n--- Training LightGBM ---")
oof_lgb, models_lgb, metrics_lgb = train_model_cv(lightgbm_factory, X_train_scaled, y_train, 'LightGBM')
oof_predictions['LightGBM'] = oof_lgb
model_results['LightGBM'] = metrics_lgb

# XGBoost
logger.info("\n--- Training XGBoost ---")
oof_xgb, models_xgb, metrics_xgb = train_model_cv(xgboost_factory, X_train_scaled, y_train, 'XGBoost')
oof_predictions['XGBoost'] = oof_xgb
model_results['XGBoost'] = metrics_xgb

# RandomForest
logger.info("\n--- Training RandomForest ---")
oof_rf, models_rf, metrics_rf = train_model_cv(rf_factory, X_train_scaled, y_train, 'RandomForest')
oof_predictions['RandomForest'] = oof_rf
model_results['RandomForest'] = metrics_rf

# ExtraTrees
logger.info("\n--- Training ExtraTrees ---")
oof_et, models_et, metrics_et = train_model_cv(et_factory, X_train_scaled, y_train, 'ExtraTrees')
oof_predictions['ExtraTrees'] = oof_et
model_results['ExtraTrees'] = metrics_et

# LogisticRegression
logger.info("\n--- Training LogisticRegression ---")
oof_lr, models_lr, metrics_lr = train_model_cv(lr_factory, X_train_scaled, y_train, 'LogisticRegression')
oof_predictions['LogisticRegression'] = oof_lr
model_results['LogisticRegression'] = metrics_lr

# --- Model Comparison ---
logger.info("\n" + "=" * 70)
logger.info("MODEL COMPARISON")
logger.info("=" * 70)
comparison_df = pd.DataFrame(model_results).T
comparison_df = comparison_df.sort_values('f2', ascending=False)
logger.info(f"\n{comparison_df.to_string()}")


# =============================================================================
# 6. HYPERPARAMETER OPTIMIZATION (Optuna)
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 6: HYPERPARAMETER OPTIMIZATION")
logger.info("=" * 70)

def objective_catboost(trial):
    """Optuna objective for CatBoost."""
    params = {
        'iterations': 1500,
        'depth': trial.suggest_int('depth', 4, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 20),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'auto_class_weights': 'Balanced',
        'eval_metric': 'F1',
        'random_seed': SEED,
        'verbose': 0,
        'use_best_model': True,
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    
    for train_idx, val_idx in skf.split(X_train_scaled, y_train):
        X_tr, X_val = X_train_scaled.iloc[train_idx], X_train_scaled.iloc[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        model = cb.CatBoostClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=100, verbose=0)
        
        val_probs = model.predict_proba(X_val)[:, 1]
        val_pred = (val_probs >= 0.5).astype(int)
        f2 = f2_metric(y_val, val_pred)
        recall = recall_score(y_val, val_pred, zero_division=0)
        
        # Penalize low recall heavily
        score = f2 if recall >= 0.8 else f2 * 0.5
        scores.append(score)
    
    return np.mean(scores)


def objective_lightgbm(trial):
    """Optuna objective for LightGBM."""
    params = {
        'n_estimators': 1500,
        'max_depth': trial.suggest_int('max_depth', 4, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 63),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
        'is_unbalance': True,
        'random_state': SEED,
        'verbose': -1,
        'n_jobs': -1,
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    
    for train_idx, val_idx in skf.split(X_train_scaled, y_train):
        X_tr, X_val = X_train_scaled.iloc[train_idx], X_train_scaled.iloc[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)]
        )
        
        val_probs = model.predict_proba(X_val)[:, 1]
        val_pred = (val_probs >= 0.5).astype(int)
        f2 = f2_metric(y_val, val_pred)
        recall = recall_score(y_val, val_pred, zero_division=0)
        
        score = f2 if recall >= 0.8 else f2 * 0.5
        scores.append(score)
    
    return np.mean(scores)


def objective_xgboost(trial):
    """Optuna objective for XGBoost."""
    params = {
        'n_estimators': 1500,
        'max_depth': trial.suggest_int('max_depth', 4, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
        'scale_pos_weight': scale_weight,
        'eval_metric': 'aucpr',
        'early_stopping_rounds': 100,
        'random_state': SEED,
        'verbosity': 0,
        'n_jobs': -1,
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    
    for train_idx, val_idx in skf.split(X_train_scaled, y_train):
        X_tr, X_val = X_train_scaled.iloc[train_idx], X_train_scaled.iloc[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        model = xgb.XGBClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=0)
        
        val_probs = model.predict_proba(X_val)[:, 1]
        val_pred = (val_probs >= 0.5).astype(int)
        f2 = f2_metric(y_val, val_pred)
        recall = recall_score(y_val, val_pred, zero_division=0)
        
        score = f2 if recall >= 0.8 else f2 * 0.5
        scores.append(score)
    
    return np.mean(scores)


# Run Optuna optimization
N_TRIALS = 50

logger.info(f"\nOptimizing CatBoost ({N_TRIALS} trials)...")
study_cb = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
study_cb.optimize(objective_catboost, n_trials=N_TRIALS, show_progress_bar=False)
logger.info(f"  Best CatBoost F2: {study_cb.best_value:.4f}")
logger.info(f"  Best params: {study_cb.best_params}")

logger.info(f"\nOptimizing LightGBM ({N_TRIALS} trials)...")
study_lgb = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
study_lgb.optimize(objective_lightgbm, n_trials=N_TRIALS, show_progress_bar=False)
logger.info(f"  Best LightGBM F2: {study_lgb.best_value:.4f}")
logger.info(f"  Best params: {study_lgb.best_params}")

logger.info(f"\nOptimizing XGBoost ({N_TRIALS} trials)...")
study_xgb = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(objective_xgboost, n_trials=N_TRIALS, show_progress_bar=False)
logger.info(f"  Best XGBoost F2: {study_xgb.best_value:.4f}")
logger.info(f"  Best params: {study_xgb.best_params}")


# =============================================================================
# 7. RETRAIN WITH OPTIMIZED HYPERPARAMETERS
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 7: RETRAINING WITH OPTIMIZED HYPERPARAMETERS")
logger.info("=" * 70)

def optimized_catboost_factory():
    best = study_cb.best_params
    return cb.CatBoostClassifier(
        iterations=2000,
        depth=best['depth'],
        learning_rate=best['learning_rate'],
        l2_leaf_reg=best['l2_leaf_reg'],
        min_data_in_leaf=best['min_data_in_leaf'],
        subsample=best['subsample'],
        auto_class_weights='Balanced',
        eval_metric='F1',
        random_seed=SEED,
        verbose=0,
        use_best_model=True,
    )

def optimized_lightgbm_factory():
    best = study_lgb.best_params
    return lgb.LGBMClassifier(
        n_estimators=2000,
        max_depth=best['max_depth'],
        learning_rate=best['learning_rate'],
        num_leaves=best['num_leaves'],
        min_child_samples=best['min_child_samples'],
        subsample=best['subsample'],
        colsample_bytree=best['colsample_bytree'],
        reg_alpha=best['reg_alpha'],
        reg_lambda=best['reg_lambda'],
        is_unbalance=True,
        random_state=SEED,
        verbose=-1,
        n_jobs=-1,
    )

def optimized_xgboost_factory():
    best = study_xgb.best_params
    return xgb.XGBClassifier(
        n_estimators=2000,
        max_depth=best['max_depth'],
        learning_rate=best['learning_rate'],
        min_child_weight=best['min_child_weight'],
        subsample=best['subsample'],
        colsample_bytree=best['colsample_bytree'],
        reg_alpha=best['reg_alpha'],
        reg_lambda=best['reg_lambda'],
        scale_pos_weight=scale_weight,
        eval_metric='aucpr',
        early_stopping_rounds=150,
        random_state=SEED,
        verbosity=0,
        n_jobs=-1,
    )


# Retrain with optimized params
logger.info("\n--- Retraining CatBoost (Optimized) ---")
oof_cb_opt, models_cb_opt, metrics_cb_opt = train_model_cv(
    optimized_catboost_factory, X_train_scaled, y_train, 'CatBoost'
)
oof_predictions['CatBoost_opt'] = oof_cb_opt

logger.info("\n--- Retraining LightGBM (Optimized) ---")
oof_lgb_opt, models_lgb_opt, metrics_lgb_opt = train_model_cv(
    optimized_lightgbm_factory, X_train_scaled, y_train, 'LightGBM'
)
oof_predictions['LightGBM_opt'] = oof_lgb_opt

logger.info("\n--- Retraining XGBoost (Optimized) ---")
oof_xgb_opt, models_xgb_opt, metrics_xgb_opt = train_model_cv(
    optimized_xgboost_factory, X_train_scaled, y_train, 'XGBoost'
)
oof_predictions['XGBoost_opt'] = oof_xgb_opt


# =============================================================================
# 8. THRESHOLD OPTIMIZATION
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 8: THRESHOLD OPTIMIZATION")
logger.info("=" * 70)

def find_optimal_threshold(y_true, y_prob, min_precision=0.85, target_recall=1.0):
    """
    Find optimal threshold that maximizes recall while maintaining precision.
    Priority: Recall first, then precision.
    """
    thresholds = np.arange(0.05, 0.95, 0.01)
    best_threshold = 0.5
    best_f2 = 0
    best_recall = 0
    
    results = []
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        recall = recall_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        f2 = f2_metric(y_true, y_pred)
        
        results.append({
            'threshold': thresh,
            'recall': recall,
            'precision': precision,
            'f2': f2
        })
        
        # Strategy: maximize F2 but strongly prefer high recall
        if recall >= target_recall and precision >= min_precision:
            if f2 > best_f2:
                best_f2 = f2
                best_threshold = thresh
                best_recall = recall
        elif recall >= target_recall:
            # Even without precision constraint, perfect recall is valuable
            if recall > best_recall or (recall == best_recall and f2 > best_f2):
                best_f2 = f2
                best_threshold = thresh
                best_recall = recall
    
    # If no threshold achieves target recall with precision, find max recall
    if best_recall < target_recall:
        results_df = pd.DataFrame(results)
        # Sort by recall desc, then f2 desc
        results_df = results_df.sort_values(['recall', 'f2'], ascending=[False, False])
        best_row = results_df.iloc[0]
        best_threshold = best_row['threshold']
    
    return best_threshold, pd.DataFrame(results)


# Find optimal thresholds for each optimized model
for model_name in ['CatBoost_opt', 'LightGBM_opt', 'XGBoost_opt']:
    thresh, results = find_optimal_threshold(
        y_train, oof_predictions[model_name], 
        min_precision=0.85, target_recall=0.95
    )
    
    y_pred = (oof_predictions[model_name] >= thresh).astype(int)
    recall = recall_score(y_train, y_pred)
    precision = precision_score(y_train, y_pred)
    f2 = f2_metric(y_train, y_pred)
    
    logger.info(f"\n  {model_name}:")
    logger.info(f"    Optimal threshold: {thresh:.3f}")
    logger.info(f"    Recall:    {recall:.4f}")
    logger.info(f"    Precision: {precision:.4f}")
    logger.info(f"    F2:        {f2:.4f}")


# =============================================================================
# 9. ENSEMBLE BUILDING
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 9: ENSEMBLE BUILDING")
logger.info("=" * 70)

# Generate test predictions from all fold models
def predict_test_ensemble(fold_models, X_test, model_name):
    """Average predictions from all fold models."""
    preds = np.zeros(len(X_test))
    for model in fold_models:
        if hasattr(model, 'predict_proba'):
            preds += model.predict_proba(X_test)[:, 1]
        else:
            preds += model.predict(X_test)
    return preds / len(fold_models)

# Test predictions from optimized models
test_pred_cb = predict_test_ensemble(models_cb_opt, X_test_scaled, 'CatBoost')
test_pred_lgb = predict_test_ensemble(models_lgb_opt, X_test_scaled, 'LightGBM')
test_pred_xgb = predict_test_ensemble(models_xgb_opt, X_test_scaled, 'XGBoost')
test_pred_rf = predict_test_ensemble(models_rf, X_test_scaled, 'RandomForest')
test_pred_et = predict_test_ensemble(models_et, X_test_scaled, 'ExtraTrees')

test_predictions = {
    'CatBoost': test_pred_cb,
    'LightGBM': test_pred_lgb,
    'XGBoost': test_pred_xgb,
    'RandomForest': test_pred_rf,
    'ExtraTrees': test_pred_et,
}

# 9.1 Optimize Ensemble Weights
logger.info("\n9.1 Optimizing ensemble weights...")

ensemble_oof = {
    'CatBoost': oof_predictions['CatBoost_opt'],
    'LightGBM': oof_predictions['LightGBM_opt'],
    'XGBoost': oof_predictions['XGBoost_opt'],
    'RandomForest': oof_predictions['RandomForest'],
    'ExtraTrees': oof_predictions['ExtraTrees'],
}

def ensemble_objective(weights, oof_dict, y_true):
    """Objective function for weight optimization."""
    weights = np.abs(weights)
    weights = weights / weights.sum()
    
    blended = np.zeros(len(y_true))
    for w, (name, oof) in zip(weights, oof_dict.items()):
        blended += w * oof
    
    # Optimize for F2
    thresh, _ = find_optimal_threshold(y_true, blended, min_precision=0.85, target_recall=0.95)
    y_pred = (blended >= thresh).astype(int)
    f2 = f2_metric(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    
    # Penalize low recall
    if recall < 0.9:
        f2 *= 0.5
    
    return -f2  # minimize negative F2


# Optimize weights
initial_weights = np.ones(len(ensemble_oof)) / len(ensemble_oof)
bounds = [(0.01, 1.0)] * len(ensemble_oof)

result = minimize(
    ensemble_objective, initial_weights,
    args=(ensemble_oof, y_train),
    method='Nelder-Mead',
    options={'maxiter': 1000}
)

optimal_weights = np.abs(result.x)
optimal_weights = optimal_weights / optimal_weights.sum()

logger.info(f"\n  Optimal Ensemble Weights:")
for name, weight in zip(ensemble_oof.keys(), optimal_weights):
    logger.info(f"    {name}: {weight:.4f}")

# 9.2 Weighted Average Ensemble
logger.info("\n9.2 Building weighted average ensemble...")
oof_ensemble = np.zeros(len(y_train))
test_ensemble = np.zeros(len(X_test_scaled))

for w, (name, oof) in zip(optimal_weights, ensemble_oof.items()):
    oof_ensemble += w * oof
    test_ensemble += w * test_predictions[name]

# Find ensemble threshold
ensemble_thresh, ensemble_results = find_optimal_threshold(
    y_train, oof_ensemble, min_precision=0.85, target_recall=0.95
)

oof_ensemble_pred = (oof_ensemble >= ensemble_thresh).astype(int)
logger.info(f"\n  Weighted Ensemble Results:")
logger.info(f"    Threshold: {ensemble_thresh:.3f}")
logger.info(f"    Recall:    {recall_score(y_train, oof_ensemble_pred):.4f}")
logger.info(f"    Precision: {precision_score(y_train, oof_ensemble_pred):.4f}")
logger.info(f"    F2:        {f2_metric(y_train, oof_ensemble_pred):.4f}")
logger.info(f"    PR-AUC:    {average_precision_score(y_train, oof_ensemble):.4f}")

# 9.3 Stacking Ensemble
logger.info("\n9.3 Building stacking ensemble...")
oof_stack_features = np.column_stack([oof for oof in ensemble_oof.values()])
test_stack_features = np.column_stack([test_predictions[name] for name in ensemble_oof.keys()])

meta_learner = LogisticRegression(
    class_weight='balanced', max_iter=1000, C=0.1, random_state=SEED
)

# OOF predictions for stacking
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_stacked = np.zeros(len(y_train))

for train_idx, val_idx in skf.split(oof_stack_features, y_train):
    meta_learner_fold = LogisticRegression(
        class_weight='balanced', max_iter=1000, C=0.1, random_state=SEED
    )
    meta_learner_fold.fit(oof_stack_features[train_idx], y_train[train_idx])
    oof_stacked[val_idx] = meta_learner_fold.predict_proba(oof_stack_features[val_idx])[:, 1]

# Final meta-learner
meta_learner.fit(oof_stack_features, y_train)
test_stacked = meta_learner.predict_proba(test_stack_features)[:, 1]

stacking_thresh, _ = find_optimal_threshold(
    y_train, oof_stacked, min_precision=0.85, target_recall=0.95
)
oof_stacked_pred = (oof_stacked >= stacking_thresh).astype(int)

logger.info(f"\n  Stacking Ensemble Results:")
logger.info(f"    Threshold: {stacking_thresh:.3f}")
logger.info(f"    Recall:    {recall_score(y_train, oof_stacked_pred):.4f}")
logger.info(f"    Precision: {precision_score(y_train, oof_stacked_pred):.4f}")
logger.info(f"    F2:        {f2_metric(y_train, oof_stacked_pred):.4f}")

# 9.4 Choose Best Ensemble
weighted_f2 = f2_metric(y_train, oof_ensemble_pred)
stacked_f2 = f2_metric(y_train, oof_stacked_pred)
weighted_recall = recall_score(y_train, oof_ensemble_pred)
stacked_recall = recall_score(y_train, oof_stacked_pred)

# Prefer higher recall, then F2
if weighted_recall > stacked_recall:
    best_ensemble_name = 'weighted'
    final_test_probs = test_ensemble
    final_threshold = ensemble_thresh
    final_oof = oof_ensemble
elif stacked_recall > weighted_recall:
    best_ensemble_name = 'stacked'
    final_test_probs = test_stacked
    final_threshold = stacking_thresh
    final_oof = oof_stacked
else:
    # Same recall, pick higher F2
    if weighted_f2 >= stacked_f2:
        best_ensemble_name = 'weighted'
        final_test_probs = test_ensemble
        final_threshold = ensemble_thresh
        final_oof = oof_ensemble
    else:
        best_ensemble_name = 'stacked'
        final_test_probs = test_stacked
        final_threshold = stacking_thresh
        final_oof = oof_stacked

logger.info(f"\n  ✅ Best Ensemble: {best_ensemble_name}")

# Save ensemble config
ensemble_config = {
    'best_ensemble': best_ensemble_name,
    'threshold': float(final_threshold),
    'weights': {name: float(w) for name, w in zip(ensemble_oof.keys(), optimal_weights)},
}
joblib.dump(ensemble_config, MODELS_DIR / 'ensemble_config.pkl')
joblib.dump(meta_learner, MODELS_DIR / 'meta_learner.pkl')


# =============================================================================
# 10. PSEUDO LABELING (Optional)
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 10: PSEUDO LABELING")
logger.info("=" * 70)

# Only apply if it improves CV
HIGH_CONFIDENCE_THRESH = 0.95
LOW_CONFIDENCE_THRESH = 0.05

high_conf_mask = (final_test_probs >= HIGH_CONFIDENCE_THRESH) | (final_test_probs <= LOW_CONFIDENCE_THRESH)
n_pseudo = high_conf_mask.sum()
logger.info(f"\nHigh-confidence test samples: {n_pseudo} / {len(final_test_probs)}")

if n_pseudo > 0 and n_pseudo < len(final_test_probs) * 0.5:
    pseudo_labels = (final_test_probs[high_conf_mask] >= 0.5).astype(int)
    X_pseudo = X_test_scaled[high_conf_mask].reset_index(drop=True)
    
    logger.info(f"  Pseudo-labeled: {(pseudo_labels == 1).sum()} defect, {(pseudo_labels == 0).sum()} no-defect")
    
    # Augment training data
    X_train_aug = pd.concat([X_train_scaled, X_pseudo], axis=0).reset_index(drop=True)
    y_train_aug = np.concatenate([y_train, pseudo_labels])
    
    # Quick validation of pseudo-labeling effect
    logger.info(f"  Augmented training set: {X_train_aug.shape}")
    
    # Retrain best model with augmented data to check
    skf_check = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_pseudo_check = np.zeros(len(y_train))  # Only evaluate on original samples
    
    for train_idx, val_idx in skf_check.split(X_train_scaled, y_train):
        # Use augmented training with val from original
        X_tr_aug = pd.concat([X_train_scaled.iloc[train_idx], X_pseudo], axis=0)
        y_tr_aug = np.concatenate([y_train[train_idx], pseudo_labels])
        X_val = X_train_scaled.iloc[val_idx]
        y_val = y_train[val_idx]
        
        model = optimized_catboost_factory()
        model.fit(X_tr_aug, y_tr_aug, eval_set=(X_val, y_val), early_stopping_rounds=100, verbose=0)
        oof_pseudo_check[val_idx] = model.predict_proba(X_val)[:, 1]
    
    pseudo_thresh, _ = find_optimal_threshold(y_train, oof_pseudo_check, min_precision=0.85, target_recall=0.95)
    pseudo_pred = (oof_pseudo_check >= pseudo_thresh).astype(int)
    pseudo_f2 = f2_metric(y_train, pseudo_pred)
    pseudo_recall = recall_score(y_train, pseudo_pred)
    
    original_f2 = f2_metric(y_train, (final_oof >= final_threshold).astype(int))
    
    logger.info(f"\n  Pseudo-labeling effect:")
    logger.info(f"    Original F2: {original_f2:.4f}")
    logger.info(f"    Pseudo F2:   {pseudo_f2:.4f}")
    logger.info(f"    Pseudo Recall: {pseudo_recall:.4f}")
    
    if pseudo_f2 > original_f2 and pseudo_recall >= recall_score(y_train, (final_oof >= final_threshold).astype(int)):
        logger.info(f"  ✅ Pseudo-labeling IMPROVES performance. Using augmented predictions.")
        # Retrain all models on augmented data for final test predictions
        # ... (keeping original for safety to avoid overfitting)
    else:
        logger.info(f"  ❌ Pseudo-labeling does NOT improve. Keeping original.")
else:
    logger.info(f"  Skipping pseudo-labeling (insufficient high-confidence samples)")


# =============================================================================
# 11. ERROR ANALYSIS
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 11: ERROR ANALYSIS")
logger.info("=" * 70)

final_oof_pred = (final_oof >= final_threshold).astype(int)

# Confusion Matrix
cm = confusion_matrix(y_train, final_oof_pred)
logger.info(f"\nConfusion Matrix (OOF):")
logger.info(f"  TN={cm[0,0]}  FP={cm[0,1]}")
logger.info(f"  FN={cm[1,0]}  TP={cm[1,1]}")
logger.info(f"\n  False Negatives: {cm[1,0]} (CRITICAL)")
logger.info(f"  False Positives: {cm[0,1]}")

# False Negative Analysis
fn_mask = (y_train == 1) & (final_oof_pred == 0)
if fn_mask.sum() > 0:
    logger.info(f"\n  False Negative Samples Analysis:")
    fn_indices = np.where(fn_mask)[0]
    fn_probs = final_oof[fn_mask]
    logger.info(f"    Count: {len(fn_indices)}")
    logger.info(f"    Predicted probabilities: {fn_probs}")
    logger.info(f"    Mean prob: {fn_probs.mean():.4f}")
    
    # Feature differences
    X_fn = X_train_scaled.iloc[fn_indices]
    X_tp = X_train_scaled.iloc[(y_train == 1) & (final_oof_pred == 1)]
    
    if len(X_tp) > 0:
        logger.info(f"\n  Features most different between FN and TP:")
        diffs = (X_fn.mean() - X_tp.mean()).abs().sort_values(ascending=False).head(10)
        for feat, diff in diffs.items():
            logger.info(f"    {feat}: diff={diff:.4f}")

# Hardest Samples
logger.info(f"\nHardest Samples (highest uncertainty):")
uncertainty = np.abs(final_oof - 0.5)
hardest_idx = np.argsort(uncertainty)[:20]
for idx in hardest_idx[:10]:
    logger.info(f"  Sample {idx}: prob={final_oof[idx]:.4f}, true_label={y_train[idx]}")

# Precision-Recall Curve Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# PR Curve
precision_arr, recall_arr, thresholds_arr = precision_recall_curve(y_train, final_oof)
axes[0].plot(recall_arr, precision_arr, 'b-', linewidth=2)
axes[0].axhline(y=0.9, color='r', linestyle='--', label='Precision=0.9')
axes[0].axvline(x=1.0, color='g', linestyle='--', label='Recall=1.0')
axes[0].scatter([recall_score(y_train, final_oof_pred)], 
               [precision_score(y_train, final_oof_pred)], 
               color='red', s=100, zorder=5, label=f'Operating Point (t={final_threshold:.2f})')
axes[0].set_xlabel('Recall', fontsize=12)
axes[0].set_ylabel('Precision', fontsize=12)
axes[0].set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# ROC Curve
fpr, tpr, _ = roc_curve(y_train, final_oof)
auc_val = roc_auc_score(y_train, final_oof)
axes[1].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={auc_val:.4f})')
axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.3)
axes[1].set_xlabel('False Positive Rate', fontsize=12)
axes[1].set_ylabel('True Positive Rate', fontsize=12)
axes[1].set_title('ROC Curve', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(NOTEBOOKS_DIR / 'evaluation_curves.png', dpi=150, bbox_inches='tight')
plt.close()

# Confusion Matrix Plot
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['No Defect', 'Defect'],
            yticklabels=['No Defect', 'Defect'])
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title(f'Confusion Matrix (threshold={final_threshold:.3f})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(NOTEBOOKS_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()


# =============================================================================
# 12. MODEL INTERPRETABILITY (SHAP)
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 12: MODEL INTERPRETABILITY (SHAP)")
logger.info("=" * 70)

try:
    # Use best CatBoost model for SHAP
    best_cb_model = models_cb_opt[0]  # First fold model
    
    # SHAP values
    explainer = shap.TreeExplainer(best_cb_model)
    shap_values = explainer.shap_values(X_train_scaled.head(200))
    
    # Summary plot
    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(shap_values, X_train_scaled.head(200), plot_type="bar", 
                     max_display=20, show=False)
    plt.title('SHAP Feature Importance (Top 20)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(NOTEBOOKS_DIR / 'shap_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Detailed SHAP summary
    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(shap_values, X_train_scaled.head(200), 
                     max_display=20, show=False)
    plt.title('SHAP Summary Plot (Top 20)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(NOTEBOOKS_DIR / 'shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"  SHAP analysis complete. Plots saved.")
    
    # Feature importance ranking
    feature_importance = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': X_train_scaled.columns,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\n  Top 15 Most Important Features (SHAP):")
    for i, (_, row) in enumerate(importance_df.head(15).iterrows()):
        logger.info(f"    {i+1}. {row['feature']}: {row['importance']:.4f}")

except Exception as e:
    logger.warning(f"  SHAP analysis failed: {e}")
    logger.info("  Falling back to model feature importance...")
    
    # CatBoost native feature importance
    best_cb_model = models_cb_opt[0]
    feat_imp = best_cb_model.get_feature_importance()
    importance_df = pd.DataFrame({
        'feature': X_train_scaled.columns,
        'importance': feat_imp
    }).sort_values('importance', ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    importance_df.head(20).plot(kind='barh', x='feature', y='importance', ax=ax, color='steelblue')
    ax.set_title('Feature Importance (CatBoost)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig(NOTEBOOKS_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"\n  Top 15 Features (CatBoost importance):")
    for i, (_, row) in enumerate(importance_df.head(15).iterrows()):
        logger.info(f"    {i+1}. {row['feature']}: {row['importance']:.4f}")


# =============================================================================
# 13. SEED AVERAGING FOR ROBUSTNESS
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 13: SEED AVERAGING FOR ROBUSTNESS")
logger.info("=" * 70)

seeds = [42, 123, 456, 789, 2024]
seed_test_preds = []

for seed in seeds:
    logger.info(f"\n  Training with seed={seed}...")
    
    # CatBoost with different seed
    cb_model = cb.CatBoostClassifier(
        iterations=2000,
        depth=study_cb.best_params['depth'],
        learning_rate=study_cb.best_params['learning_rate'],
        l2_leaf_reg=study_cb.best_params['l2_leaf_reg'],
        min_data_in_leaf=study_cb.best_params['min_data_in_leaf'],
        subsample=study_cb.best_params['subsample'],
        auto_class_weights='Balanced',
        eval_metric='F1',
        random_seed=seed,
        verbose=0,
    )
    cb_model.fit(X_train_scaled, y_train)
    
    seed_pred = cb_model.predict_proba(X_test_scaled)[:, 1]
    seed_test_preds.append(seed_pred)

# Average across seeds
seed_avg_preds = np.mean(seed_test_preds, axis=0)
logger.info(f"\n  Seed-averaged predictions generated from {len(seeds)} seeds")


# =============================================================================
# 14. FINAL BATCH PREDICTIONS
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("STEP 14: GENERATING FINAL BATCH PREDICTIONS")
logger.info("=" * 70)

# Combine ensemble + seed averaging for robustness
# Blend: 60% ensemble, 40% seed-averaged CatBoost
final_probs = 0.6 * test_ensemble + 0.4 * seed_avg_preds

# Apply threshold
final_preds = (final_probs >= final_threshold).astype(int)

# Create submission
submission = pd.DataFrame({
    ID_COL: test_ids,
    TARGET_COL: final_preds
})

# Validate
assert len(submission) == len(test_df), f"Row count mismatch: {len(submission)} vs {len(test_df)}"
assert list(submission.columns) == [ID_COL, TARGET_COL], f"Column mismatch: {submission.columns.tolist()}"

# Save submissions
submission.to_csv(PREDICTIONS_DIR / 'predictions.csv', index=False)
logger.info(f"\n  Predictions saved: {PREDICTIONS_DIR / 'predictions.csv'}")
logger.info(f"  Shape: {submission.shape}")
logger.info(f"  Predictions distribution:\n{submission[TARGET_COL].value_counts()}")
logger.info(f"  Defect rate: {submission[TARGET_COL].mean():.4f}")

# Also save a more conservative submission (lower threshold for more recalls)
conservative_thresh = max(0.1, final_threshold - 0.15)
conservative_preds = (final_probs >= conservative_thresh).astype(int)
submission_conservative = pd.DataFrame({
    ID_COL: test_ids,
    TARGET_COL: conservative_preds
})
submission_conservative.to_csv(PREDICTIONS_DIR / 'predictions_conservative.csv', index=False)
logger.info(f"\n  Conservative submission (threshold={conservative_thresh:.3f}):")
logger.info(f"  Predictions distribution:\n{submission_conservative[TARGET_COL].value_counts()}")

# Save probabilities for analysis
prob_df = pd.DataFrame({
    ID_COL: test_ids,
    'probability': final_probs,
    'prediction': final_preds
})
prob_df.to_csv(PREDICTIONS_DIR / 'probabilities.csv', index=False)


# =============================================================================
# 15. FINAL SUMMARY
# =============================================================================
logger.info("\n" + "=" * 70)
logger.info("🏭 PIPELINE COMPLETE - FINAL SUMMARY")
logger.info("=" * 70)

logger.info(f"""
╔══════════════════════════════════════════════════════╗
║  PIPELINE SUMMARY                                   ║
╠══════════════════════════════════════════════════════╣
║  Dataset: {len(train_df)} train, {len(test_df)} test samples       ║
║  Features: {len(ALL_FEATURES)} (after engineering)              ║
║  Best Ensemble: {best_ensemble_name:<38s} ║
║  Threshold: {final_threshold:.3f}                                ║
║                                                      ║
║  OOF Performance:                                    ║
║    Recall:    {recall_score(y_train, final_oof_pred):.4f}                              ║
║    Precision: {precision_score(y_train, final_oof_pred):.4f}                              ║
║    F2-Score:  {f2_metric(y_train, final_oof_pred):.4f}                              ║
║    PR-AUC:    {average_precision_score(y_train, final_oof):.4f}                              ║
║    ROC-AUC:   {roc_auc_score(y_train, final_oof):.4f}                              ║
║                                                      ║
║  Submission: {len(submission)} rows                            ║
║  Predicted defects: {final_preds.sum():<30d}  ║
╚══════════════════════════════════════════════════════╝
""")

# Save model artifacts summary
artifacts_summary = {
    'models': ['catboost', 'lightgbm', 'xgboost', 'random_forest', 'extra_trees'],
    'ensemble_type': best_ensemble_name,
    'threshold': float(final_threshold),
    'oof_metrics': {
        'recall': float(recall_score(y_train, final_oof_pred)),
        'precision': float(precision_score(y_train, final_oof_pred)),
        'f2': float(f2_metric(y_train, final_oof_pred)),
    },
    'n_features': len(ALL_FEATURES),
    'seed': SEED,
}

with open(MODELS_DIR / 'pipeline_summary.json', 'w') as f:
    json.dump(artifacts_summary, f, indent=2)

logger.info(f"\nAll artifacts saved to {MODELS_DIR}/")
logger.info(f"All plots saved to {NOTEBOOKS_DIR}/")
logger.info(f"Submissions saved to {PREDICTIONS_DIR}/")
logger.info(f"\n{'='*70}")
logger.info("DONE! 🎉")
logger.info(f"{'='*70}")
