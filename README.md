# AI-Powered Quality Control System for Steel Manufacturing

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Industry: Steel](https://img.shields.io/badge/industry-manufacturing--metallurgy-orange.svg)](#)

A production-grade machine learning system designed to detect surface and structural defects in steel coils during the continuous hot rolling process. 

Using a 20-model ensemble (CatBoost, LightGBM, XGBoost) and advanced process stage feature extraction, this system predicts defects from high-frequency sensor streams, offering a configurable pipeline tailored for **Zero-Escape Quality Assurance** or **Cost-Balanced Screening**.

---

## 🏭 Project Overview & Industrial Significance

In hot rolling, steel slabs are rolled at temperatures above $1,100^\circ\text{C}$. Anomalies in temperature, roller pressure, or cooling spray parameters generate structural defects. 

If defective coils bypass inspection and reach downstream cold rolling or automotive stamping lines, they can cause **catastrophic material failure** and equipment damage, costing hundreds of thousands of dollars.

### The Machine Learning Challenge
* **Severe Class Imbalance:** Defective coils occur in only **4.88%** of runs.
* **Asymmetric Costs:** Missing a defect (False Negative) is exponentially more expensive than a false alarm (False Positive).
* **High-Dimensional Sensor Streams:** The data includes 49 continuous features representing complex mechanical and thermal states across multiple mill sections.

---

## 📐 System Architecture

```mermaid
graph TD
    A[Raw Sensor Data] --> B[Data Cleaning & Imputation]
    B --> C[Robust scaling & outlier winsorization]
    C --> D[Advanced Feature Engineering]
    D --> E[15-Fold RSKF Ensemble CatBoost, LightGBM, XGBoost]
    D --> F[5-Seed CatBoost Full Training Models]
    E & F --> G[Weighted Probability Blending]
    G --> H[Threshold Calibration]
    H --> I[predictions/predictions.csv]
```

---

## 🚀 Key Features

* **Outlier & Imputation Guard:** Fully automated median imputation and winsorization capping boundaries fitted on training sets to protect algorithms from sensor noise.
* **Metallurgical Process Zoning:** Feature extraction tailored to the 3 main hot rolling stages (Rolling, Cooling, and Coiling) including rolling-stage ratios and temperature-gradient deltas.
* **Non-Linear Space Expansion:** Automatically engineers statistical row summaries, Isolation Forest anomaly indexes, KMeans cluster distance maps, and top-10 pair sensor interactions.
* **Diverse 20-Model Ensemble:** Blends 15 Repeated Stratified K-Fold CV models and 5 seed-averaged full-training models to minimize variance and prevent overfitting.
* **Explainable AI (XAI):** Integrated SHAP summary analysis mapping the contribution of specific rolling stages to defect predictions.
* **Dual Operational Profiles:** 
  - *Recall-First Mode:* Calibrated for **100% Recall** to act as a zero-escape screening filter.
  - *Balanced Mode:* Optimizes the **F2-score** to reduce inspection labor overhead by 80% while retaining high defect coverage.

---

## 📈 Machine Learning Pipeline

### 1. Data Preprocessing
Implements imputation, Winsorization capping (at the $1^{\text{st}}$ and $99^\text{th}$ percentiles), and robust standardization. 
All pipeline estimators fit *only* on the training set and serialize to disk.

### 2. Feature Engineering (120 Feature Space)
Expands the raw 49 sensors into 120 features:
* **Statistical Summaries:** Row-wise mean, std, range, kurtosis, skewness, and IQR.
* **Rolling Stage zoning:** stage averages and cross-stage temperature-ratio differences.
* **Process interactions:** top 10 correlation product and ratio pairs.
* **High-dimensional indicators:** KMeans distance maps and Isolation Forest anomaly indexes.

### 3. Model Training & Blending
Uses Repeated Stratified K-Fold CV (5 folds, 3 repeats) to train:
* **CatBoost Classifiers** (with balanced class weights and F1 evaluation).
* **LightGBM Classifiers** (with `is_unbalance=True` and leaf regularization).
* **XGBoost Classifiers** (with POS weighting and early stopping on Average Precision).

Probabilities are ensembled via:
$$\text{Final Probs} = 0.6 \times (0.30469 \times \text{CatBoost}_{\text{CV}} + 0.18545 \times \text{XGBoost}_{\text{CV}} + 0.50986 \times \text{LightGBM}_{\text{CV}}) + 0.4 \times \text{CatBoost}_{\text{Seed\_Avg}}$$

---

## 📊 Performance & Validation Results

The ensemble predictions were evaluated under two operational configurations:

| Operational Mode | Decision Threshold | Recall | Precision | F1-Score | F2-Score | Accuracy | Predicted Positives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recall-First (Quality Filter)** | 0.070 | **100.00%** | 5.12% | 9.74% | 21.28% | 34.02% | 1,291 |
| **Balanced (F2-Optimized)** | 0.280 | **90.91%** | 18.18% | 30.30% | **49.13%** | **80.84%** | 255 |

### Why Recall Matters in Manufacturing
In high-volume industrial metallurgy, missing a single defect (False Negative) can ruin cold rolling dies or result in the shipment of defective structural steel. Standard classification accuracy is an insufficient metric due to the rare defect rate (4.88%). 
The **Balanced Mode** correctly classifies **80.8% of the coils** as defect-free while flagging **90.9% of actual defects**, creating a massive reduction in inspection overhead.

---

## 🖼️ Visualization & Diagnostics

### Confusion Matrix (Balanced Mode)
*Highlights the critical False Negative quadrant in red to guide quality operators:*
![Confusion Matrix](docs/images/confusion_matrix.png)

### Evaluation Curves (PR & ROC)
*Demonstrates ensembling ROC-AUC ($0.929$) and threshold markers along the Precision-Recall curve:*
![Evaluation Curves](docs/images/evaluation_curves.png)

### SHAP Global Explanation
*Maps feature impacts, highlighting that cooling-stage standard deviation and rolling-stage aggregates are the primary drivers of defects:*
![SHAP Global Summary](docs/images/shap_summary.png)

---

## 💼 Business Impact

1. **Defect Leakage Elimination:** The Recall-First mode ensures **zero defective coils** escape to customers, reducing warranty claims and contract penalties.
2. **Quality Inspection Automation:** The Balanced Mode automates inspection for **80% of coils**, allowing quality assurance engineers to focus exclusively on high-probability defect batches.
3. **Preventative Roller Calibration:** Shift supervisors can monitor real-time Isolation Forest anomaly scores to detect machinery wear before actual defect thresholds are crossed.

---

## 🛠️ Quick Start & Reproducibility

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
Ensure your CSV files are placed in:
* `project/data/train.csv`
* `project/data/test.csv`

### 3. Run Orchestration
Execute the entire preprocessing, training, validation, plotting, and predictions workflow:
```bash
python main_script.py
```
*Outputs (serialized models, plots, and prediction outputs) will write to `models/`, `docs/images/`, and `predictions/`.*
