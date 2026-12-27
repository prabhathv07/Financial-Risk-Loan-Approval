# Loan Approval Prediction — Financial Risk Management

> Loan approval modeling with 5 classical ML models + an Artificial Neural Network in the notebook, plus a leakage-safe XGBoost benchmark with SHAP interpretability.

![Python](https://img.shields.io/badge/Python-3.12.4-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Benchmark-337AB7)
![TensorFlow](https://img.shields.io/badge/TensorFlow-ANN-FF6F00?logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

Financial institutions process thousands of loan applications daily. Manual review is slow, inconsistent, and prone to human bias. This project builds and compares multiple machine learning models to automate loan approval decisions based on applicant demographics, financial history, and credit behavior.

The core challenge: an imbalanced synthetic dataset where only **23.9% of applications are approved**. The original notebook explores SMOTE, while the newer `benchmark_xgboost.py` provides the rigorous comparison: preprocessing inside scikit-learn Pipelines, stratified splitting, training-only cross-validation, class weighting instead of SMOTE, and explicit exclusion of the post-outcome `RiskScore` leakage column.

**Key benchmark result:** On the held-out 4,000-row test split, XGBoost reached **ROC-AUC 0.9923, PR-AUC 0.9785, and F1 0.9050**. Logistic regression was stronger on this synthetic, rule-generated target (ROC-AUC 0.9948, PR-AUC 0.9844, F1 0.9227), so XGBoost is not presented as the automatic winner. See [the leakage caveat](#important-note-on-leakage-and-synthetic-metrics).

---

## Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Financial Risk for Loan Approval](https://www.kaggle.com/datasets/lorenzozoppelletto/financial-risk-for-loan-approval?select=Loan.csv) |
| File | `Loan.csv` |
| Rows | 20,000 |
| Columns in file | 36, including target and `RiskScore` |
| Benchmark features used | 33 after excluding target, `RiskScore`, and `ApplicationDate` |
| Target | `LoanApproved` (0 = Rejected, 1 = Approved) |
| Class distribution | 76.1% Rejected / 23.9% Approved |

### Key Features

| Category | Features |
|---|---|
| Demographic | Age, MaritalStatus, NumberOfDependents, EducationLevel, EmploymentStatus |
| Financial | AnnualIncome, MonthlyIncome, NetWorth, DebtToIncomeRatio, CreditCardUtilizationRate |
| Credit history | CreditScore, BankruptcyHistory, PreviousLoanDefaults, PaymentHistory, LengthOfCreditHistory |
| Loan details | LoanAmount, LoanDuration, LoanPurpose, InterestRate, RiskScore |

---

## Architecture

```
Raw Data (20,000 rows, 36 columns including target)
         │
         ▼
Notebook preprocessing (exploratory)
  ├── Handle missing values (none present in this dataset)
  ├── Remove duplicates (none found)
  ├── Label-encode categorical variables
  └── Standardize numerical features (StandardScaler)
         │
         ▼
Exploratory Data Analysis
  ├── Distribution plots & histograms for all features
  ├── Correlation heatmap of key financial features
  ├── Target class distribution
  ├── CreditScore vs InterestRate scatter plot
  ├── AnnualIncome vs LoanAmount analysis
  └── Outlier detection (boxplots + IQR method)
         │
         ▼
Class Imbalance Detected (76.1% Rejected / 23.9% Approved)
         │
         ▼
Notebook SMOTE exploration
  └── Applied after split, then reused for CV (leakage-affected)
         │
         ▼
Notebook models
  ├── Logistic Regression, Decision Tree, Random Forest, SVM, KNN
  └── Artificial Neural Network (TensorFlow/Keras)

Leakage-safe benchmark (`benchmark_xgboost.py`)
  ├── Exclude RiskScore (post-outcome leakage) and ApplicationDate
  ├── Stratified 16,000 train / 4,000 test split
  ├── Imputation + one-hot encoding + scaling inside each Pipeline
  ├── Logistic Regression vs Random Forest vs XGBoost
  ├── 5-fold stratified CV on the training split only
  └── ROC-AUC, PR-AUC, precision/recall/F1, confusion matrix,
      Brier score, calibration error, feature importance, and SHAP
```

---

## Approach

### 1. Preprocessing

- **Missing values:** None present — no imputation needed.
- **Duplicates:** Zero duplicates found (`df.duplicated().sum() == 0`).
- **Notebook encoding/scaling:** The exploratory notebook label-encodes categorical variables and scales before splitting. That is useful for exploration but is not the leakage-safe evaluation protocol.
- **Benchmark encoding/scaling:** `benchmark_xgboost.py` uses median/most-frequent imputation, one-hot encoding with `handle_unknown="ignore"`, and numeric scaling inside each model Pipeline, so preprocessing is fitted only on training folds.
- **Outliers:** Detected via boxplots and IQR method. Retained intentionally — high-income edge cases are valid real-world applicants.

### 2. Handling Class Imbalance

The dataset is severely imbalanced: 76.1% rejected, 23.9% approved. Without correction, models learn to predict "rejected" for everything and still appear 76% accurate.

**Notebook exploration:** SMOTE (Synthetic Minority Over-sampling Technique) from `imbalanced-learn` was applied after the train/test split. However, the notebook then cross-validates on the already-resampled training data, so synthetic samples can leak across CV folds.

**Benchmark approach:** No SMOTE. Logistic regression uses `class_weight="balanced"`, Random Forest uses `class_weight="balanced_subsample"`, and XGBoost uses `scale_pos_weight=3.1841` (12,176 rejected / 3,824 approved in the training split). This keeps every validation and test row real and untouched.

### 3. Models

| Model | Why It Was Included |
|---|---|
| Logistic Regression | Interpretable linear baseline; coefficients via `statsmodels` for statistical significance |
| Decision Tree | Transparent, rule-based — shows exact decision logic |
| Random Forest | Handles non-linear relationships, robust to outliers, strong ensemble performance |
| SVM | Effective for high-dimensional spaces; tests margin-based classification |
| KNN | Distance-based baseline; tests local neighborhood assumptions |
| Neural Network (ANN) | Captures complex non-linear interactions between financial features |
| XGBoost | Gradient-boosted trees benchmarked against logistic regression and Random Forest under the leakage-safe protocol |

**Hyperparameter tuning:** The notebook uses default classical-model settings; it does not run `GridSearchCV`. The XGBoost benchmark uses fixed, documented settings (400 trees, learning rate 0.05, max depth 4, subsample 0.9, column subsample 0.9) rather than tuning on the test set.

### 4. Artificial Neural Network

Built with TensorFlow/Keras:

| Layer | Units | Activation |
|---|---|---|
| Dense 1 | 10 | ReLU + L2 regularization |
| Dense 2 | 15 | Tanh |
| Dense 3 | 10 | SiLU |
| Dense 4 | 7 | Tanh |
| Dense 5 | 5 | ELU |
| Dense 6 | 3 | ReLU |
| Output | 1 | Sigmoid |

- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Epochs:** 10 &nbsp;|&nbsp; **Batch Size:** 32
- Evaluated with classification report and confusion matrix

### 5. Interpretability — XGBoost importance and SHAP

The benchmark reports XGBoost gain-based feature importance and mean absolute TreeSHAP values on a fixed 1,000-row sample from the held-out test split. The strongest SHAP features were `TotalDebtToIncomeRatio`, `InterestRate`, `MonthlyIncome`, `LengthOfCreditHistory`, and `NetWorth`. These describe the fitted model on synthetic data; they are not causal effects.

---

## Results

### Leakage-safe XGBoost benchmark (held-out test, threshold = 0.50)

Generated artifacts: [`results/xgboost_benchmark.md`](results/xgboost_benchmark.md) and [`results/xgboost_benchmark.json`](results/xgboost_benchmark.json).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier | ECE | Confusion matrix (TN, FP, FN, TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.9948 | 0.9844 | 0.8766 | 0.9738 | 0.9227 | 0.0292 | 0.0295 | (2913, 131, 25, 931) |
| Random Forest | 0.9792 | 0.9441 | 0.8761 | 0.8358 | 0.8555 | 0.0526 | 0.0506 | (2931, 113, 157, 799) |
| XGBoost | 0.9923 | 0.9785 | 0.8583 | 0.9571 | 0.9050 | 0.0349 | 0.0378 | (2893, 151, 41, 915) |

Training-split 5-fold CV agreed with the test ranking: XGBoost ROC-AUC 0.9917 ± 0.0019, PR-AUC 0.9758 ± 0.0054, F1 0.9025 ± 0.0068, and Brier 0.0353 ± 0.0031. Logistic regression remained best on ranking, F1, and calibration. That is plausible here because the synthetic approval label is generated by a mostly additive scoring rule, which a linear model can approximate well. XGBoost clearly beat Random Forest, but the honest model-selection conclusion is: **prefer logistic regression for this dataset unless a later, properly nested tuning study or external validation changes the ranking**.

Class weighting also has a calibration cost. At the 0.50 threshold all three models favor recall over precision, and XGBoost's expected calibration error was 0.0378. Before using probabilities for lending decisions, the threshold and calibration method should be selected on validation data with explicit false-approval/false-rejection costs.

### XGBoost SHAP summary (top 5)

Mean absolute TreeSHAP values on 1,000 held-out test rows:

| Rank | Feature | Mean \|SHAP\| |
|---:|---|---:|
| 1 | TotalDebtToIncomeRatio | 2.1740 |
| 2 | InterestRate | 1.5522 |
| 3 | MonthlyIncome | 1.3762 |
| 4 | LengthOfCreditHistory | 0.6929 |
| 5 | NetWorth | 0.6529 |

### Original notebook results (exploratory, leakage-affected)

The stored notebook outputs are not 100% for every model, and they include `RiskScore`, so they should not be compared directly with the benchmark above.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.99950 | 0.9979 | 1.0000 | 0.9990 |
| Decision Tree | 0.99175 | 0.9802 | 0.9854 | 0.9828 |
| Random Forest | 0.99000 | 0.9751 | 0.9833 | 0.9792 |
| SVM | 0.99900 | 0.9990 | 0.9969 | 0.9979 |
| KNN | 0.92400 | 0.7712 | 0.9697 | 0.8591 |
| Neural Network (ANN) | 0.99825 | 1.00* | 1.00* | 1.00* |

\*ANN precision/recall/F1 are rounded values from the notebook classification report. ROC-AUC was not computed in the notebook.

---

## Important Note on Leakage and Synthetic Metrics

The Kaggle generator calculates `RiskScore` after `LoanApproved` and multiplies the score by 0.8 for approved applicants. Including `RiskScore` therefore leaks the outcome into the features and explains much of the notebook's near-perfect performance. The benchmark excludes it, along with the sequential synthetic `ApplicationDate`.

Other limitations:

- **Synthetic rule-generated target:** 20,000 rows are enough for a stable benchmark on this file, but the approval rule is artificial and mostly additive. Results do not estimate real lender performance.
- **Derived pricing features:** `InterestRate`, `MonthlyLoanPayment`, and `TotalDebtToIncomeRatio` are retained because they can be known from quoted loan terms before a decision. If a real workflow sets pricing after approval, they must be removed or replaced with pre-decision values.
- **No external or time-based validation:** `ApplicationDate` runs sequentially from 2018 to 2072, so it cannot support a realistic temporal split.
- **Fairness and credit-risk caveat:** Features such as age, marital status, education, employment, and home ownership can proxy for protected characteristics. This project does not establish fair-lending compliance, adverse-action reason quality, or suitability for real credit decisions. A production system would need legal/compliance review, subgroup error analysis, calibration monitoring, and human oversight.
- **Probability use:** Ranking metrics are strong, but class weighting shifts probabilities. Brier score and calibration error must be checked before interpreting outputs as approval probabilities.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.12.4 |
| Data handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| ML models | Scikit-learn (RandomForest, SVM, KNN, LogisticRegression, DecisionTree, Pipeline, ColumnTransformer) |
| Gradient boosting | XGBoost (`XGBClassifier`, histogram tree method) |
| Statistical regression | Statsmodels |
| Class imbalance | Notebook: Imbalanced-learn SMOTE; benchmark: class weights / `scale_pos_weight` |
| Neural network | TensorFlow / Keras |
| Interpretability | SHAP TreeExplainer for the XGBoost benchmark |
| Tests | Pytest |
| Development | Jupyter Notebook, Google Colab |

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/prabhathv07/Financial-Risk-Loan-Approval.git
cd Financial-Risk-Loan-Approval
```

Download `Loan.csv` from [Kaggle](https://www.kaggle.com/datasets/lorenzozoppelletto/financial-risk-for-loan-approval?select=Loan.csv) and place it in the project directory. The CSV is git-ignored and is not committed to this repository.

Run the leakage-safe XGBoost benchmark:

```bash
python -m pip install -r requirements-benchmark.txt
python benchmark_xgboost.py --data Loan.csv
python -m pytest -q
```

This regenerates `results/xgboost_benchmark.json` and `results/xgboost_benchmark.md`. Use `--no-shap` to skip the SHAP summary.

Run the original exploratory notebook, including the TensorFlow/Keras ANN:

```bash
python -m pip install -r requirements.txt
jupyter notebook Loan_Approval_Project.ipynb
```

The notebook loads `/content/Loan.csv` (the Google Colab path), so update that path if running locally.

---

## What I'd Do Next

- **Validate on external data** — Test on a real-world loan dataset from a different source to assess true generalization beyond this synthetic Kaggle dataset.
- **Nested tuning study** — Tune XGBoost and logistic regression with nested CV, then compare calibration-aware metrics rather than selecting on the held-out test split.
- **Threshold and calibration policy** — Choose the operating threshold from validation data using explicit false-approval/false-rejection costs; evaluate Platt/isotonic calibration fitted only on validation folds.
- **Fairness audit** — Measure subgroup approval, false-positive, false-negative, and calibration differences before considering any real lending use.
- **Deploy as API** — Only after external validation and compliance review, wrap the selected model in a FastAPI service with input validation, audit logging, and human review.
- **Monitor for drift** — Track feature drift, approval-rate drift, calibration, and delayed repayment outcomes after deployment.

---

## Author

**Prabhath Vinay Vipparthi**
MS Data Science — New Jersey Institute of Technology (May 2026)
[GitHub](https://github.com/prabhathv07) · [LinkedIn](https://www.linkedin.com/in/prabhath-vipparthi-90544b225/)
