# CM2604 Machine Learning - Coursework Part 01: Telco Customer Churn

Binary classification (churn vs. stay) with **KNN**, **Logistic Regression** and **Random Forest**.

## Contents
- `churn_pipeline.py` - full pipeline: cleaning, EDA, feature engineering, preprocessing, tuning, evaluation, fairness audit
- `telco.csv` - Telco Customer Churn dataset (7,043 rows, 21 columns)
- `figures/` - all generated plots
- `results/` - metrics (CSV/JSON): test metrics, CV metrics, best hyper-parameters, fairness audit

## Run
```bash
pip install -r requirements.txt
python churn_pipeline.py      # ~3 minutes on a single CPU core
```
Random seed is fixed (42) so results are reproducible.

## Experimental settings
1. **Baseline** - default hyper-parameters, no imbalance handling
2. **Tuned** - 5-fold stratified CV tuning (F1 of churn class) + imbalance handling (SMOTE for KNN, class weights for LR/RF); decision threshold for the final model chosen on out-of-fold training predictions
