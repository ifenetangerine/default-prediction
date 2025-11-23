# Slides — Loan Default Prediction (2–3 min)
---
## Slide 1 — Problem & Dataset
**Problem:** Predict whether a borrower will experience serious delinquency within 2 years.  
**Dataset:** "Give Me Some Credit" (Kaggle), ~150k rows (training file subset).

---
## Slide 2 — Approach
- Quick EDA & feature cleaning (median imputation, scaling)
- Baseline: Logistic Regression
- Stronger models: Random Forest, XGBoost
- Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix

---
## Slide 3 — Key Results (example)
- Logistic Regression — ROC-AUC: 0.74
- Random Forest — ROC-AUC: 0.80
- XGBoost — ROC-AUC: 0.82
**Takeaway:** Tree-based models outperform linear baseline. XGBoost provides best balance of precision & recall.

---
## Slide 4 — Next Steps
- Hyperparameter tuning (GridSearch / Optuna)
- Calibrate probabilities (Platt scaling / isotonic)
- Generate SHAP explanations for feature-level interpretability
- Productionize: CI, model monitoring, drift detection, and containerized dashboard
