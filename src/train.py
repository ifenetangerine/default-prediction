"""
train.py

Train baseline models and save results.
"""
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBClassifier

from preprocessing import basic_preprocess
from data_loader import load_data
from evaluate import evaluate_classification

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def train_and_evaluate(path="data/cs-training.csv", random_state=42):
    df = load_data(path)
    X, y, imputer, scaler = basic_preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)
    results = {}
    # Logistic Regression baseline
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    results["logistic"] = {"model": lr}
    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=random_state)
    rf.fit(X_train, y_train)
    results["rf"] = {"model": rf}
    # XGBoost
    try:
        xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=random_state)
        xgb.fit(X_train, y_train)
        results["xgb"] = {"model": xgb}
    except Exception as e:
        print("XGBoost training failed:", e)
    # Evaluate
    for name, info in results.items():
        y_pred = info["model"].predict(X_test)
        metrics = evaluate_classification(y_test, y_pred, y_prob=(info["model"].predict_proba(X_test)[:,1] if hasattr(info["model"],"predict_proba") else None))
        info["metrics"] = metrics
        print(f"Model: {name} ->", metrics)
        # save model
        joblib.dump(info["model"], os.path.join(MODEL_DIR, f"{name}.joblib"))
    # Save transformers
    joblib.dump(imputer, os.path.join(MODEL_DIR, "imputer.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    print("Models and transformers saved to", MODEL_DIR)
    return results

if __name__ == "__main__":
    train_and_evaluate()
