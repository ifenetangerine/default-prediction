"""
preprocessing.py

Simple preprocessing: imputation, feature engineering, and scaling.
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def basic_preprocess(df, target="SeriousDlqin2yrs"):
    """
    - Drops rows with missing target
    - Imputes missing numerical values with median
    - Scales numerical features with StandardScaler
    - Returns X, y, and the fitted transformers (imputer, scaler)
    """
    df = df.copy()
    if target not in df.columns:
        raise ValueError(f"Target column {target} not found in dataframe.")
    df = df.dropna(subset=[target])
    y = df[target].astype(int)
    X = df.drop(columns=[target])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    imputer = SimpleImputer(strategy="median")
    X_num = pd.DataFrame(imputer.fit_transform(X[numeric_cols]), columns=numeric_cols, index=X.index)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_num), columns=numeric_cols, index=X.index)
    return X_scaled, y, imputer, scaler

if __name__ == "__main__":
    import sys
    from data_loader import load_data
    df = load_data(sys.argv[1] if len(sys.argv)>1 else "data/cs-training.csv")
    X,y,imputer,scaler = basic_preprocess(df)
    print("X shape:", X.shape)
