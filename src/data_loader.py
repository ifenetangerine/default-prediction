"""
data_loader.py

Functions to load the "Give Me Some Credit" cs-training.csv dataset.
"""
import pandas as pd
import os

def load_data(path="data/cs-training.csv"):
    """
    Expects path to cs-training.csv (Kaggle). Returns pandas DataFrame.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Please download from Kaggle and place it there.")
    df = pd.read_csv(path)
    # The Kaggle file has an index column name 'Unnamed: 0' or similar - drop if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df

if __name__ == "__main__":
    df = load_data()
    print("Loaded:", df.shape)
    print(df.head())
