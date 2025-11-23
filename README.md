# Loan Default Prediction — One-day ML Project (Give Me Some Credit)

## Overview
End-to-end ML pipeline built for the "Give Me Some Credit" loan default dataset.
This repo includes:
- EDA notebook
- Modeling notebook
- Data loading & preprocessing scripts
- Training & evaluation scripts (Logistic Regression, Random Forest, XGBoost)
- A simple Plotly Dash dashboard for model comparison
- Slides (Markdown) you can present in interviews

## Quick start
1. Download the dataset `cs-training.csv` from Kaggle (Give Me Some Credit) and place it under `data/` in the project root.
2. Create a Python venv and install dependencies:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
3. Run EDA and modeling notebooks (or the scripts in `src/`).
4. Launch the dashboard:
```bash
python dashboard/app.py
```

## File structure
```
loan_default_project/
  ├── data/ (place cs-training.csv here)
  ├── notebooks/
  │    ├── 01_eda.ipynb
  │    └── 02_modeling.ipynb
  ├── dashboard/
  │    └── app.py
  ├── src/
  │    ├── data_loader.py
  │    ├── preprocessing.py
  │    ├── train.py
  │    └── evaluate.py
  ├── requirements.txt
  └── slides.md
```

## Notes
- The code expects the Kaggle `cs-training.csv` file (header included). See the dataset README for column definitions.
- XGBoost is optional but recommended for best performance.
