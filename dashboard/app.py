"""
Simple Dash app to compare trained models.
Run with: python app.py
Ensure models are trained and saved in ../models/
"""
import os
import joblib
import pandas as pd
from dash import Dash, html, dcc, Input, Output, State
import plotly.graph_objs as go
from src.data_loader import load_data
from src.preprocessing import basic_preprocess
from src.evaluate import evaluate_classification
from sklearn.metrics import roc_curve, auc, confusion_matrix

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_DIR = os.path.abspath(MODEL_DIR)

app = Dash(__name__)
app.layout = html.Div([
    html.H2("Loan Default — Model Comparison Dashboard"),
    html.Div([
        html.Button("Load & Evaluate Models", id="load-btn"),
        dcc.Dropdown(id="model-dropdown", options=[
            {"label":"Logistic Regression","value":"logistic"},
            {"label":"Random Forest","value":"rf"},
            {"label":"XGBoost","value":"xgb"}
        ], value="logistic"),
    ]),
    html.Div(id="metrics-output"),
    dcc.Graph(id="roc-curve"),
    dcc.Graph(id="confusion-plot")
])

def load_models():
    models = {}
    if not os.path.exists(MODEL_DIR):
        return models
    for fname in os.listdir(MODEL_DIR):
        if fname.endswith(".joblib"):
            key = fname.replace(".joblib","")
            models[key] = joblib.load(os.path.join(MODEL_DIR, fname))
    return models

@app.callback(
    Output("metrics-output", "children"),
    Output("roc-curve", "figure"),
    Output("confusion-plot", "figure"),
    Input("load-btn", "n_clicks"),
    State("model-dropdown", "value")
)
def evaluate(n_clicks, selected_model):
    if not n_clicks:
        return "Click 'Load & Evaluate Models' to start.", {}, {}
    # load data
    try:
        df = load_data(os.path.join(os.path.dirname(__file__), "..", "data", "cs-training.csv"))
    except Exception as e:
        return f"Error loading data: {e}", {}, {}
    X, y, imputer, scaler = basic_preprocess(df)
    # load models
    models = load_models()
    if selected_model not in models:
        return f"Model '{selected_model}' not found in models/ — run src/train.py first.", {}, {}
    model = models[selected_model]
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:,1]
    else:
        y_prob = None
    y_pred = model.predict(X)
    metrics = evaluate_classification(y, y_pred, y_prob)
    metrics_text = html.Ul([html.Li(f"{k}: {v}") for k,v in metrics.items()])
    # ROC
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y, y_prob)
        roc_auc = auc(fpr, tpr)
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={roc_auc:.3f}"))
        roc_fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    else:
        roc_fig = {}
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    cm_fig = go.Figure(data=go.Heatmap(z=cm, x=["Pred 0","Pred 1"], y=["Actual 0","Actual 1"], text=cm, texttemplate="%{text}"))
    cm_fig.update_layout(title="Confusion Matrix")
    return metrics_text, roc_fig, cm_fig

if __name__ == "__main__":
    app.run_server(debug=True, port=8050)
