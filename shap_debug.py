# shap_debug.py
import os, pickle, numpy as np, pandas as pd
from src.explainability import ModelExplainer

MODELS_DIR = "models"
DATA_DIR = "data"
dataset = "uci"

model = pickle.load(open(os.path.join(MODELS_DIR, f"{dataset}_best_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(MODELS_DIR, f"{dataset}_scaler.pkl"), "rb"))
feat = pickle.load(open(os.path.join(MODELS_DIR, f"{dataset}_feature_columns.pkl"), "rb"))
X_bg_path = os.path.join(MODELS_DIR, f"{dataset}_X_background.pkl")
X_bg = pickle.load(open(X_bg_path, "rb")) if os.path.exists(X_bg_path) else None

# build a single sample (from data/ or mean)
csv_candidates = [os.path.join("data", f) for f in os.listdir("data") if dataset in f]
if csv_candidates:
    df = pd.read_csv(csv_candidates[0])
    # best-effort coerce: lower-case mapping, etc. (mimic app coerce)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip().str.lower().map({"male":"1","female":"0"}).astype(float, errors='ignore')
    # ensure cols
    for c in feat:
        if c not in df.columns: df[c] = 0
    df = df[feat].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X_raw = df.values[:5]
else:
    mu = np.array(getattr(scaler, "mean_", np.zeros(len(feat))))
    X_raw = np.tile(mu.reshape(1,-1), (5,1))

# scale
try:
    X_scaled = scaler.transform(X_raw)
except Exception:
    X_scaled = X_raw

expl = ModelExplainer(model, X_bg if X_bg is not None else X_scaled[:50], feat)
print("Explainer type:", type(expl.explainer))
raw = expl.explainer.shap_values(X_scaled[:1])
print("raw type:", type(raw))
try:
    import numpy as np
    print("np.array(raw).shape:", np.array(raw).shape)
except Exception as e:
    print("could not cast to np array:", e)
print("raw repr:", repr(raw)[:500])
