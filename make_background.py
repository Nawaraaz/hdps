# make_background.py
import os, pickle
import pandas as pd
import numpy as np

MODELS_DIR = "models"
DATA_DIR = "data"
dataset = "uci"   # change to 'framingham' as needed

# load artifacts
feat = pickle.load(open(os.path.join(MODELS_DIR, f"{dataset}_feature_columns.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(MODELS_DIR, f"{dataset}_scaler.pkl"), "rb"))
enc_path = os.path.join(MODELS_DIR, f"{dataset}_encoders.pkl")
encoders = pickle.load(open(enc_path, "rb")) if os.path.exists(enc_path) else None

# load a candidate CSV (you have data/uci_heart.csv)
csv_candidates = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if dataset in f]
if not csv_candidates:
    raise SystemExit("No CSV found in data/ folder for dataset.")
df = pd.read_csv(csv_candidates[0])

# best-effort mapping — similar to app's coerce_impute_reorder:
def map_common_strings(series):
    if series.dtype == object:
        s = series.astype(str).str.strip().str.lower()
        if s.isin(["male","female","m","f"]).any():
            return s.map({"male":1,"m":1,"female":0,"f":0})
        if s.isin(["yes","no","y","n","true","false"]).any():
            return s.map({"yes":1,"y":1,"true":1,"no":0,"n":0,"false":0})
        cleaned = series.astype(str).str.replace(",", "").str.replace(" ", "")
        return pd.to_numeric(cleaned, errors="coerce")
    return series

# apply encoders if any
if encoders:
    for col, enc in (encoders.items() if isinstance(encoders, dict) else []):
        if col in df.columns:
            try:
                df[col] = enc.transform(df[col].astype(str))
            except Exception:
                if isinstance(enc, dict):
                    df[col] = df[col].astype(str).map(enc)

# convert object columns
for c in df.columns:
    if df[c].dtype == object:
        df[c] = map_common_strings(df[c])

# ensure columns exist and in order
for c in feat:
    if c not in df.columns:
        df[c] = np.nan
df = df[feat]
df = df.apply(pd.to_numeric, errors="coerce")
df = df.fillna(df.median()).fillna(0.0)

# pick up to 200 rows
X_raw = df.head(200).values.astype(float)
# scale
try:
    X_bg = scaler.transform(X_raw)
except Exception as e:
    print("Scaler.transform failed, saving unscaled background instead:", e)
    X_bg = X_raw

# save
with open(os.path.join(MODELS_DIR, f"{dataset}_X_background.pkl"), "wb") as f:
    pickle.dump(X_bg, f)
print("Saved background:", os.path.join(MODELS_DIR, f"{dataset}_X_background.pkl"), "shape:", X_bg.shape)
