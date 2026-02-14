#!/usr/bin/env python3
"""
inspect_models.py

Robust inspector for saved model artifacts (models/, scaler, feature_columns, encoders, metadata).
Usage:
    python3 inspect_models.py --dataset uci framingham
Outputs:
    - model_report_<dataset>.json
    - console diagnostic prints
"""

import os
import sys
import argparse
import json
import pickle
import glob
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# try to import ModelExplainer for SHAP test (optional)
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
try:
    from explainability import ModelExplainer  # optional user-provided class
    _HAS_MODEL_EXPLAINER = True
except Exception:
    ModelExplainer = None
    _HAS_MODEL_EXPLAINER = False

# ---------------------- Utilities ----------------------
def safe_load_pickle(path: str) -> Tuple[Optional[Any], Optional[str]]:
    """
    Try load a pickle file. Return (obj, None) on success or (None, error_msg) on failure.
    """
    if not os.path.exists(path):
        return None, f"File not found: {path}"
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return obj, None
    except Exception as e:
        return None, f"Failed to load pickle {path}: {e}"

def find_data_file_for(dataset_name: str) -> Optional[str]:
    candidates = glob.glob(os.path.join("data", f"*{dataset_name}*.csv")) + \
                 glob.glob(os.path.join("data", f"*{dataset_name}*/*.csv"))
    return candidates[0] if candidates else None

def map_common_strings(series: pd.Series) -> pd.Series:
    """Best-effort map of textual values to numeric (male/female, yes/no) or numeric-like strings."""
    if series.dtype == object:
        s = series.astype(str).str.strip()
        lower = s.str.lower()
        if lower.isin(["male", "female", "m", "f"]).any():
            return lower.map({"male": 1, "m": 1, "female": 0, "f": 0})
        if lower.isin(["yes", "no", "y", "n", "true", "false"]).any():
            return lower.map({"yes": 1, "y": 1, "true": 1, "no": 0, "n": 0, "false": 0})
        cleaned = s.str.replace(",", "").str.replace(" ", "")
        return pd.to_numeric(cleaned, errors="coerce")
    return series

def coerce_impute_reorder(df: pd.DataFrame, feature_columns: List[str],
                          scaler: Optional[Any] = None, encoders: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Convert df to numeric matrix aligned with feature_columns:
      - apply encoders (best-effort)
      - map common string categories
      - ensure all columns present (fill NaN)
      - coerce to numeric and impute using scaler.mean_ if consistent else median
      - returns df with columns in feature_columns order
    """
    df2 = df.copy()

    # apply saved encoders if provided (best-effort)
    if encoders and isinstance(encoders, dict):
        for col, enc in encoders.items():
            if col not in df2.columns:
                continue
            try:
                df2[col] = enc.transform(df2[col].astype(str))
            except Exception:
                if isinstance(enc, dict):
                    df2[col] = df2[col].astype(str).map(enc)
                else:
                    # fallback - ignore
                    pass

    # map common strings
    for col in df2.columns:
        if df2[col].dtype == object:
            try:
                df2[col] = map_common_strings(df2[col])
            except Exception:
                pass

    # ensure features exist
    for col in feature_columns:
        if col not in df2.columns:
            df2[col] = np.nan

    # select & coerce
    df2 = df2[feature_columns]
    df2 = df2.apply(pd.to_numeric, errors="coerce")

    # impute using scaler.mean_ if available and length matches
    if scaler is not None and hasattr(scaler, "mean_"):
        try:
            mean_arr = np.asarray(getattr(scaler, "mean_"))
            if mean_arr.ndim == 1 and mean_arr.shape[0] == len(feature_columns):
                for i, c in enumerate(feature_columns):
                    if df2[c].isna().any():
                        df2[c].fillna(float(mean_arr[i]), inplace=True)
            else:
                # fallback to median
                for c in feature_columns:
                    if df2[c].isna().any():
                        df2[c].fillna(df2[c].median(skipna=True), inplace=True)
        except Exception:
            for c in feature_columns:
                if df2[c].isna().any():
                    df2[c].fillna(df2[c].median(skipna=True), inplace=True)
    else:
        for c in feature_columns:
            if df2[c].isna().any():
                df2[c].fillna(df2[c].median(skipna=True), inplace=True)

    df2 = df2.fillna(0.0)
    return df2

# ---------------------- Inspector ----------------------
def inspect_dataset(dataset_name: str, models_dir: str = "models", data_dir: str = "data") -> Dict:
    report: Dict[str, Any] = {"dataset": dataset_name, "errors": [], "warnings": [], "info": {}}

    # 1) feature_columns
    feat_path = os.path.join(models_dir, f"{dataset_name}_feature_columns.pkl")
    if not os.path.exists(feat_path):
        report["errors"].append(f"Missing feature columns pickle: {feat_path}")
        print("[ERROR]", report["errors"][-1])
        return report
    fc_obj, err = safe_load_pickle(feat_path)
    if err:
        report["errors"].append(err)
        print("[ERROR]", err)
        return report
    feature_columns = list(fc_obj)
    report["info"]["feature_columns"] = feature_columns
    report["info"]["n_features"] = len(feature_columns)
    print("feature_columns len:", len(feature_columns))

    # 2) model load
    model_paths = [
        os.path.join(models_dir, f"{dataset_name}_best_model.pkl"),
        os.path.join(models_dir, f"{dataset_name}_model.pkl"),
        os.path.join(models_dir, f"{dataset_name}_best.pkl")
    ]
    model_loaded = None
    model_errs = []
    for p in model_paths:
        if os.path.exists(p):
            obj, err = safe_load_pickle(p)
            if err:
                model_errs.append(err)
            else:
                model_loaded = obj
                model_file_used = p
                break
    if model_loaded is None:
        report["errors"].append("Model file not found or failed to load. Tried: " + ", ".join(model_paths))
        report["errors"].extend(model_errs)
        print("[ERROR] Model not loaded:", report["errors"][-1])
        return report

    report["info"]["model_file"] = model_file_used
    report["info"]["model_type"] = type(model_loaded).__name__
    report["info"]["has_predict_proba"] = hasattr(model_loaded, "predict_proba")
    report["info"]["has_feature_importances_"] = hasattr(model_loaded, "feature_importances_")
    report["info"]["n_features_in_"] = getattr(model_loaded, "n_features_in_", None)
    report["info"]["feature_names_in_"] = getattr(model_loaded, "feature_names_in_", None)
    print("model type:", report["info"]["model_type"])
    print("has predict_proba:", report["info"]["has_predict_proba"])
    print("n_features_in_:", report["info"]["n_features_in_"])

    # 3) scaler
    scaler_path = os.path.join(models_dir, f"{dataset_name}_scaler.pkl")
    scaler = None
    if os.path.exists(scaler_path):
        scaler_obj, err = safe_load_pickle(scaler_path)
        if err:
            report["warnings"].append(err)
            print("[WARN] scaler load:", err)
        else:
            scaler = scaler_obj
            # safe shape checks
            mean_attr = getattr(scaler, "mean_", None)
            scale_attr = getattr(scaler, "scale_", None)
            var_attr = getattr(scaler, "var_", None)
            try:
                report["info"]["scaler_mean_shape"] = tuple(np.asarray(mean_attr).shape) if mean_attr is not None else None
            except Exception as e:
                report["warnings"].append(f"Could not get scaler.mean_ shape: {e}")
            try:
                report["info"]["scaler_scale_shape"] = tuple(np.asarray(scale_attr).shape) if scale_attr is not None else None
            except Exception as e:
                report["warnings"].append(f"Could not get scaler.scale_ shape: {e}")
            try:
                report["info"]["scaler_var_shape"] = tuple(np.asarray(var_attr).shape) if var_attr is not None else None
            except Exception as e:
                report["warnings"].append(f"Could not get scaler.var_ shape: {e}")
            print("scaler present:", scaler is not None)
    else:
        report["warnings"].append("Scaler pickle not found.")

    # 4) encoders (optional)
    enc_path = os.path.join(models_dir, f"{dataset_name}_encoders.pkl")
    encoders = None
    if os.path.exists(enc_path):
        enc_obj, err = safe_load_pickle(enc_path)
        if err:
            report["warnings"].append(err)
            print("[WARN] encoders load:", err)
        else:
            encoders = enc_obj
            if isinstance(encoders, dict):
                report["info"]["encoders_keys"] = list(encoders.keys())
                print("encoders keys:", report["info"]["encoders_keys"])
            else:
                report["info"]["encoders_type"] = str(type(encoders))

    # 5) metadata JSON (optional)
    meta_path = os.path.join(models_dir, f"{dataset_name}_model_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            report["info"]["metadata"] = meta
            print("metadata keys:", list(meta.keys()))
        except Exception as e:
            report["warnings"].append(f"Could not read metadata JSON: {e}")

    # 6) try find a dataset CSV to build background sample
    data_file = find_data_file_for(dataset_name)
    df_sample = None
    if data_file:
        try:
            df_raw = pd.read_csv(data_file)
            report["info"]["data_file"] = data_file
            report["info"]["data_shape"] = df_raw.shape
            df_sample = coerce_impute_reorder(df_raw.head(200), feature_columns, scaler, encoders)
            report["info"]["data_sample_head"] = df_sample.head(3).to_dict(orient="records")
            print("found data file:", data_file, df_raw.shape)
        except Exception as e:
            report["warnings"].append(f"Could not read sample data file {data_file}: {e}")
    else:
        report["warnings"].append("No data CSV found for this dataset in data/")

    # 7) create a dummy input (prefer scaler.mean_ if consistent)
    dummy = {}
    try:
        if scaler is not None and hasattr(scaler, "mean_"):
            mean_arr = np.asarray(getattr(scaler, "mean_"))
            if mean_arr.ndim == 1 and mean_arr.shape[0] == len(feature_columns):
                for i, c in enumerate(feature_columns):
                    dummy[c] = float(mean_arr[i])
            else:
                raise ValueError("scaler.mean_ exists but length mismatch")
        elif df_sample is not None:
            med = df_sample.median()
            for c in feature_columns:
                dummy[c] = float(med.get(c, 0.0))
        else:
            for c in feature_columns:
                dummy[c] = 50.0 if "age" in c.lower() else 0.0
        report["info"]["dummy_input"] = {k: dummy[k] for k in list(dummy)[:30]}
        print("dummy_input prepared (sample):", {k: dummy[k] for k in list(dummy)[:6]})
    except Exception as e:
        report["warnings"].append(f"Failed to prepare dummy input from scaler.mean_: {e}")
        # fallback default values
        dummy = {c: (50.0 if "age" in c.lower() else 0.0) for c in feature_columns}
        report["info"]["dummy_input"] = dummy

    # 8) test model prediction on dummy (apply scaler.transform if seems compatible)
    try:
        X_dummy_raw = np.array([[dummy[c] for c in feature_columns]], dtype=float)
        to_pred = X_dummy_raw
        applied_scaler = False
        if scaler is not None and hasattr(scaler, "transform"):
            try:
                X_scaled = scaler.transform(X_dummy_raw)
                to_pred = X_scaled
                applied_scaler = True
            except Exception:
                applied_scaler = False
        report["info"]["applied_scaler_to_dummy"] = applied_scaler
        # attempt predict
        pred = model_loaded.predict(to_pred)
        proba = model_loaded.predict_proba(to_pred) if hasattr(model_loaded, "predict_proba") else None
        report["info"]["dummy_prediction"] = {"pred": pred.tolist(), "proba": (proba.tolist() if proba is not None else None)}
        print("model.predict OK. pred:", pred, "proba:", None if proba is None else proba)
    except Exception as e:
        tb = traceback.format_exc()
        report["warnings"].append(f"Model predict failed on dummy input: {e}")
        report["info"]["predict_error_trace"] = tb
        print("[WARN] model.predict failed:", e)

    # 9) SHAP quick test (if shap installed)
    try:
        import shap  # noqa: F401
        report["info"]["shap_present"] = True

        # build background array
        X_bg = None
        X_bg_path = os.path.join(models_dir, f"{dataset_name}_X_background.pkl")
        if os.path.exists(X_bg_path):
            X_bg_obj, err = safe_load_pickle(X_bg_path)
            if err:
                report["warnings"].append(err)
            else:
                if isinstance(X_bg_obj, np.ndarray) and X_bg_obj.ndim == 2 and X_bg_obj.shape[1] == len(feature_columns):
                    X_bg = X_bg_obj
                    report["info"]["X_background_from_pickle_shape"] = list(X_bg.shape)
        if X_bg is None:
            if df_sample is not None:
                X_bg = df_sample.values[: min(100, len(df_sample))]
            elif scaler is not None and hasattr(scaler, "mean_"):
                try:
                    mean_arr = np.asarray(getattr(scaler, "mean_"))
                    if mean_arr.ndim == 1 and mean_arr.shape[0] == len(feature_columns):
                        X_bg = np.tile(mean_arr.reshape(1, -1), (50, 1))
                except Exception:
                    X_bg = None
            if X_bg is None:
                X_bg = np.zeros((50, len(feature_columns)), dtype=float)
        report["info"]["shap_background_shape"] = list(np.asarray(X_bg).shape)

        shap_values = None
        expl_init_err = None

        # 9.a try user ModelExplainer first if available
        if _HAS_MODEL_EXPLAINER and ModelExplainer is not None:
            try:
                me = ModelExplainer(model_loaded, X_bg, feature_columns)
                shap_values = me.compute_shap_values(np.array([[dummy[c] for c in feature_columns]], dtype=float))
                report["info"]["used_custom_modelexplainer"] = True
            except Exception as e:
                expl_init_err = f"ModelExplainer failed: {e}"
                report["warnings"].append(expl_init_err)

        # 9.b fallback to shap TreeExplainer/KernelExplainer
        if shap_values is None:
            try:
                model_type_name = type(model_loaded).__name__
                if any(k in model_type_name for k in ["RandomForest", "XGB", "LGBM", "CatBoost", "GradientBoosting", "DecisionTree"]):
                    expl = shap.TreeExplainer(model_loaded)
                else:
                    # require predict_proba for KernelExplainer
                    if hasattr(model_loaded, "predict_proba"):
                        expl = shap.KernelExplainer(model_loaded.predict_proba, X_bg[:50])
                    else:
                        # build a wrapper if model only has predict
                        expl = shap.KernelExplainer(lambda x: np.stack([model_loaded.predict(x)], axis=1), X_bg[:50])
                shap_values = expl.shap_values(np.array([[dummy[c] for c in feature_columns]], dtype=float))
                report["info"]["used_shap_fallback"] = type(expl).__name__
            except Exception as e:
                expl_init_err = f"Direct shap explainer failed: {e}\n{traceback.format_exc()}"
                report["warnings"].append(expl_init_err)

        # record shapes/details
        if shap_values is not None:
            try:
                arr = np.asarray(shap_values)
                report["info"]["shap_values_shape"] = list(arr.shape)
                if isinstance(shap_values, list):
                    report["info"]["shap_list_len"] = len(shap_values)
                print("SHAP returned shape:", arr.shape)
            except Exception as e:
                report["warnings"].append(f"Could not convert shap_values to array: {e}")
        else:
            report["warnings"].append("SHAP computation failed: " + (expl_init_err or "unknown reason"))
            print("SHAP computation failed:", expl_init_err)
    except Exception as e:
        report["info"]["shap_present"] = False
        report["warnings"].append("shap not installed or failed import: " + str(e))
        print("[WARN] SHAP not available:", e)

    # 10) UI suggestions derived from sample values (best-effort)
    ui_suggestions = []
    sample_vals = df_sample if df_sample is not None else None
    for f in feature_columns:
        suggestion = {"feature": f, "is_categorical": False, "example_values": None, "range": None}
        try:
            if sample_vals is not None and f in sample_vals.columns:
                col = sample_vals[f].dropna()
                if col.dtype == object:
                    uniq = list(pd.Series(col).astype(str).unique())[:20]
                    suggestion["is_categorical"] = True
                    suggestion["example_values"] = uniq
                else:
                    # numeric
                    vals = col.astype(float)
                    suggestion["range"] = {"min": float(vals.min()), "max": float(vals.max()), "median": float(vals.median())}
                    if vals.nunique() <= 8:
                        suggestion["is_categorical"] = True
                        suggestion["example_values"] = list(sorted(vals.unique()))[:20]
            elif encoders and isinstance(encoders, dict) and f in encoders:
                suggestion["is_categorical"] = True
                suggestion["example_values"] = list(encoders[f].keys()) if isinstance(encoders[f], dict) else None
            else:
                # fallback guess
                suggestion["range"] = {"min": 0.0, "max": 100.0}
                if "age" in f.lower():
                    suggestion["range"] = {"min": 20.0, "max": 100.0, "median": 50.0}
        except Exception:
            pass
        ui_suggestions.append(suggestion)
    report["info"]["ui_suggestions"] = ui_suggestions

    # Save JSON report
    out_path = f"model_report_{dataset_name}.json"
    try:
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nReport saved to {out_path}\n")
    except Exception as e:
        print("[ERROR] Could not write report JSON:", e)

    return report

# ---------------------- CLI entrypoint ----------------------
def main():
    parser = argparse.ArgumentParser(description="Inspect saved model artifacts and produce diagnostics.")
    parser.add_argument("--dataset", "-d", nargs="+", required=True, help="Dataset names to inspect (e.g. uci framingham)")
    parser.add_argument("--models_dir", default="models", help="Directory with model artifacts (default: models)")
    args = parser.parse_args()

    for ds in args.dataset:
        print("=" * 60)
        print("Dataset:", ds)
        print("=" * 60)
        r = inspect_dataset(ds, models_dir=args.models_dir)
        print(json.dumps(r.get("info", {}), indent=2, default=str))
        if r.get("warnings"):
            print("\nWarnings:")
            for w in r["warnings"]:
                print(" -", w)
        if r.get("errors"):
            print("\nErrors:")
            for e in r["errors"]:
                print(" -", e)
        print("\n")

if __name__ == "__main__":
    main()
