# app.py - Refined version for both UCI and Framingham with SHAP for CSV predictions
import os
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Force matplotlib backend
import matplotlib
matplotlib.use("Agg")

# Optional custom explainer (falls back if missing)
try:
    from explainability import ModelExplainer
except ImportError:
    ModelExplainer = None

import shap

# ---------------- Config & Style ----------------
st.set_page_config(page_title="Heart Disease Risk Prediction", page_icon="❤️", layout="wide")

st.markdown("""
<style>
    .main-header {font-size: 2.5rem; font-weight: bold; color: #e74c3c; text-align: center;}
    .sub-header {font-size: 1.1rem; color: #555; text-align: center; margin-bottom: 20px;}
    .pred-box {padding: 20px; border-radius: 10px; text-align: center; font-size: 1.4rem; margin: 20px 0;}
    .high {background-color: #ffe6e6; border: 3px solid #e74c3c;}
    .low {background-color: #e6ffe6; border: 3px solid #2ecc71;}
    .metric-card {background: #f8f9fa; padding: 10px; border-radius: 8px; margin: 5px 0;}
</style>
""", unsafe_allow_html=True)

MODELS_DIR = "models"

# ---------------- Safe Load ----------------
def load_pickle(path: str) -> Optional[Any]:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_model_artifacts(name: str) -> Dict[str, Any]:
    model = load_pickle(os.path.join(MODELS_DIR, f"{name}_best_model.pkl"))
    scaler = load_pickle(os.path.join(MODELS_DIR, f"{name}_scaler.pkl"))
    cols = load_pickle(os.path.join(MODELS_DIR, f"{name}_feature_columns.pkl"))
    encoders = load_pickle(os.path.join(MODELS_DIR, f"{name}_encoders.pkl"))
    bg = load_pickle(os.path.join(MODELS_DIR, f"{name}_X_background.pkl"))
    # Metadata exists but not loading unless needed

    if not all([model, scaler, cols]):
        st.error(f"Failed to load required artifacts for {name.upper()}")
        st.stop()

    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": cols,
        "encoders": encoders or {},
        "background": bg
    }

# ---------------- Preprocessing ----------------
def prepare_input(df: pd.DataFrame, artifacts: Dict) -> np.ndarray:
    df = df.copy()
    cols = artifacts["feature_columns"]
    scaler = artifacts["scaler"]
    encoders = artifacts["encoders"]

    # Apply encoders if present (inputs are strings for categorical columns)
    for col, enc in encoders.items():
        if col in df.columns:
            if hasattr(enc, 'transform'):
                df[col] = enc.transform(df[col])
            elif isinstance(enc, dict):
                df[col] = df[col].map(enc).fillna(0)

    # Handle text mappings for yes/no, male/female if any remaining object columns
    for col in df.select_dtypes(include="object").columns:
        s = df[col].astype(str).str.strip().str.lower()
        mappings = {"male":1, "m":1, "female":0, "f":0, "yes":1, "y":1, "true":1, "no":0, "n":0, "false":0}
        df[col] = s.map(mappings).fillna(df[col])

    # Add missing columns, coerce to numeric, fill NaNs
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    df = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    X_scaled = scaler.transform(df)
    return X_scaled

# ---------------- SHAP (Robust) ----------------
def get_background(artifacts: Dict) -> np.ndarray:
    bg = artifacts["background"]
    n_feats = len(artifacts["feature_columns"])
    scaler = artifacts["scaler"]
    if bg is not None and bg.shape[1] == n_feats:
        return bg
    if hasattr(scaler, "mean_"):
        means = scaler.mean_.reshape(1, -1)
        return np.tile(means, (50, 1))
    return np.zeros((50, n_feats))

def get_shap_values(model, X_scaled: np.ndarray, background: np.ndarray, feature_names: List[str]):
    try:
        if ModelExplainer is not None:
            explainer = ModelExplainer(model, background, feature_names)
            return explainer.compute_shap_values(X_scaled)
        else:
            model_type = str(type(model))
            if "tree" in model_type.lower() or "boost" in model_type.lower():
                explainer = shap.TreeExplainer(model, background)
            else:
                explainer = shap.KernelExplainer(model.predict_proba, background[:50])
            return explainer.shap_values(X_scaled)
    except Exception as e:
        st.warning(f"SHAP computation failed: {e}")
        return None

def extract_shap_for_positive_class(shap_values):
    if shap_values is None:
        return None
    if isinstance(shap_values, list) and len(shap_values) > 1:
        return shap_values[1]
    if shap_values.ndim > 2 and shap_values.shape[2] > 1:
        return shap_values[:, :, 1]
    return shap_values if shap_values.ndim > 1 else shap_values.reshape(1, -1)

# ---------------- Forms ----------------
def uci_form():
    st.subheader("UCI Heart Disease Input")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", 20, 100, 55)
        sex = st.selectbox("Sex", ['Female', 'Male'])
        chest_pain_type = st.selectbox("Chest Pain Type", ['Typical angina', 'Atypical angina', 'Non-anginal pain', 'Asymptomatic'])
        resting_blood_pressure = st.number_input("Resting Blood Pressure", 90, 200, 120)
    with col2:
        cholestoral = st.number_input("Cholestoral", 100, 600, 240)
        fasting_blood_sugar = st.selectbox("Fasting Blood Sugar", ['Lower than 120 mg/ml', 'Greater than 120 mg/ml'])
        rest_ecg = st.selectbox("Rest ECG", ['Normal', 'ST-T wave abnormality', 'Left ventricular hypertrophy'])
        Max_heart_rate = st.number_input("Max Heart Rate", 60, 220, 150)
    with col3:
        exercise_induced_angina = st.selectbox("Exercise Induced Angina", ['No', 'Yes'])
        oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0, 0.1)
        slope = st.selectbox("Slope", ['Upsloping', 'Flat', 'Downsloping'])
        vessels_colored_by_flourosopy = st.selectbox("Vessels Colored by Flourosopy", ['Zero', 'One', 'Two', 'Three', 'Four'])
        thalassemia = st.selectbox("Thalassemia", ['Normal', 'Fixed Defect', 'Reversable Defect', 'No'])

    return pd.DataFrame([{
        "age": age, "sex": sex, "chest_pain_type": chest_pain_type, "resting_blood_pressure": resting_blood_pressure,
        "cholestoral": cholestoral, "fasting_blood_sugar": fasting_blood_sugar, "rest_ecg": rest_ecg,
        "Max_heart_rate": Max_heart_rate, "exercise_induced_angina": exercise_induced_angina,
        "oldpeak": oldpeak, "slope": slope, "vessels_colored_by_flourosopy": vessels_colored_by_flourosopy,
        "thalassemia": thalassemia
    }])

def framingham_form():
    st.subheader("Framingham Heart Study Input")
    col1, col2, col3 = st.columns(3)
    with col1:
        male = st.selectbox("Male", [0, 1], format_func=lambda x: "Male" if x==1 else "Female", index=1)
        age = st.number_input("Age", 30, 80, 50)
        education = st.selectbox("Education", [1,2,3,4])
        currentSmoker = st.selectbox("Current Smoker", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
        cigsPerDay = st.number_input("Cigs Per Day", 0, 70, 0)
    with col2:
        BPMeds = st.selectbox("BP Meds", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
        prevalentStroke = st.selectbox("Prevalent Stroke", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
        prevalentHyp = st.selectbox("Prevalent Hyp", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
        diabetes = st.selectbox("Diabetes", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
        totChol = st.number_input("Total Chol", 100, 400, 200)
    with col3:
        sysBP = st.number_input("Sys BP", 80, 250, 120)
        diaBP = st.number_input("Dia BP", 50, 150, 80)
        BMI = st.number_input("BMI", 15.0, 50.0, 25.0, 0.1)
        heartRate = st.number_input("Heart Rate", 40, 140, 75)
        glucose = st.number_input("Glucose", 50, 400, 80)

    return pd.DataFrame([{
        "male": male, "age": age, "education": education, "currentSmoker": currentSmoker,
        "cigsPerDay": cigsPerDay, "BPMeds": BPMeds, "prevalentStroke": prevalentStroke,
        "prevalentHyp": prevalentHyp, "diabetes": diabetes, "totChol": totChol,
        "sysBP": sysBP, "diaBP": diaBP, "BMI": BMI, "heartRate": heartRate, "glucose": glucose
    }])

# ---------------- Display SHAP ----------------
def display_shap_explanation(artifacts: Dict, X: np.ndarray, row_index: int = 0):
    bg = get_background(artifacts)
    model = artifacts["model"]
    shap_vals = get_shap_values(model, X, bg, artifacts["feature_columns"])
    shap_positive = extract_shap_for_positive_class(shap_vals)

    if shap_positive is not None:
        shap_df = pd.DataFrame({
            "Feature": artifacts["feature_columns"],
            "Value": X[row_index],
            "SHAP Impact": shap_positive[row_index]
        }).sort_values("SHAP Impact", key=abs, ascending=False)

        col1, col2 = st.columns(2)
        with col1:
            st.write("**Factors Increasing Risk ↑**")
            for _, r in shap_df[shap_df["SHAP Impact"] > 0].head(5).iterrows():
                st.markdown(f'<div class="metric-card">🔴 {r["Feature"]}: {r["Value"]:.2f} (+{r["SHAP Impact"]:.3f})</div>', unsafe_allow_html=True)
        with col2:
            st.write("**Factors Reducing Risk ↓**")
            for _, r in shap_df[shap_df["SHAP Impact"] < 0].head(5).iterrows():
                st.markdown(f'<div class="metric-card">🟢 {r["Feature"]}: {r["Value"]:.2f} ({r["SHAP Impact"]:.3f})</div>', unsafe_allow_html=True)

        # Waterfall plot
        try:
            explainer = shap.TreeExplainer(model) if "tree" in str(type(model)).lower() else shap.KernelExplainer(model.predict_proba, bg)
            expected_value = explainer.expected_value[1] if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(shap.Explanation(values=shap_positive[row_index], base_values=expected_value, data=X[row_index], feature_names=artifacts["feature_columns"]), show=False)
            st.pyplot(fig)
            plt.close()
        except Exception as e:
            st.info(f"Waterfall plot unavailable: {e}")
    else:
        st.info("SHAP explanation not available for this batch.")

# ---------------- Main App ----------------
def main():
    st.markdown('<h1 class="main-header">❤️ Heart Disease Risk Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Using UCI or Framingham models with explainable results</p>', unsafe_allow_html=True)

    model_choice = st.sidebar.selectbox("Choose Model", ["UCI Heart Disease", "Framingham Heart Study"])
    model_key = "uci" if "UCI" in model_choice else "framingham"
    artifacts = load_model_artifacts(model_key)

    input_method = st.sidebar.radio("Input Method", ["Manual Entry", "Upload CSV"])

    if input_method == "Manual Entry":
        df_input = uci_form() if model_key == "uci" else framingham_form()

        if st.button("Predict Risk", type="primary"):
            with st.spinner("Analyzing..."):
                X = prepare_input(df_input, artifacts)

                model = artifacts["model"]
                pred = model.predict(X)[0]
                prob = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else [0.5, 0.5]

                # Result
                risk_text = "High Risk ⚠️" if pred == 1 else "Low Risk ✅"
                cls = "high" if pred == 1 else "low"
                prob_high = prob[1] * 100

                st.markdown(f'<div class="pred-box {cls}"><strong>{risk_text}</strong><br>Risk Probability: <strong>{prob_high:.1f}%</strong></div>', unsafe_allow_html=True)

                # SHAP Explanation
                st.subheader("Explanation (SHAP Analysis)")
                display_shap_explanation(artifacts, X)

    else:  # CSV Upload
        uploaded = st.file_uploader("Upload CSV (features only)", type="csv")
        if uploaded:
            df = pd.read_csv(uploaded)
            X = prepare_input(df, artifacts)
            preds = artifacts["model"].predict(X)
            probs = artifacts["model"].predict_proba(X)[:, 1] if hasattr(artifacts["model"], "predict_proba") else np.full(len(preds), 0.5)

            result = df.copy()
            result["Prediction"] = ["High Risk" if p == 1 else "Low Risk" for p in preds]
            result["Risk %"] = [f"{p*100:.1f}%" for p in probs]

            st.success(f"Processed {len(result)} records")
            st.dataframe(result)

            if st.checkbox("Add SHAP Explanations to Results (Top Features)"):
                with st.spinner("Computing SHAP for batch..."):
                    bg = get_background(artifacts)
                    shap_vals = get_shap_values(artifacts["model"], X, bg, artifacts["feature_columns"])
                    shap_positive = extract_shap_for_positive_class(shap_vals)
                    if shap_positive is not None:
                        # Add top 3 increasing/decreasing features to results
                        top_increase = []
                        top_decrease = []
                        for i in range(len(shap_positive)):
                            shap_df = pd.DataFrame({
                                "Feature": artifacts["feature_columns"],
                                "SHAP": shap_positive[i]
                            }).sort_values("SHAP", key=abs, ascending=False)
                            inc = ", ".join([f"{r['Feature']} (+{r['SHAP']:.3f})" for _, r in shap_df[shap_df["SHAP"] > 0].head(3).iterrows()])
                            dec = ", ".join([f"{r['Feature']} ({r['SHAP']:.3f})" for _, r in shap_df[shap_df["SHAP"] < 0].head(3).iterrows()])
                            top_increase.append(inc or "None")
                            top_decrease.append(dec or "None")
                        result["Top Risk Increasers (SHAP)"] = top_increase
                        result["Top Risk Reducers (SHAP)"] = top_decrease
                        st.dataframe(result)
                    else:
                        st.warning("SHAP not available for this batch.")

            if st.checkbox("Show Detailed SHAP for First Record"):
                display_shap_explanation(artifacts, X, row_index=0)

            st.download_button("Download Results", result.to_csv(index=False), "predictions.csv")

if __name__ == "__main__":
    main()