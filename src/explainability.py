# src/explainability.py
import numpy as np
import shap
from typing import Any, List, Optional
import warnings

warnings.filterwarnings("ignore")


class ModelExplainer:
    """
    Robust SHAP explainer wrapper.
    - Accepts a fitted model, a background numpy array, and feature names.
    - Chooses a Tree/Linear/Kernal explainer based on the model type.
    - compute_shap_values returns a numpy array that is (n_samples, n_features)
      or None on failure. Use extract_local_shap to get 1D vector for one sample.
    """

    def __init__(self, model: Any, X_background: np.ndarray, feature_names: List[str]) -> None:
        self.model = model
        self.X_background = X_background if X_background is not None else np.zeros((50, len(feature_names)))
        self.feature_names = feature_names
        self.explainer = None
        self._init_explainer()

    def _init_explainer(self) -> None:
        model_name = type(self.model).__name__
        try:
            # Prefer TreeExplainer for trees
            if any(k in model_name for k in ("XGB", "LGBM", "CatBoost", "RandomForest", "GradientBoosting", "DecisionTree")):
                # TreeExplainer handles predict_proba internally for many tree models
                self.explainer = shap.TreeExplainer(self.model)
            else:
                # For linear models or models where TreeExplainer isn't ideal, use LinearExplainer if available
                if any(k in model_name for k in ("LogisticRegression", "LinearRegression")):
                    # If model exposes coef_ and predict_proba, LinearExplainer is faster/more accurate
                    try:
                        self.explainer = shap.LinearExplainer(self.model, self.X_background, feature_perturbation="interventional")
                    except Exception:
                        self.explainer = shap.KernelExplainer(getattr(self.model, "predict_proba", self.model.predict), self.X_background[:50])
                else:
                    # fallback to KernelExplainer using predict_proba when available
                    predict_fn = getattr(self.model, "predict_proba", None)
                    if predict_fn is not None and callable(predict_fn):
                        # KernelExplainer expects a probability function that returns 2D array
                        self.explainer = shap.KernelExplainer(predict_fn, self.X_background[:50])
                    else:
                        self.explainer = shap.KernelExplainer(lambda x: np.column_stack([self.model.predict_proba(x)[:, 0], self.model.predict_proba(x)[:, 1]]), self.X_background[:50])
            # indicate success
            # print(f"Initialized SHAP explainer: {type(self.explainer).__name__}")
        except Exception as e:
            # fallback
            try:
                self.explainer = shap.KernelExplainer(getattr(self.model, "predict_proba", self.model.predict), self.X_background[:50])
            except Exception:
                self.explainer = None
            # print(f"Failed to init preferred explainer, fallback to Kernel: {e}")

    def compute_shap_values(self, X: np.ndarray) -> Optional[np.ndarray]:
        """
        Compute SHAP values for X robustly.
        Returns:
            - numpy array shaped (n_samples, n_features) whenever possible
            - None on failure
        """
        if self.explainer is None:
            # print("Explainer not initialized.")
            return None

        try:
            raw_sv = self.explainer.shap_values(X)
        except Exception as e:
            # print(f"shap_values call failed: {e}")
            return None

        # convert many possible forms into a (n_samples, n_features) array when possible
        try:
            # Case 1: raw_sv is list (common for classification)
            if isinstance(raw_sv, list):
                # list of arrays (per-class). Try to pick the most relevant array:
                # Strategy: prefer the positive class (last index) if binary, else pick array with shape matching features.
                # Convert each list element to numpy and check dims
                candidates = []
                for idx, elem in enumerate(raw_sv):
                    arr = np.array(elem)
                    candidates.append((idx, arr))
                # prefer last element for binary
                chosen = None
                for idx, arr in reversed(candidates):
                    if arr.ndim == 2:
                        # (n_samples, n_features) expected
                        if arr.shape[1] == len(self.feature_names):
                            chosen = arr
                            break
                        # sometimes arr shape is (n_features,) for single sample
                        if arr.ndim == 1 and arr.shape[0] == len(self.feature_names):
                            chosen = arr.reshape(1, -1)
                            break
                if chosen is None:
                    # If nothing matched, try flattening first candidate
                    idx, arr = candidates[-1]
                    if arr.ndim == 1 and arr.shape[0] == len(self.feature_names):
                        chosen = arr.reshape(1, -1)
                    elif arr.ndim == 2 and arr.shape[1] == len(self.feature_names):
                        chosen = arr
                    else:
                        # last resort: try transpose if dims swapped
                        arr0 = candidates[-1][1]
                        if arr0.ndim == 2 and arr0.shape[0] == len(self.feature_names):
                            chosen = arr0.T
                if chosen is not None:
                    return np.array(chosen)
                else:
                    return None

            # Case 2: raw_sv is numpy array
            arr = np.array(raw_sv)
            # arr could be:
            # - (n_samples, n_features) -> ok
            # - (n_samples, ) -> impossible to map to features
            # - (n_classes, n_samples, n_features)
            # - (n_samples, n_features, ?) rare
            if arr.ndim == 2:
                if arr.shape[1] == len(self.feature_names):
                    return arr
                if arr.shape[0] == len(self.feature_names):
                    # probably transposed
                    return arr.T
            if arr.ndim == 3:
                # try to pick positive class index 1 (if exists) else pick first class axis
                if arr.shape[0] >= 2 and arr.shape[2] == len(self.feature_names):
                    return arr[1]  # (n_samples, n_features)
                elif arr.shape[0] >= 1 and arr.shape[2] == len(self.feature_names):
                    return arr[0]
            if arr.ndim == 1 and arr.shape[0] == len(self.feature_names):
                return arr.reshape(1, -1)
        except Exception:
            return None

        return None

    def extract_local_shap(self, X_single: np.ndarray) -> Optional[np.ndarray]:
        """
        Return a 1D vector of SHAP values for X_single (1 x n_features) or None.
        """
        if X_single.ndim == 1:
            X_single = X_single.reshape(1, -1)
        sv = self.compute_shap_values(X_single)
        if sv is None:
            return None
        # if shape (n_samples, n_features), take first
        if sv.ndim == 2:
            return np.ravel(sv[0])
        if sv.ndim == 1 and sv.shape[0] == len(self.feature_names):
            return sv
        return None
