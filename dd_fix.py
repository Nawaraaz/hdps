import pickle
feat_cols = pickle.load(open("models/uci_feature_columns.pkl","rb"))
print(feat_cols)

import pickle
X_bg = pickle.load(open("models/uci_X_background.pkl","rb"))
print(X_bg.shape)  # should be (>=50, 13)

import shap
import pickle
import numpy as np

model = pickle.load(open("models/uci_best_model.pkl","rb"))
X_bg = pickle.load(open("models/uci_X_background.pkl","rb"))

# sample input
X_sample = X_bg[0:1]

explainer = shap.TreeExplainer(model, data=X_bg)
shap_values = explainer.shap_values(X_sample)

print(type(shap_values), np.shape(shap_values))
