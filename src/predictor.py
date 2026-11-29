import os
import joblib
import shap
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model     = joblib.load(os.path.join(BASE_DIR, "models/loan_model.pkl"))
scaler    = joblib.load(os.path.join(BASE_DIR, "models/scaler.pkl"))
explainer = shap.Explainer(model)

FEATURE_ORDER = ["Age", "Experience", "Income", "Family",
                 "Education", "Mortgage", "CD Account"]

def predict(data):
    data_array = np.array([[data[f] for f in FEATURE_ORDER]]).astype(float)
    scaled = scaler.transform(pd.DataFrame(data_array, columns=FEATURE_ORDER))
    prediction  = model.predict(scaled)[0]
    shap_values = explainer(scaled)
    return prediction, shap_values.values[0, :, 1], data_array, scaled
