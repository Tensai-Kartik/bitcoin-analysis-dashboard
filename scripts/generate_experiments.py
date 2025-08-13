import pandas as pd
import numpy as np
import json
import pickle
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
import shap

df = pd.read_csv("csv_files/processed_data.csv")
X = df.drop(["Profitability"], axis=1)
y = df["Profitability"]

model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05)
cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

with open("extras/experiments/xgboost_cv_results.json", "w") as f:
    json.dump({"cv_scores": list(cv_scores), "mean_accuracy": float(cv_scores.mean())}, f)

model.fit(X, y)
explainer = shap.Explainer(model)
shap_values = explainer(X)
np.save("extras/experiments/shap_values.npy", shap_values.values)

alt_models = {"xgboost": model}
with open("extras/experiments/alternative_models.pkl", "wb") as f:
    pickle.dump(alt_models, f)
