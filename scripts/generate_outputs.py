import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier

df = pd.read_csv("csv_files/processed_data.csv")

fig1 = px.bar(df["Profitability"].value_counts().reset_index(), x="index", y="Profitability", title="Profitability Counts")
fig1.write_image("outputs/profitability_counts.png")

fig2 = px.line(df, x="Date", y="FearGreedIndex", title="Fear & Greed Index Over Time")
fig2.write_image("outputs/fear_greed_timeseries.png")

fig3 = px.imshow(df.corr(), text_auto=True, title="Correlation Matrix")
fig3.write_image("outputs/correlation_matrix.png")

X = df.drop(["Profitability"], axis=1)
y = df["Profitability"]
model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05)
model.fit(X, y)

explainer = shap.Explainer(model)
shap_values = explainer(X)

shap.summary_plot(shap_values, X, show=False)
plt.savefig("outputs/shap_summary.png", bbox_inches="tight")
plt.close()

shap.dependence_plot(0, shap_values.values, X, show=False)
plt.savefig("outputs/shap_dependence.png", bbox_inches="tight")
plt.close()
