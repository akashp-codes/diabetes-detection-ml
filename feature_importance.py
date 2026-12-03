import joblib
import matplotlib.pyplot as plt
import numpy as np
import os

model = joblib.load("model/diabetes_model.pkl")

features = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
            "Insulin","BMI","DiabetesPedigreeFunction","Age"]

# Only for models with coef_ or feature_importances_
if hasattr(model, "coef_"):
    importances = np.abs(model.coef_[0])
elif hasattr(model, "feature_importances_"):
    importances = model.feature_importances_
else:
    importances = np.zeros(len(features))

indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8,5))
plt.bar([features[i] for i in indices], importances[indices], color='skyblue')
plt.title("Feature Importance")
plt.ylabel("Importance")
plt.xticks(rotation=45)
os.makedirs("static/plots", exist_ok=True)
plt.tight_layout()
plt.savefig("static/plots/feature_importance.png")
plt.close()
