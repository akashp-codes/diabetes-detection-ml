import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# -------------------------------
# Create model folder
# -------------------------------
os.makedirs("model", exist_ok=True)

print("Loading dataset...")
df = pd.read_csv("data/diabetes.csv")
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# -------------------------------
# Split data
# -------------------------------
print("Splitting dataset into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Scale features
# -------------------------------
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# Define models to compare
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "SVM": SVC(probability=True)
}

# -------------------------------
# Train and evaluate models
# -------------------------------
results = {}
print("\nStarting model training and evaluation...")
print("-"*50)

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name:20s} Accuracy: {acc:.4f}")
    print("-"*50)

# -------------------------------
# Select the best model
# -------------------------------
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"\nBest Model: {best_model_name} with accuracy {results[best_model_name]:.4f}")

# -------------------------------
# Save the best model and scaler
# -------------------------------
joblib.dump(best_model, "model/diabetes_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("Best model and scaler saved successfully in 'model/' folder!")

print("\nTraining complete! You can now use the Flask dashboard for predictions.")
