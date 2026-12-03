from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = "supersecretkey123"

# ----------------------------
# Paths
# ----------------------------
MODEL_PATH = "model/diabetes_model.pkl"
SCALER_PATH = "model/scaler.pkl"
USER_FILE = "data/users.csv"
HISTORY_FILE = "data/prediction_history.csv"

os.makedirs("model", exist_ok=True)
os.makedirs("data", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)

# ----------------------------
# Load model if exists
# ----------------------------
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
else:
    model = None
    scaler = None

# ----------------------------
# Train Model Function
# ----------------------------
def train_models_function():
    df = pd.read_csv("data/diabetes.csv")
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler_local = StandardScaler()
    X_train_scaled = scaler_local.fit_transform(X_train)
    X_test_scaled = scaler_local.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
        "SVM": SVC(probability=True)
    }

    results = {}
    for name, m in models.items():
        m.fit(X_train_scaled, y_train)
        y_pred = m.predict(X_test_scaled)
        results[name] = accuracy_score(y_test, y_pred)

    best_name = max(results, key=results.get)
    best_model = models[best_name]

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler_local, SCALER_PATH)

    # Feature importance
    features = X.columns
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_[0])
    else:
        importances = np.zeros(len(features))

    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(8, 5))
    plt.bar([features[i] for i in indices], importances[indices])
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("static/plots/feature_importance.png")
    plt.close()

    return best_model, scaler_local, best_name

# ----------------------------
# Home
# ----------------------------
@app.route("/")
def home():
    return redirect("/login")

# ----------------------------
# Register
# ----------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if os.path.exists(USER_FILE):
            users_df = pd.read_csv(USER_FILE)
            if username in users_df["username"].values:
                flash("Username already exists!", "danger")
                return render_template("register.html")
        else:
            users_df = pd.DataFrame(columns=["username", "password"])

        users_df.loc[len(users_df)] = [username, password]
        users_df.to_csv(USER_FILE, index=False)

        flash("Registration successful! Please login.", "success")
        return redirect("/login")

    return render_template("register.html")

# ----------------------------
# Login
# ----------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if os.path.exists(USER_FILE):
            users_df = pd.read_csv(USER_FILE)
            user = users_df[
                (users_df["username"] == username) &
                (users_df["password"] == password)
            ]

            if not user.empty:
                session["username"] = username
                flash("Login successful!", "success")
                return redirect("/dashboard")

        flash("Invalid username or password!", "danger")

    return render_template("login.html")

# ----------------------------
# Logout
# ----------------------------
@app.route("/logout")
def logout():
    session.pop("username", None)
    flash("Logged out successfully!", "info")
    return redirect("/login")

# ----------------------------
# Dashboard
# ----------------------------
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "username" not in session:
        return redirect("/login")

    global model, scaler

    prediction_result = None
    batch_summary = None
    tables = None
    batch_file_link = None
    train_message = None

    # Train model
    if request.method == "POST" and "train_model" in request.form:
        try:
            model, scaler, best = train_models_function()
            train_message = f"Model trained successfully! Best Model: {best}"
        except:
            train_message = "Model training failed!"

    # ----------------------------
    # Single prediction with AGE WARNING
    # ----------------------------
    if request.method == "POST" and "predict_single" in request.form:
        try:
            age = int(request.form["age"])

            # ✅ AGE VALIDATION
            if age < 18 or age > 60:
                flash(
                    "⚠ Age must be between 18 and 60. "
                    "Predictions outside this range are not medically reliable.",
                    "warning"
                )
                return redirect("/dashboard")

            data = [
                float(request.form["preg"]),
                float(request.form["glu"]),
                float(request.form["bp"]),
                float(request.form["skin"]),
                float(request.form["ins"]),
                float(request.form["bmi"]),
                float(request.form["dpf"]),
                age
            ]

            arr = np.array([data])
            arr_scaled = scaler.transform(arr)
            pred = model.predict(arr_scaled)[0]

            prediction_result = "Diabetic 🔴" if pred == 1 else "Not Diabetic 🟢"

            history = pd.DataFrame(
                [[session["username"], ",".join(map(str, data)),
                  prediction_result, datetime.now().strftime("%Y-%m-%d %H:%M:%S")]],
                columns=["User", "InputData", "Prediction", "Timestamp"]
            )

            if os.path.exists(HISTORY_FILE):
                history.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
            else:
                history.to_csv(HISTORY_FILE, index=False)

        except:
            flash("Error in prediction. Please check inputs.", "danger")

    # ----------------------------
    # Batch prediction
    # ----------------------------
    if request.method == "POST" and "file" in request.files:
        file = request.files["file"]
        df = pd.read_csv(file)

        required_cols = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
        ]

        if not all(col in df.columns for col in required_cols):
            flash("CSV file missing required columns!", "danger")
            return redirect("/dashboard")

        scaled = scaler.transform(df[required_cols])
        df["Prediction"] = model.predict(scaled)
        df["Prediction"] = df["Prediction"].apply(
            lambda x: "Diabetic 🔴" if x == 1 else "Not Diabetic 🟢"
        )

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df_hist = pd.DataFrame({
            "User": session["username"],
            "InputData": df[required_cols].astype(str).agg(",".join, axis=1),
            "Prediction": df["Prediction"],
            "Timestamp": timestamp
        })

        if os.path.exists(HISTORY_FILE):
            df_hist.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
        else:
            df_hist.to_csv(HISTORY_FILE, index=False)

        batch_summary = {
            "total": len(df),
            "diabetic": sum(df["Prediction"] == "Diabetic 🔴"),
            "nondiabetic": sum(df["Prediction"] == "Not Diabetic 🟢")
        }

        tables = [df.to_html(classes="table table-bordered", index=False)]
        df.to_csv("static/plots/batch_predictions.csv", index=False)
        batch_file_link = "static/plots/batch_predictions.csv"

    return render_template(
        "index.html",
        prediction_result=prediction_result,
        batch_summary=batch_summary,
        tables=tables,
        batch_file_link=batch_file_link,
        train_message=train_message
    )

# ----------------------------
# History
# ----------------------------
@app.route("/history")
def history():
    if "username" not in session:
        return redirect("/login")

    if os.path.exists(HISTORY_FILE):
        df = pd.read_csv(HISTORY_FILE)
        user_df = df[df["User"] == session["username"]]
        records = list(zip(
            user_df["InputData"],
            user_df["Prediction"],
            user_df["Timestamp"]
        ))
    else:
        records = []

    return render_template("history.html", records=records)

# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
