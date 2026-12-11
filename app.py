from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

app = Flask(__name__)

def train_model():
    rng = np.random.default_rng(42)
    n = 2500
    amount = rng.lognormal(3.4, 1.0, n).clip(1, 20000)
    night = rng.integers(0, 2, n)
    foreign = rng.integers(0, 2, n)
    new_device = rng.integers(0, 2, n)
    risk = (amount > 1200).astype(int) + night + foreign + new_device
    # Synthetic labels for demonstration only
    fraud = ((risk >= 3) & (rng.random(n) > 0.25)) | (rng.random(n) < 0.025)
    X = pd.DataFrame({"amount": amount, "night": night, "foreign": foreign, "new_device": new_device})
    y = fraud.astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=120, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test))

model, accuracy = train_model()

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        try:
            row = pd.DataFrame([{
                "amount": float(request.form["amount"]),
                "night": int(request.form["night"]),
                "foreign": int(request.form["foreign"]),
                "new_device": int(request.form["new_device"])
            }])
            probability = float(model.predict_proba(row)[0][1])
            result = {"label": "Review recommended" if probability >= .5 else "Likely normal",
                      "probability": round(probability * 100, 1)}
        except (ValueError, KeyError):
            result = {"label": "Please enter valid values", "probability": None}
    return render_template("index.html", title="SentinelGuard", result=result, accuracy=round(accuracy*100,1))

if __name__ == "__main__":
    app.run(debug=True)
