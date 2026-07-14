"""
app.py
------
Flask web app for the Student Performance Prediction project.

Run locally:
    pip install -r requirements.txt
    python3 train_model.py      # only needed once, to create the model files
    python3 app.py
Then open: http://127.0.0.1:5000 in your browser.
"""

from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model, scaler, and feature list once at startup
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("model/features.pkl", "rb") as f:
    FEATURES = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Read form values in the same order the model expects
    form = request.form
    input_values = [
        float(form["age"]),
        float(form["studytime"]),
        float(form["failures"]),
        float(form["absences"]),
        float(form["medu"]),
        float(form["fedu"]),
        float(form["goout"]),
        float(form["health"]),
        1.0 if form["internet"] == "yes" else 0.0,
        1.0 if form["higher"] == "yes" else 0.0,
        1.0 if form["schoolsup"] == "yes" else 0.0,
        float(form["g1"]),
        float(form["g2"]),
    ]

    X = np.array(input_values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    prediction = max(0, min(20, prediction))  # clamp to valid grade range

    # Simple pass/fail-style message (Portuguese grading: 10/20 is typical pass mark)
    if prediction >= 14:
        remark = "Excellent predicted performance."
    elif prediction >= 10:
        remark = "Passing predicted performance."
    else:
        remark = "At risk — predicted below passing mark."

    return render_template(
        "result.html",
        prediction=round(prediction, 1),
        remark=remark,
        inputs=dict(form),
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
