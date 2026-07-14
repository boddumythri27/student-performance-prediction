"""
train_model.py
---------------
Trains a Random Forest regressor on a simplified, form-friendly set of
features from the UCI Student Performance dataset, and saves the trained
model + scaler so the Flask app can load them instantly (no retraining
needed every time someone visits the site).

Run this once: python3 train_model.py
"""

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("student-mat.csv")

# A smaller, form-friendly set of features (covers the factors that
# matter most, based on our earlier feature-importance analysis).
FEATURES = [
    "age",        # student's age
    "studytime",  # weekly study time (1=<2hrs, 2=2-5hrs, 3=5-10hrs, 4=>10hrs)
    "failures",   # number of past class failures (0-3+)
    "absences",   # number of school absences
    "Medu",       # mother's education (0=none - 4=higher education)
    "Fedu",       # father's education (0=none - 4=higher education)
    "goout",      # going out with friends (1=very low - 5=very high)
    "health",     # current health status (1=very bad - 5=very good)
    "internet",   # internet access at home (yes/no)
    "higher",     # wants to take higher education (yes/no)
    "schoolsup",  # extra educational school support (yes/no)
    "G1",         # first period grade (0-20)
    "G2",         # second period grade (0-20)
]
TARGET = "G3"

data = df[FEATURES + [TARGET]].copy()

# Encode yes/no columns as 1/0
for col in ["internet", "higher", "schoolsup"]:
    data[col] = data[col].map({"yes": 1, "no": 0})

X = data[FEATURES]
y = data[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
model.fit(X_train_scaled, y_train)

preds = model.predict(X_test_scaled)
print(f"Test MAE: {mean_absolute_error(y_test, preds):.2f}")
print(f"Test R2:  {r2_score(y_test, preds):.3f}")

# Save everything the web app needs
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("model/features.pkl", "wb") as f:
    pickle.dump(FEATURES, f)

print("Saved model/model.pkl, model/scaler.pkl, model/features.pkl")
