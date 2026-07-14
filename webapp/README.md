# Student Performance Predictor — Web App

A local website (built with Flask) where you enter a student's details and
it predicts their final grade (0–20), using a Random Forest model trained
on the UCI Student Performance dataset (395 real students).

## Folder contents
```
webapp/
├── app.py                  # Flask application (routes + prediction logic)
├── train_model.py          # Trains the model and saves it (run once)
├── student-mat.csv         # Dataset used for training
├── requirements.txt        # Python packages needed
├── model/                  # Created by train_model.py
│   ├── model.pkl
│   ├── scaler.pkl
│   └── features.pkl
├── templates/
│   ├── index.html          # The form page
│   └── result.html         # The prediction result page
└── static/
    └── style.css            # Page styling
```

## How to run it on your laptop

1. **Open a terminal in this folder.**

2. **(Recommended) Create a virtual environment:**
   ```
   python3 -m venv venv
   source venv/bin/activate        # on Windows: venv\Scripts\activate
   ```

3. **Install the required packages:**
   ```
   pip install -r requirements.txt
   ```

4. **Train the model** (only needs to be done once — this creates the
   `model/` folder with the saved model files):
   ```
   python3 train_model.py
   ```
   You should see something like:
   ```
   Test MAE: 1.11
   Test R2:  0.836
   Saved model/model.pkl, model/scaler.pkl, model/features.pkl
   ```

5. **Start the website:**
   ```
   python3 app.py
   ```
   You'll see:
   ```
   Running on http://127.0.0.1:5000
   ```

6. **Open your browser** and go to: **http://127.0.0.1:5000**

7. Fill in the form (age, study time, past failures, earlier grades, etc.)
   and click **"Predict final grade"** — you'll see the predicted grade on
   a results page, along with whether it's a passing or at-risk prediction.

## How it works, briefly

- `train_model.py` loads `student-mat.csv`, picks 13 of the most useful
  columns (like study time, absences, past grades), trains a Random Forest
  regression model on 80% of the students, and tests it on the remaining 20%.
- It then saves the trained model to disk (`model.pkl`) so the website
  doesn't need to retrain every time someone visits.
- `app.py` is the website: it shows a form (`index.html`), and when
  submitted, loads the saved model, turns your form answers into numbers,
  and asks the model to predict — then shows the result (`result.html`).

## If you want to explain this in a viva/presentation
- **Model used:** Random Forest Regressor (an ensemble of decision trees)
- **Accuracy:** explains about 83.6% of the variation in final grades
  (R² = 0.836), average error of about ±1.1 points out of 20
- **Most important input:** the student's grade in the period right before
  finals (G2) — but the app also factors in absences, study time, past
  failures, parental education, and more.
