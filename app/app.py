"""
app.py
------
Flask web application for the "Financial Forecasting on Adult's Income"
project. Allows a user to input demographic and occupational data through
a web form and receive:
    1. A predicted income bracket (<=50K or >50K)
    2. The model's confidence (probability)
    3. Personalized, rule-based financial advice and investment suggestions

Run with:
    python app/app.py
Then open http://127.0.0.1:5000 in a browser.
"""

import os
import sys
import json
import joblib
import pandas as pd

from flask import Flask, render_template, request

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from financial_advisor import generate_advice

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "income_model.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")
OPTIONS_PATH = os.path.join(BASE_DIR, "models", "categorical_options.json")

app = Flask(__name__)

# Load model and metadata once at startup
model = joblib.load(MODEL_PATH)
with open(METADATA_PATH) as f:
    metadata = json.load(f)
with open(OPTIONS_PATH) as f:
    categorical_options = json.load(f)

NUMERICAL_COLUMNS = metadata["numerical_columns"]
CATEGORICAL_COLUMNS = metadata["categorical_columns"]

# Friendly labels for form fields
FIELD_LABELS = {
    "age": "Age",
    "fnlwgt": "Final Weight (census sampling weight)",
    "education_num": "Years of Education",
    "capital_gain": "Capital Gain ($)",
    "capital_loss": "Capital Loss ($)",
    "hours_per_week": "Hours Worked per Week",
    "workclass": "Work Class",
    "education": "Education Level",
    "marital_status": "Marital Status",
    "occupation": "Occupation",
    "relationship": "Relationship",
    "race": "Race",
    "sex": "Sex",
    "native_country": "Native Country",
}


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        categorical_options=categorical_options,
        field_labels=FIELD_LABELS,
        numerical_columns=NUMERICAL_COLUMNS,
        categorical_columns=CATEGORICAL_COLUMNS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    form = request.form

    # Build a single-row DataFrame matching training column order
    input_dict = {}
    for col in NUMERICAL_COLUMNS:
        input_dict[col] = [float(form.get(col, 0))]
    for col in CATEGORICAL_COLUMNS:
        input_dict[col] = [form.get(col, "")]

    input_df = pd.DataFrame(input_dict)

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]  # probability of >50K

    predicted_label = ">50K" if prediction == 1 else "<=50K"

    profile = {col: form.get(col) for col in NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS}
    advice = generate_advice(predicted_label, probability, profile)

    return render_template(
        "result.html",
        predicted_label=predicted_label,
        probability=round(probability * 100, 2),
        profile=profile,
        field_labels=FIELD_LABELS,
        advice=advice,
        model_name=metadata["best_model"],
        model_metrics=metadata["metrics"],
    )


@app.route("/about")
def about():
    return render_template(
        "about.html",
        model_name=metadata["best_model"],
        model_metrics=metadata["metrics"],
        all_results=metadata["all_results"],
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
