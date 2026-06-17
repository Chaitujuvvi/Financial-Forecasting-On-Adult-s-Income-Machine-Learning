"""
train_model.py
---------------
Trains and compares multiple classification models to predict whether an
individual's income is <=50K or >50K based on demographic and occupational
data (the "Financial Forecasting on Adult's Income" project).

Models compared:
    1. Logistic Regression
    2. Random Forest Classifier
    3. Gradient Boosting Classifier

The best performing model (by F1-score on the test set) is saved to
`models/income_model.pkl` along with the preprocessing pipeline, so the
Flask app can load just one file and make predictions.

Usage:
    python src/train_model.py
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

sys.path.append(os.path.dirname(__file__))
from preprocess import (
    load_raw_data, clean_data,
    CATEGORICAL_COLUMNS, NUMERICAL_COLUMNS, TARGET_COLUMN
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "adult_income.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

RANDOM_STATE = 42


def build_preprocessing_pipeline():
    """ColumnTransformer that scales numeric features and one-hot encodes categoricals."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_COLUMNS),
            ("cat", categorical_transformer, CATEGORICAL_COLUMNS),
        ]
    )
    return preprocessor


def get_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }


def evaluate(y_true, y_pred, y_proba):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1_score": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
    }


def main():
    print("Loading and cleaning data...")
    df = load_raw_data(DATA_PATH)
    df = clean_data(df)

    X = df[NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS]
    y = df["income_binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    preprocessor = build_preprocessing_pipeline()
    models = get_models()

    results = {}
    fitted_pipelines = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        metrics = evaluate(y_test, y_pred, y_proba)
        results[name] = metrics
        fitted_pipelines[name] = pipe

        print(f"{name} metrics: {metrics}")
        print(classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))

    # Pick best model by F1-score
    best_model_name = max(results, key=lambda k: results[k]["f1_score"])
    best_pipeline = fitted_pipelines[best_model_name]
    print(f"\nBest model: {best_model_name} -> {results[best_model_name]}")

    # Save comparison table
    results_df = pd.DataFrame(results).T
    results_df.to_csv(os.path.join(REPORT_DIR, "model_comparison.csv"))
    print(f"\nSaved model comparison to {REPORT_DIR}/model_comparison.csv")

    # Save confusion matrix of best model
    cm = confusion_matrix(y_test, best_pipeline.predict(X_test))
    cm_df = pd.DataFrame(cm, index=["Actual <=50K", "Actual >50K"],
                          columns=["Predicted <=50K", "Predicted >50K"])
    cm_df.to_csv(os.path.join(REPORT_DIR, "confusion_matrix_best_model.csv"))

    # Save the best model pipeline (preprocessing + classifier together)
    model_path = os.path.join(MODEL_DIR, "income_model.pkl")
    joblib.dump(best_pipeline, model_path)
    print(f"Saved best model pipeline to {model_path}")

    # Save metadata (which model, metrics, feature lists) for the app to use
    metadata = {
        "best_model": best_model_name,
        "metrics": results[best_model_name],
        "all_results": results,
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
    }
    with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {MODEL_DIR}/model_metadata.json")

    # Save unique categorical values so the Flask form can build dropdowns
    categorical_options = {col: sorted(df[col].dropna().unique().tolist())
                            for col in CATEGORICAL_COLUMNS}
    with open(os.path.join(MODEL_DIR, "categorical_options.json"), "w") as f:
        json.dump(categorical_options, f, indent=2)
    print(f"Saved categorical options to {MODEL_DIR}/categorical_options.json")


if __name__ == "__main__":
    main()
