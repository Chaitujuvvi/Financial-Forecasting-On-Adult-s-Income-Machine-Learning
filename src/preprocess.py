"""
preprocess.py
--------------
Data cleaning and preprocessing utilities for the Adult Income dataset.

This module is shared by both the training script (train_model.py) and the
Flask web app (app/app.py) so that the exact same transformations are applied
at training time and at prediction time.
"""

import pandas as pd
import numpy as np

# Columns in the order they appear in the raw UCI/Kaggle Adult Income dataset
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
]

# Categorical columns that need encoding
CATEGORICAL_COLUMNS = [
    "workclass", "education", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country"
]

# Numerical columns used as model features
NUMERICAL_COLUMNS = [
    "age", "fnlwgt", "education_num", "capital_gain",
    "capital_loss", "hours_per_week"
]

TARGET_COLUMN = "income"


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw CSV (already has headers + '?' as NaN) into a DataFrame."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset:
    - Strip whitespace from string columns
    - Fill missing categorical values with the mode of that column
    - Drop duplicate rows
    - Normalize the target column to a binary 0/1 label
    """
    df = df.copy()

    # Strip whitespace from all string/object columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # Replace any remaining '?' with NaN (in case not already handled)
    df = df.replace("?", np.nan)

    # Fill missing categorical values with mode (most frequent value)
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode(dropna=True)[0]
            df[col] = df[col].fillna(mode_val)

    # Drop exact duplicate rows
    df = df.drop_duplicates()

    # Normalize target column: it can appear as "<=50K", "<=50K.", ">50K", ">50K."
    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = (
            df[TARGET_COLUMN]
            .astype(str)
            .str.strip()
            .str.replace(".", "", regex=False)
        )
        df["income_binary"] = (df[TARGET_COLUMN] == ">50K").astype(int)

    df = df.reset_index(drop=True)
    return df


def remove_outliers_iqr(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Remove rows where numeric columns fall outside 1.5*IQR (used during EDA/training only)."""
    df = df.copy()
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df.reset_index(drop=True)
