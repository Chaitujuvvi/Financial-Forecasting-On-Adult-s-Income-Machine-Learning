"""
eda.py
------
Exploratory Data Analysis for the Adult Income dataset.
Generates summary statistics and saves visualization plots to the
`reports/figures` directory. Run this once to understand the data
before training (and to get plots/screenshots for your project report).

Usage:
    python src/eda.py
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed, just save to file
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.dirname(__file__))
from preprocess import load_raw_data, clean_data, NUMERICAL_COLUMNS

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "adult_income.csv")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_style("whitegrid")


def run_eda():
    df = load_raw_data(DATA_PATH)
    df = clean_data(df)

    print("=" * 60)
    print("DATASET SHAPE:", df.shape)
    print("=" * 60)
    print(df.describe(include="all").T)
    print("\nIncome class distribution:\n", df["income"].value_counts())
    print("\nIncome class distribution (%):\n",
          df["income"].value_counts(normalize=True) * 100)

    # 1. Target class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x="income", data=df, palette="viridis")
    plt.title("Income Class Distribution")
    plt.xlabel("Income Bracket")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "01_income_distribution.png"), dpi=150)
    plt.close()

    # 2. Age distribution by income
    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x="age", hue="income", multiple="stack", bins=30, palette="viridis")
    plt.title("Age Distribution by Income Bracket")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "02_age_by_income.png"), dpi=150)
    plt.close()

    # 3. Education level vs income
    plt.figure(figsize=(9, 5))
    order = df.groupby("education")["income_binary"].mean().sort_values().index
    sns.countplot(y="education", hue="income", data=df, order=order, palette="viridis")
    plt.title("Education Level vs Income")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "03_education_vs_income.png"), dpi=150)
    plt.close()

    # 4. Hours per week vs income
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="income", y="hours_per_week", data=df, palette="viridis")
    plt.title("Hours Worked per Week by Income Bracket")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "04_hours_vs_income.png"), dpi=150)
    plt.close()

    # 5. Occupation vs income proportion
    plt.figure(figsize=(8, 6))
    occ_income = df.groupby("occupation")["income_binary"].mean().sort_values()
    occ_income.plot(kind="barh", color="teal")
    plt.title("Proportion Earning >50K by Occupation")
    plt.xlabel("Proportion >50K")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "05_occupation_vs_income.png"), dpi=150)
    plt.close()

    # 6. Correlation heatmap (numeric features)
    plt.figure(figsize=(7, 5))
    corr = df[NUMERICAL_COLUMNS + ["income_binary"]].corr()
    sns.heatmap(corr, annot=True, cmap="viridis", fmt=".2f")
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "06_correlation_heatmap.png"), dpi=150)
    plt.close()

    # 7. Gender vs income
    plt.figure(figsize=(6, 4))
    sns.countplot(x="sex", hue="income", data=df, palette="viridis")
    plt.title("Gender vs Income")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "07_gender_vs_income.png"), dpi=150)
    plt.close()

    print(f"\nSaved 7 plots to: {FIG_DIR}")


if __name__ == "__main__":
    run_eda()
