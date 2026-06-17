# Financial Forecasting on Adult's Income — Machine Learning

A machine learning system that predicts an individual's income bracket (≤$50K or >$50K annually) from demographic and occupational data, and generates personalized financial/investment suggestions based on the prediction. Built as a final year project.

## Project Overview

This project addresses the problem of income estimation using supervised machine learning, then layers a simple rule-based financial advisory system on top of the prediction to make the output actionable for an end user.

**Core capabilities:**
- Predicts income bracket from 14 demographic/occupational attributes (age, education, occupation, hours worked, etc.)
- Compares three ML algorithms and automatically selects the best performer
- Provides a web interface (Flask) for entering data and viewing results
- Generates personalized budgeting, savings, and investment suggestions based on the predicted bracket

## Dataset

This project uses the **Adult Census Income dataset** (also distributed on Kaggle as "Adult Census Income Dataset"), originally from the UCI Machine Learning Repository. It contains 48,842 records extracted from 1994 US Census data, with attributes including age, workclass, education, marital status, occupation, relationship, race, sex, capital gain/loss, hours worked per week, and native country. The target variable is whether income exceeds $50K/year.

> Note: the raw CSV is included in `data/adult_income.csv` so the project runs out of the box. If you'd like to re-download it yourself, search "Adult Census Income" on Kaggle or use the UCI repository (`Adult` dataset).

## Project Structure

```
income-predictor/
├── data/
│   └── adult_income.csv          # Dataset (cleaned column headers)
├── src/
│   ├── preprocess.py             # Shared cleaning/preprocessing logic
│   ├── eda.py                    # Exploratory data analysis + plots
│   ├── train_model.py            # Trains & compares models, saves best one
│   └── financial_advisor.py      # Rule-based financial advice generator
├── models/
│   ├── income_model.pkl          # Saved trained pipeline (preprocessing + model)
│   ├── model_metadata.json       # Metrics & metadata for the chosen model
│   └── categorical_options.json  # Dropdown options used by the web form
├── app/
│   ├── app.py                    # Flask application
│   ├── templates/                # HTML templates (index, result, about)
│   └── static/style.css          # Stylesheet
├── reports/
│   ├── figures/                  # EDA plots (PNG)
│   ├── model_comparison.csv
│   └── confusion_matrix_best_model.csv
├── requirements.txt
└── README.md
```

## How It Works

1. **Preprocessing** (`src/preprocess.py`): missing categorical values are imputed using the mode; numerical features are standardized (z-score); categorical features are one-hot encoded; duplicate rows are removed.
2. **Model training** (`src/train_model.py`): trains Logistic Regression, Random Forest, and Gradient Boosting classifiers on an 80/20 stratified train-test split, evaluates each on accuracy, precision, recall, F1-score, and ROC-AUC, then saves the best model (selected by F1-score, since the classes are imbalanced ~76/24).
3. **Web app** (`app/app.py`): a Flask form collects the same 14 attributes, runs them through the saved pipeline, and displays the predicted bracket with the model's confidence.
4. **Financial advice layer** (`src/financial_advisor.py`): a transparent, rule-based system that maps the predicted bracket plus a few profile attributes (age, marital status, hours worked) to budgeting, savings, and investment suggestions.

## Setup & Usage

### 1. Clone and install dependencies
```bash
git clone <your-repo-url>
cd income-predictor
pip install -r requirements.txt
```

### 2. (Optional) Re-run EDA
```bash
python src/eda.py
```
This regenerates the plots in `reports/figures/`.

### 3. (Optional) Re-train the model
```bash
python src/train_model.py
```
This regenerates `models/income_model.pkl`, `model_metadata.json`, and `categorical_options.json`. A pre-trained model is already included, so this step is optional.

### 4. Run the web app
```bash
python app/app.py
```
Then open **http://127.0.0.1:5000** in your browser.

## Model Performance

| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 85.21%   | 73.12%    | 60.45% | 66.18%   | 0.907   |
| Random Forest        | 86.61%   | 79.42%    | 59.46% | 68.00%   | 0.919   |
| **Gradient Boosting** (selected) | **87.21%** | **78.97%** | **63.48%** | **70.38%** | **0.926** |

Gradient Boosting was selected as the final model since it achieved the highest F1-score and ROC-AUC, which matter more than raw accuracy here given the class imbalance in the dataset.

## Tech Stack

- **Language:** Python 3
- **ML:** scikit-learn (Logistic Regression, Random Forest, Gradient Boosting)
- **Data handling:** pandas, NumPy
- **Visualization:** matplotlib, seaborn
- **Web framework:** Flask
- **Model persistence:** joblib

## Limitations & Future Work

- The dataset is from 1994 US Census data; income thresholds and occupational categories don't reflect current economic conditions.
- The financial advice layer is rule-based for transparency and explainability, not a separate trained model — this could be extended with a more sophisticated recommendation engine.
- The model only outputs a binary bracket (≤50K / >50K) rather than a continuous income estimate; a regression-based extension could provide a numeric estimate.
- No authentication/persistence layer — predictions are not saved between sessions.

## Author

Project built as a final year submission. Contributions and suggestions welcome via issues/PRs.
