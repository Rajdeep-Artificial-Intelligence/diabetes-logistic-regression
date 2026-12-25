# Diabetes Prediction using Logistic Regression

A beginner-friendly machine learning project predicting diabetes (`Outcome`: `0` = No diabetes, `1` = Diabetes) on the Pima Indians Diabetes Database using a scikit-learn `Pipeline` (`SimpleImputer` → `StandardScaler` → `LogisticRegression`).

## Project Structure

- `diabetes_logistic_regression.ipynb` — Executed Jupyter notebook covering data inspection, invalid-zero cleaning, EDA, stratified train-test split, pipeline training, evaluation (metrics, confusion matrix, ROC-AUC), coefficient interpretation, and 5-fold cross-validation.
- `diabetes.csv` — Dataset file (Pima Indians Diabetes Database).
- `requirements.txt` — Python dependencies.

## Quick Start

```bash
# 1. Create and activate a virtual environment (optional)
python -m venv .venv

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook diabetes_logistic_regression.ipynb
```

## Author

- **Rajdeep Satapathy**
