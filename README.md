# Loan Default Prediction — End-to-End scikit-learn Project
![CI](https://github.com/Nigel2399/loan-default-ml/actions/workflows/ci.yml/badge.svg)
Predicts whether a loan applicant will default, built the way ML teams structure production projects:
config-driven scripts, a single sklearn Pipeline for preprocessing + model, honest evaluation on a locked test set, and tests.

## Results (test set, 4,000 unseen loans)

| Metric | Score |
|---|---|
| ROC-AUC | 0.788 |
| Recall (defaulters caught) | 0.65 |
| Precision | 0.44 |
| Model | Logistic Regression (tuned with GridSearchCV) |

CV ROC-AUC (0.790) ≈ test ROC-AUC (0.788) → no overfitting.

## Project structure

```
loan-default-ml/
├── configs/config.yaml      # all paths & settings
├── data/
│   ├── raw/                 # messy source data (not in git)
│   ├── processed/           # cleaned + train/test (not in git)
│   └── new/applicants.csv   # sample new applicants
├── notebooks/
│   ├── 01_eda.ipynb         # data exploration
│   └── 02_experiments.ipynb # model comparison with cross-validation
├── src/
│   ├── generate_data.py     # creates synthetic dataset
│   ├── clean_data.py        # duplicates, spelling, impossible values
│   ├── split_data.py        # stratified train/test split
│   ├── features.py          # custom transformer + ColumnTransformer Pipeline
│   ├── train.py             # GridSearchCV / RandomizedSearchCV, saves best model
│   ├── evaluate.py          # threshold tuning, test metrics, charts
│   └── predict.py           # scores new applicants
├── tests/                   # pytest
├── models/                  # trained model (not in git)
└── reports/                 # metrics & charts (not in git)
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows
pip install -r requirements.txt
# Option 1: run everything with one command
python run_pipeline.py

# Option 2: run each step yourself
python src/generate_data.py
python src/clean_data.py
python -m src.split_data
python -m src.train
python -m src.evaluate
python -m src.predict --input data/new/applicants.csv --output reports/predictions.csv

python -m pytest -v
```

## scikit-learn concepts used

`Pipeline` · `ColumnTransformer` · custom `BaseEstimator`/`TransformerMixin` · `SimpleImputer` ·
`StandardScaler` · `OneHotEncoder` · `OrdinalEncoder` · `StratifiedKFold` · `cross_validate` ·
`GridSearchCV` · `RandomizedSearchCV` · `cross_val_predict` · threshold tuning · `joblib` model persistence