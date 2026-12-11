# Student Dropout Risk Predictor

A Streamlit web app that estimates the probability that a university student drops out, based on academic performance after one or two semesters, tuition status, scholarship and personal data. For every prediction, the app shows a SHAP waterfall chart that explains which factors pushed the risk up or down.

This is a student project (MSc Machine Learning, Team 1). It is not a tool for making decisions about individual students.

**Live app:** https://dropout-app-team1.streamlit.app

## Dataset

UCI "Predict Students' Dropout and Academic Success": 4,424 students, 36 features, target with three classes: `Dropout`, `Enrolled`, `Graduate`.

The classes are imbalanced (Graduate ~50%, Dropout ~32%, Enrolled ~18%), so the project uses stratified splits and macro-F1 as the main metric.

## Model

The final model is an **XGBoost classifier** inside a single scikit-learn `Pipeline`:

1. `ColumnTransformer`: median or most-frequent imputation, one-hot encoding of category codes (rare codes merged), scaling, and engineered features (semester approval rates, evaluation success, change in approved units, missing-grade indicators, log of age).
2. `SelectKBest` (mutual information, k = 40).
3. `XGBClassifier`, tuned with `RandomizedSearchCV` and early stopping.

The whole pipeline is saved in `models/dropout_model.joblib`, so the app applies the same preprocessing as in training.

### Evaluation (hold-out test set, 885 students)

| Model | CV macro-F1 | Test macro-F1 | Dropout recall | Enrolled F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.703 | 0.690 | 0.732 | 0.457 | 0.884 |
| Random Forest (tuned) | 0.713 | 0.705 | 0.722 | 0.512 | 0.884 |
| SVM, RBF (tuned) | 0.697 | 0.678 | 0.750 | 0.400 | 0.873 |
| **XGBoost (tuned + early stopping)** | 0.706 | 0.705 | **0.761** | 0.479 | **0.889** |

Random Forest had the highest CV macro-F1, which was the selection rule. XGBoost was chosen for the app because it has the highest Dropout recall and the best ROC-AUC and PR-AUC, which matter most for early warning. The difference in CV macro-F1 is smaller than the fold-to-fold standard deviation. The trade-off is discussed in the report.

## Explanations

Each prediction includes a SHAP waterfall chart for the `Dropout` class. For XGBoost, SHAP values are in **log-odds units**. Red bars increase the dropout risk, blue bars decrease it.

## Project structure

```
.
├── app.py              # Streamlit UI: inputs, results, SHAP chart
├── inference.py        # model loading, validation, predictions, demo fallback
├── explainer.py        # SHAP helpers, waterfall chart, plain-language summary
├── features.py         # preprocessing functions required to load the saved pipeline
├── models/
│   └── dropout_model.joblib
├── requirements.txt
└── .gitignore
```

`features.py` must stay in the repository and keep its module name. The saved pipeline refers to these functions by name, so loading fails without it.

## Running locally

Requirements: Python 3.11 or newer (the app is deployed on 3.14).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

If `models/dropout_model.joblib` is missing or cannot be loaded, the app starts in **demo mode**: it uses a small placeholder model and shows a warning banner. The demo model is not a research result.

## Using the app

1. Enter the student's semester data in the sidebar, or click **High risk** or **Low risk** to load an example.
2. Read the dropout probability, the predicted class and the probabilities for all three classes.
3. Read the SHAP waterfall chart to see which factors drive the prediction.

The app warns about inconsistent input, for example more passed courses than enrolled courses.

## Deployment

The app is deployed on Streamlit Community Cloud from this repository:

1. Push the repository to GitHub, including `models/dropout_model.joblib` (the file is small, about 0.1 MB).
2. In Streamlit Community Cloud, click **Create app**, select the repository and branch `main`, and set the main file to `app.py`.
3. After each push, use **Reboot app** if the change does not appear.

Library versions are pinned in `requirements.txt` to match the training environment. Changing them can cause warnings or wrong results when the saved model is loaded.

## Limitations

- The dataset has no information about motivation, health, family or job changes. Some students who drop out after good academic results cannot be identified.
- Enrolled is the hardest class: students still studying look similar to both dropouts and graduates.
- The gender analysis uses small groups. Do not use the app for real decisions before a fairness check on a larger sample.
- Probabilities are model estimates from past data, not calibrated real-world risks.

## Team

- Tokenov Bekzhan — Feature Engineer
- Baishiganov Alisher — Deployment Lead
- Zhanysbek Bekzat — Modelling Lead
- Amanzholov Damir — Report Lead

KBTU, MSc Machine Learning, 2026.
