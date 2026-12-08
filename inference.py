"""Model loading and predictions. Does not depend on Streamlit."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import explainer as ex
import features  # noqa: F401  needed so joblib can find the preprocessing functions

MODEL_PATH = Path("models/dropout_model.joblib")
TREE_MODELS = {"RandomForestClassifier", "XGBClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier"}

# 36 dataset columns in the original order, with the same types as during training
RAW_DEFAULTS = {
    "marital_status": 1, "application_mode": 17, "application_order": 1, "course": 9254,
    "daytime_evening_attendance": 1, "previous_qualification": 1, "previous_qualification_grade": 130.0,
    "nacionality": 1, "mothers_qualification": 19, "fathers_qualification": 19,
    "mothers_occupation": 5, "fathers_occupation": 9, "admission_grade": 125.0,
    "displaced": 0, "educational_special_needs": 0, "debtor": 0, "tuition_fees_up_to_date": 1,
    "gender": 1, "scholarship_holder": 0, "age_at_enrollment": 19, "international": 0,
    "sem1_credited": 0, "sem1_enrolled": 6, "sem1_evaluations": 7, "sem1_approved": 5,
    "sem1_grade": 12.0, "sem1_without_evaluations": 0,
    "sem2_credited": 0, "sem2_enrolled": 6, "sem2_evaluations": 7, "sem2_approved": 5,
    "sem2_grade": 12.0, "sem2_without_evaluations": 0,
    "unemployment_rate": 11.0, "inflation_rate": 1.0, "gdp": 0.0,
}

# Fields shown in the UI. The rest come from RAW_DEFAULTS.
LOW_RISK_PRESET = {
    "sem1_enrolled": 6, "sem1_approved": 6, "sem1_evaluations": 7, "sem1_grade": 13.5,
    "sem2_enrolled": 6, "sem2_approved": 6, "sem2_evaluations": 7, "sem2_grade": 13.8,
    "tuition_fees_up_to_date": True, "debtor": False, "scholarship_holder": True,
    "age_at_enrollment": 18, "gender": 0, "admission_grade": 140.0,
}
HIGH_RISK_PRESET = {
    "sem1_enrolled": 6, "sem1_approved": 0, "sem1_evaluations": 6, "sem1_grade": 0.0,
    "sem2_enrolled": 6, "sem2_approved": 0, "sem2_evaluations": 6, "sem2_grade": 0.0,
    "tuition_fees_up_to_date": False, "debtor": True, "scholarship_holder": False,
    "age_at_enrollment": 27, "gender": 1, "admission_grade": 118.0,
}
UI_KEYS = list(LOW_RISK_PRESET)
BOOL_KEYS = {"tuition_fees_up_to_date", "debtor", "scholarship_holder"}

DEMO_FEATURES = ["sem1_approval_rate", "sem2_approval_rate", "tuition_fees_up_to_date", "debtor", "age_at_enrollment"]
DEMO_CLASSES = ["Not dropout", "Dropout"]
LABEL_TEXT = {"Dropout": "Dropout", "Enrolled": "Enrolled", "Graduate": "Graduate", "Not dropout": "Not dropout"}


@dataclass
class Bundle:
    mode: str                      # "model" (final model) or "demo" (placeholder)
    classes: list
    dropout_index: int
    pipeline: object = None
    explainer: object = None
    demo_model: object = None
    load_error: str = ""
    model_name: str = ""


@dataclass
class Prediction:
    mode: str
    proba: dict
    dropout_prob: float
    label: str
    shap_values: np.ndarray | None = None
    base_value: float | None = None
    feature_values: np.ndarray | None = None
    feature_names: list = field(default_factory=list)


def risk_level(p):
    """Thresholds are placeholders: agree them with the team."""
    if p >= 0.6:
        return "high"
    if p >= 0.3:
        return "medium"
    return "low"


def validate(values):
    """Logical checks on the entered data. Returns a list of warnings."""
    warnings = []
    for s in ("sem1", "sem2"):
        n = s[-1]
        if values[f"{s}_approved"] > values[f"{s}_enrolled"]:
            warnings.append(f"In semester {n}, passed courses exceed enrolled courses.")
        if values[f"{s}_approved"] == 0 and values[f"{s}_grade"] > 0:
            warnings.append(f"Semester {n} has 0 passed courses but a grade is entered. Set the grade to 0.")
        if values[f"{s}_approved"] > 0 and values[f"{s}_grade"] == 0:
            warnings.append(f"Semester {n} has passed courses, but a grade of 0 means 'no grade'.")
    return warnings


def _normalize(values):
    return {k: (int(v) if k in BOOL_KEYS else v) for k, v in values.items()}


def _train_demo_model(seed=42):
    """Educational placeholder: logistic regression on synthetic data.

    Used only until the final model is available. It is not a research result.
    """
    rng = np.random.default_rng(seed)
    n = 3000
    rate1 = rng.beta(2.0, 1.2, n)
    rate2 = np.clip(rate1 + rng.normal(0, 0.15, n), 0, 1)
    tuition = rng.binomial(1, 0.85, n)
    debtor = rng.binomial(1, 0.12, n)
    age = np.clip(rng.normal(21, 5, n), 17, 60)
    z = 1.2 - 3.0 * rate2 - 2.0 * rate1 + 1.2 * (1 - tuition) + 1.5 * debtor + 0.04 * (age - 20)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    X = np.column_stack([rate1, rate2, tuition, debtor, age])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, y)
    return model, X


def _build_demo_bundle(error=""):
    model, X = _train_demo_model()
    background = X[np.random.default_rng(42).choice(len(X), 100, replace=False)]
    explainer = shap.KernelExplainer(model.predict_proba, background)
    return Bundle(mode="demo", classes=DEMO_CLASSES, dropout_index=1,
                  explainer=explainer, demo_model=model, load_error=error)


def load_bundle() -> Bundle:
    """Loads the final model if it exists. On any error, falls back to demo mode."""
    if not MODEL_PATH.exists():
        return _build_demo_bundle()
    try:
        payload = joblib.load(MODEL_PATH)
        pipeline = payload["pipeline"]
        classes = list(payload.get("classes", ["Dropout", "Enrolled", "Graduate"]))
        model = pipeline.named_steps["model"]
        explainer = None
        if type(model).__name__ in TREE_MODELS:
            explainer = shap.TreeExplainer(model)
        return Bundle(mode="model", classes=classes, dropout_index=classes.index("Dropout"),
                      pipeline=pipeline, explainer=explainer,
                      model_name=type(model).__name__)
    except Exception as exc:  # show the error in the UI instead of crashing the app
        return _build_demo_bundle(error=f"Could not load the model: {exc}. Running in demo mode.")


def _feature_names(pre, n):
    try:
        raw = list(pre.get_feature_names_out())
    except Exception:
        raw = [f"feature_{i}" for i in range(n)]
    return [ex.clean_name(r) for r in raw]


def _predict_model(bundle, values):
    X = pd.DataFrame([{**RAW_DEFAULTS, **_normalize(values)}])[list(RAW_DEFAULTS)]
    proba = bundle.pipeline.predict_proba(X)[0]
    proba_dict = {c: float(p) for c, p in zip(bundle.classes, proba)}
    label = bundle.classes[int(np.argmax(proba))]

    shap_row = base = feat_vals = None
    names = []
    if bundle.explainer is not None:
        pre = bundle.pipeline[:-1]
        Xt = pre.transform(X)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        names = _feature_names(pre, Xt.shape[1])
        raw_sv = bundle.explainer.shap_values(Xt, check_additivity=False)
        shap_row = ex.class_shap(raw_sv, bundle.dropout_index)
        base = ex.class_base(bundle.explainer.expected_value, bundle.dropout_index)
        feat_vals = Xt[0]

    return Prediction(mode="model", proba=proba_dict,
                      dropout_prob=proba_dict.get("Dropout", 0.0), label=label,
                      shap_values=shap_row, base_value=base,
                      feature_values=feat_vals, feature_names=names)


def _demo_array(values):
    v = _normalize(values)
    rate1 = v["sem1_approved"] / v["sem1_enrolled"] if v["sem1_enrolled"] else 0.0
    rate2 = v["sem2_approved"] / v["sem2_enrolled"] if v["sem2_enrolled"] else 0.0
    return np.array([[rate1, rate2, v["tuition_fees_up_to_date"], v["debtor"],
                      float(v["age_at_enrollment"])]], dtype=float)


def _predict_demo(bundle, values):
    x = _demo_array(values)
    p = float(bundle.demo_model.predict_proba(x)[0, 1])
    raw_sv = bundle.explainer.shap_values(x, nsamples=200, silent=True)
    shap_row = ex.class_shap(raw_sv, 1)
    base = ex.class_base(bundle.explainer.expected_value, 1)
    return Prediction(mode="demo", proba={"Not dropout": 1 - p, "Dropout": p},
                      dropout_prob=p, label="Dropout" if p >= 0.5 else "Not dropout",
                      shap_values=shap_row, base_value=base,
                      feature_values=x[0], feature_names=[ex.friendly(f) for f in DEMO_FEATURES])


def predict(bundle, values):
    if bundle.mode == "model":
        return _predict_model(bundle, values)
    return _predict_demo(bundle, values)

LOG_ODDS_MODELS = {"XGBClassifier"}

def uses_log_odds(bundle):
    """XGBoost SHAP values are in log-odds; tree ensembles like Random Forest are in probability units."""
    return bundle.model_name in LOG_ODDS_MODELS