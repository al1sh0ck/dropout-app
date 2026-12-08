import pandas as pd
import streamlit as st

import explainer as ex
import inference as inf

st.set_page_config(page_title="Dropout Risk Predictor", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    return inf.load_bundle()


def apply_preset(preset):
    for key, value in preset.items():
        st.session_state[key] = value


for key, value in inf.LOW_RISK_PRESET.items():
    st.session_state.setdefault(key, value)

bundle = get_bundle()

# ---------- Sidebar: input ----------
with st.sidebar:
    st.header("Student data")
    c1, c2 = st.columns(2)
    c1.button("High risk", on_click=apply_preset, args=(inf.HIGH_RISK_PRESET,))
    c2.button("Low risk", on_click=apply_preset, args=(inf.LOW_RISK_PRESET,))

    st.subheader("Semester 1")
    st.number_input("Enrolled courses", min_value=0, max_value=30, key="sem1_enrolled")
    st.number_input("Passed courses", min_value=0, max_value=30, key="sem1_approved")
    st.number_input("Exams taken", min_value=0, max_value=50, key="sem1_evaluations")
    st.number_input("Average grade (0 = no grade)", min_value=0.0, max_value=20.0, step=0.1, key="sem1_grade")

    st.subheader("Semester 2")
    st.number_input("Enrolled courses ", min_value=0, max_value=30, key="sem2_enrolled")
    st.number_input("Passed courses ", min_value=0, max_value=30, key="sem2_approved")
    st.number_input("Exams taken ", min_value=0, max_value=50, key="sem2_evaluations")
    st.number_input("Average grade (0 = no grade) ", min_value=0.0, max_value=20.0, step=0.1, key="sem2_grade")

    st.subheader("Personal and financial data")
    st.checkbox("Tuition paid on time", key="tuition_fees_up_to_date")
    st.checkbox("Has outstanding debt", key="debtor")
    st.checkbox("Receives a scholarship or grant", key="scholarship_holder")
    st.slider("Age at enrollment", 17, 70, key="age_at_enrollment")
    st.number_input("Admission score", min_value=0.0, max_value=200.0, step=1.0, key="admission_grade")
    st.radio("Gender", options=[1, 0], format_func=lambda v: "Male" if v == 1 else "Female",
             key="gender", horizontal=True)

# ---------- Main area: result ----------
values = {k: st.session_state[k] for k in inf.UI_KEYS}

st.title("Student Dropout Risk Predictor")
st.caption(
    "A tree-based model trained on the UCI Predict Students' Dropout and Academic Success dataset "
    "(4,424 students). It estimates the probability that a student drops out, using academic results "
    "after one or two semesters, tuition status, scholarship and personal data. "
    "The SHAP chart shows which factors drove the prediction. "
    "This is a student project, not a tool for decisions about individual students."
)

if bundle.mode == "demo":
    st.warning("Demo mode: the prediction comes from a placeholder model. When dropout_model.joblib "
               "appears in the models folder, the app switches to the final model automatically.")
if bundle.load_error:
    st.error(bundle.load_error)
for message in inf.validate(values):
    st.warning(message)

try:
    pred = inf.predict(bundle, values)
except Exception as exc:
    st.error(f"Could not make a prediction: {exc}")
    st.stop()

col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Dropout probability", f"{pred.dropout_prob:.0%}")
    st.metric("Prediction", inf.LABEL_TEXT.get(pred.label, pred.label))
    st.write(f"Risk level: **{inf.risk_level(pred.dropout_prob)}**")
with col2:
    st.progress(min(max(pred.dropout_prob, 0.0), 1.0), text="Dropout risk")
    if pred.shap_values is not None:
        st.info(ex.summary_text(pred.shap_values, pred.feature_names))

st.subheader("Probabilities by class")
st.dataframe(
    pd.DataFrame({"Outcome": [inf.LABEL_TEXT.get(k, k) for k in pred.proba],
                  "Probability": list(pred.proba.values())}),
    hide_index=True,
    column_config={"Probability": st.column_config.ProgressColumn(
        format="percent", min_value=0.0, max_value=1.0)},
)

units = "log-odds units" if inf.uses_log_odds(bundle) else "probability units"

st.subheader("Why this prediction")
if pred.shap_values is None:
    st.info("A SHAP explanation is not available for this model type.")
else:
    fig = ex.waterfall_figure(pred.shap_values, pred.base_value, pred.feature_values, pred.feature_names)
    st.pyplot(fig, clear_figure=True, bbox_inches="tight")
    st.caption(f"Red bars increase the dropout risk, blue bars decrease it. Values are in {units}, "
               "from the average prediction to this student's prediction.")

with st.expander("Entered data"):
    st.dataframe(pd.DataFrame(list(values.items()), columns=["Field", "Value"]), hide_index=True)