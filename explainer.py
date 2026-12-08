"""SHAP explanations, plots and plain-language text for the user."""
import re

import matplotlib.pyplot as plt
import numpy as np
import shap
import io

plt.rcParams["text.parse_math"] = False

FRIENDLY = {
    "sem1_approval_rate": "share of passed courses, semester 1",
    "sem2_approval_rate": "share of passed courses, semester 2",
    "sem1_approved": "passed courses, semester 1",
    "sem2_approved": "passed courses, semester 2",
    "sem1_enrolled": "enrolled courses, semester 1",
    "sem2_enrolled": "enrolled courses, semester 2",
    "sem1_evaluations": "exams taken, semester 1",
    "sem2_evaluations": "exams taken, semester 2",
    "sem1_grade": "average grade, semester 1",
    "sem2_grade": "average grade, semester 2",
    "sem1_eval_success": "exam pass rate, semester 1",
    "sem2_eval_success": "exam pass rate, semester 2",
    "missing_sem1_grade": "no grade for semester 1",
    "missing_sem2_grade": "no grade for semester 2",
    "delta_approved": "change in passed courses from semester 1 to 2",
    "tuition_fees_up_to_date": "tuition paid on time",
    "debtor": "outstanding debt",
    "scholarship_holder": "scholarship or grant",
    "age_at_enrollment": "age at enrollment",
    "admission_grade": "admission score",
    "gender": "gender",
    "international": "international student",
    "daytime_evening_attendance": "study format",
    "displaced": "displaced person",
    # demo model
    "sem1_approval_rate_demo": "share of passed courses, semester 1",
}

CATEGORY_LABELS = {
    "course_": "course (code)",
    "application_mode_": "application mode (code)",
    "previous_qualification_": "previous qualification (code)",
    "mothers_occupation_": "mother's occupation (code)",
    "fathers_occupation_": "father's occupation (code)",
    "mothers_qualification_": "mother's qualification (code)",
    "fathers_qualification_": "father's qualification (code)",
    "marital_status_": "marital status (code)",
}


def clean_name(raw):
    """Turns a pipeline feature name (e.g. 'cat__course_9119') into a short name."""
    name = re.sub(r"^(cat|num|grade|log|credited)__", "", raw)
    name = re.sub(r"__(ratio|diff|any)$", "", name)
    name = name.replace("missingindicator_", "missing_")
    name = re.sub(r"__missing_ratio$", "_missing", name)
    return name


def friendly(name):
    if name in FRIENDLY:
        return FRIENDLY[name]
    for prefix, label in CATEGORY_LABELS.items():
        if name.startswith(prefix):
            code = name[len(prefix):]
            return f"{label} {code}" if code.isdigit() else label
    return name


def class_shap(raw, class_index):
    """Gets the SHAP values of one class for one student.

    Different shap versions return either a list per class or an array (n, features, classes).
    """
    arr = np.asarray(raw[class_index]) if isinstance(raw, list) else np.asarray(raw)
    if arr.ndim == 3:
        arr = arr[:, :, class_index]
    return arr[0]


def class_base(expected_value, class_index):
    ev = np.atleast_1d(np.asarray(expected_value, dtype=float))
    return float(ev[class_index]) if ev.size > 1 else float(ev[0])

def waterfall_figure(shap_row, base_value, feature_values, feature_names, max_display=10):
    """Waterfall chart drawn with plain matplotlib (fixed scale, fixed font sizes, fixed margins)."""
    plt.close("all")
    values = np.asarray(shap_row, dtype=float)
    order = np.argsort(-np.abs(values))[:max_display]
    rest = float(values.sum() - values[order].sum())

    names = [str(feature_names[i]) for i in order]
    contribs = [float(values[i]) for i in order]
    if abs(rest) > 1e-9:
        names.append(f"{len(values) - len(order)} other features")
        contribs.append(rest)

    with plt.rc_context({"text.parse_math": False, "font.size": 12}):
        fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=100)

        cum = float(base_value)
        for y, (name, v) in enumerate(zip(names, contribs)):
            left = cum if v >= 0 else cum + v
            color = "#d62728" if v > 0 else "#1f77b4"  # red = raises dropout risk, blue = lowers it
            ax.barh(y, abs(v), left=left, color=color, height=0.6)
            ax.text(max(cum, cum + v), y, f"  {v:+.3f}", va="center", fontsize=12)
            cum += v

        path = [float(base_value)]
        for v in contribs:
            path.append(path[-1] + v)
        x_min = min(-3.0, min(path) - 0.5, 0.0 - 0.5)
        x_max = max(3.0, max(path) + 1.5)  # +1.5 оставляет место для подписей справа
        ax.set_xlim(x_min, x_max)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=12)
        ax.invert_yaxis()
        ax.axvline(float(base_value), color="grey", linestyle="--", linewidth=0.8)
        ax.axvline(cum, color="black", linewidth=0.8)
        ax.set_xlabel("contribution to dropout prediction (log-odds)", fontsize=12)
        ax.set_title(f"Base value {float(base_value):.3f} -> prediction {cum:.3f}", fontsize=13)

        fig.subplots_adjust(left=0.45, right=0.96, top=0.90, bottom=0.14)
    return fig


def summary_text(shap_row, feature_names, n=3):
    """Short plain-language explanation: which factors raise and which lower the risk."""
    order = np.argsort(-np.abs(shap_row))[:n]
    up = [friendly(feature_names[i]) for i in order if shap_row[i] > 0]
    down = [friendly(feature_names[i]) for i in order if shap_row[i] < 0]
    parts = []
    if up:
        parts.append("Raise the dropout risk: " + ", ".join(up) + ".")
    if down:
        parts.append("Lower the risk: " + ", ".join(down) + ".")
    return " ".join(parts) or "No single factor noticeably affected the prediction."


def figure_png(fig, dpi=100):
    """Turns the figure into a PNG of fixed pixel size, so Streamlit does not rescale it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return buf