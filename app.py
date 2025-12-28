# app.py
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import pickle
from pathlib import Path

st.set_page_config(page_title="CKD Prediction", layout="centered")

FEATURE_LABELS = {
    "age": "Age (years)",
    "bp": "Blood Pressure (mmHg)",
    "sg": "Specific Gravity",
    "al": "Albumin (0–5)",
    "su": "Sugar (0–5)",
    "bgr": "Blood Glucose Random (mg/dL)",
    "bu": "Blood Urea (mg/dL)",
    "sc": "Serum Creatinine (mg/dL)",
    "sod": "Sodium (mEq/L)",
    "pot": "Potassium (mEq/L)",
    "hemo": "Hemoglobin (g/dL)",
    "pcv": "Packed Cell Volume (%)",
    "wc": "White Blood Cell Count (cells/cumm)",
    "rc": "Red Blood Cell Count (millions/cumm)",

    "rbc": "Red Blood Cells",
    "pc": "Pus Cell",
    "pcc": "Pus Cell Clumps",
    "ba": "Bacteria",
    "htn": "Hypertension",
    "dm": "Diabetes Mellitus",
    "cad": "Coronary Artery Disease",
    "appet": "Appetite",
    "pe": "Pedal Edema",
    "ane": "Anemia"
}

FEATURE_HELP = {
    "age": "0–120 years.",
    "bp": "Typical range ~50–200 mmHg.",
    "sg": "Typical values around 1.005–1.025.",
    "sc": "Often elevated in CKD.",
    "hemo": "Low values can indicate anemia.",
}

def ui_label(col_name: str) -> str:
    return FEATURE_LABELS.get(col_name, col_name)

def ui_help(col_name: str) -> str:
    return FEATURE_HELP.get(col_name, "")

# ===== numeric rules you will update later =====
NUMERIC_RULES = {
    "age":  {"min": 0,    "max": 120,   "step": 1.0,   "format": "%0.0f"},
    "bp":   {"min": 0,    "max": 250,   "step": 1.0,   "format": "%0.0f"},
    "sg":   {"min": 1.000,"max": 1.030, "step": 0.001, "format": "%0.3f"},
    "al":   {"min": 0,    "max": 5,     "step": 1.0,   "format": "%0.0f"},
    "su":   {"min": 0,    "max": 5,     "step": 1.0,   "format": "%0.0f"},
    "bgr":  {"min": 0,    "max": 600,   "step": 1.0,   "format": "%0.0f"},
    "bu":   {"min": 0,    "max": 300,   "step": 1.0,   "format": "%0.0f"},
    "sc":   {"min": 0.0,  "max": 20.0,  "step": 0.1,   "format": "%0.1f"},
    "sod":  {"min": 0,    "max": 200,   "step": 1.0,   "format": "%0.0f"},
    "pot":  {"min": 0.0,  "max": 10.0,  "step": 0.1,   "format": "%0.1f"},
    "hemo": {"min": 0.0,  "max": 25.0,  "step": 0.1,   "format": "%0.1f"},
    "pcv":  {"min": 0,    "max": 70,    "step": 1.0,   "format": "%0.0f"},
    "wc":   {"min": 0,    "max": 50000, "step": 100.0, "format": "%0.0f"},
    "rc":   {"min": 0.0,  "max": 10.0,  "step": 0.1,   "format": "%0.1f"},
}

GENERIC_NUM_RULE = {"min": 0.0, "max": 1e6, "step": 1.0, "format": "%0.2f"}

@st.cache_resource
def load_objects():
    def smart_load(filename: str):
        p = Path(filename)
        try:
            return joblib.load(p)
        except Exception:
            pass
        with open(p, "rb") as f:
            return pickle.load(f)

    model = smart_load("best_model.pkl")
    encoders = smart_load("encoder.pkl")
    artifacts = smart_load("artifacts.pkl")
    return model, encoders, artifacts


# ✅ MODIFIED HERE (robust categorical mode handling)
def build_input_row(user_inputs, artifacts, encoders):
    feature_order = artifacts["feature_order"]
    num_cols = artifacts["num_cols"]
    cat_cols = artifacts["cat_cols"]
    num_imputer_values = artifacts["num_imputer_values"]
    cat_imputer_values = artifacts["cat_imputer_values"]

    row = {col: user_inputs.get(col, None) for col in feature_order}

    # numeric
    for col in num_cols:
        v = row.get(col, None)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            row[col] = float(num_imputer_values[col])
        else:
            row[col] = float(v)

    # categorical (robust: mode can be int OR string like "normal")
    for col in cat_cols:
        le = encoders[col]
        v = row.get(col)

        if v is None or str(v).strip() == "":
            mode_val = cat_imputer_values.get(col, None)

            # Case 1: mode stored as encoded int (or digit-string: "0", "1")
            if isinstance(mode_val, (int, np.integer)) or (
                isinstance(mode_val, str) and mode_val.strip().isdigit()
            ):
                mode_int = int(mode_val)
                if 0 <= mode_int < len(le.classes_):
                    v = le.classes_[mode_int]
                else:
                    v = le.classes_[0]

            # Case 2: mode stored as raw label (e.g., "normal")
            else:
                v = str(mode_val).strip() if mode_val is not None else le.classes_[0]
                if v not in set(le.classes_.tolist()):
                    v = le.classes_[0]
        else:
            v = str(v).strip()
            if v not in set(le.classes_.tolist()):
                v = le.classes_[0]

        row[col] = int(le.transform([v])[0])

    return pd.DataFrame([row], columns=feature_order)


def numeric_input_with_range(col_name: str, rules: dict, default_value: float):
    """
    number_input + show range under the field
    """
    label = ui_label(col_name)
    help_txt = ui_help(col_name)

    val = st.number_input(
        label=label,
        min_value=float(rules["min"]),
        max_value=float(rules["max"]),
        value=float(default_value),
        step=float(rules["step"]),
        format=rules["format"],
        help=help_txt if help_txt else None,
        key=f"num_{col_name}",
    )

    st.caption(f"Allowed range: {rules['min']} → {rules['max']}")
    return val


def main():
    model, encoders, artifacts = load_objects()

    st.title("Chronic Kidney Disease (CKD) Prediction")

    st.markdown(
        """
        #### Done by :
        ##### -Chaimae Ait chelh
        ##### -Ouissal Boudouma

        ### Patient Information Form
        Each numeric field shows its allowed range (min → max).
        """
    )

    num_cols = artifacts["num_cols"]
    cat_cols = artifacts["cat_cols"]
    num_imputer_values = artifacts["num_imputer_values"]

    user_inputs = {}

    with st.form("ckd_form"):
        st.subheader("Clinical measurements (numeric)")

        left, right = st.columns(2)
        for i, col in enumerate(num_cols):
            rules = NUMERIC_RULES.get(col, GENERIC_NUM_RULE)

            # Default value: use training median if available, otherwise min
            default_val = float(num_imputer_values.get(col, rules["min"]))

            target = left if i % 2 == 0 else right
            with target:
                user_inputs[col] = numeric_input_with_range(col, rules, default_val)

        st.divider()
        st.subheader("Clinical observations (categorical)")

        left2, right2 = st.columns(2)
        for i, col in enumerate(cat_cols):
            le = encoders[col]
            options = le.classes_.tolist()
            options_ui = ["(leave empty)"] + options

            target = left2 if i % 2 == 0 else right2
            with target:
                choice = st.selectbox(
                    label=ui_label(col),
                    options=options_ui,
                    index=0,
                    help=ui_help(col) if ui_help(col) else None,
                    key=f"cat_{col}",
                )
                user_inputs[col] = "" if choice == "(leave empty)" else choice

        submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            X = build_input_row(user_inputs, artifacts, encoders)

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X)[0]
                pred_idx = int(np.argmax(proba))
                confidence = float(np.max(proba))
            else:
                pred_idx = int(model.predict(X)[0])
                confidence = None

            label = artifacts["target_map"].get(pred_idx, str(pred_idx))

            st.markdown("### Result")
            st.write(f"**Prediction:** {label}")

            if confidence is not None:
                st.write(f"**Model confidence:** {confidence:.2%}")

            with st.expander("Processed input sent to the model"):
                st.dataframe(X, use_container_width=True)

            st.info(
                "Note: This prediction is produced by a statistical model trained on historical data. "
                "It does not replace medical advice."
            )

        except Exception as e:
            st.error("An error occurred during prediction.")
            st.exception(e)


if __name__ == "__main__":
    main()
