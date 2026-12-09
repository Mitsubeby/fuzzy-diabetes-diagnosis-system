# app.py

import json
import time
import base64
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import re
import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from streamlit_option_menu import option_menu
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

import datetime as dt
from io import BytesIO

# Pillow (for logo auto-crop)
try:
    from PIL import Image, ImageChops
    HAS_PIL = True
except Exception:
    HAS_PIL = False

# =========================
# ✅ MUST BE FIRST STREAMLIT COMMAND
# =========================
st.set_page_config(page_title="Fuzzy Diabetes Diagnosis", layout="wide")

# =========================
# Optional: Lottie
# =========================
try:
    from streamlit_lottie import st_lottie
    HAS_LOTTIE = True
except Exception:
    HAS_LOTTIE = False


# =========================
# Sidebar Background Image
# =========================
def set_sidebar_bg(image_path: str):
    """
    Put image behind navigation sidebar.
    Save image in same folder as app.py, e.g. bg_sidebar.jpg
    """
    try:
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()

        st.markdown(
            f"""
            <style>
            /* Sidebar background image + dark overlay */
            [data-testid="stSidebar"] {{
                background-image:
                    linear-gradient(rgba(0,0,0,0.70), rgba(0,0,0,0.70)),
                    url("data:image/jpg;base64,{encoded}");
                background-size: cover;
                background-position: center;
            }}

            /* Make sidebar text readable */
            [data-testid="stSidebar"] * {{
                color: #f9fafb !important;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )
    except FileNotFoundError:
        st.sidebar.warning("Sidebar background image not found. Put bg_sidebar.jpg next to app.py.")


# ✅ CALL THIS ONCE (global)
set_sidebar_bg("bg_sidebar.jpg")


# =========================
# Main Background Image
# =========================
def set_main_bg(image_path):
    try:
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()

        st.markdown(
            f"""
            <style>
            /* Main app background */
            [data-testid="stAppViewContainer"] {{
                background-image:
                    linear-gradient(rgba(0,0,0,0.65), rgba(0,0,0,0.65)),
                    url("data:image/jpg;base64,{encoded}");
                background-size: cover;
                background-position: center;
                background-attachment: fixed;
            }}

            /* Make text readable */
            [data-testid="stAppViewContainer"] * {{
                color: #f9fafb;
            }}

            /* Remove default white background */
            [data-testid="stHeader"],
            [data-testid="stToolbar"] {{
                background: transparent;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )
    except FileNotFoundError:
        st.warning(f"Main background image not found: {image_path}")


# ✅ MAIN BACKGROUND (guna gambar baru kau)
# Letak file ini dalam folder sama dengan app.py
set_main_bg("bg_main.jpg")

# =========================
# Init session states
# =========================
if "diagnosis_log" not in st.session_state:
    st.session_state["diagnosis_log"] = []

if "pending_run" not in st.session_state:
    st.session_state["pending_run"] = False

if "last_features" not in st.session_state:
    st.session_state["last_features"] = None

if "last_patient_meta" not in st.session_state:
    st.session_state["last_patient_meta"] = {"id": "", "name": ""}


# =========================
# Load from fuzzy_system.py
# =========================
from fuzzy_system import fuzzy_predict_one, RULE_BASE


# =========================
# Helpers: Lottie
# =========================
def load_lottie_file(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def show_loading(message="Running diagnosis..."):
    """
    Always show something visible:
    - If streamlit_lottie installed + loading.json exists -> show lottie
    - else -> show spinner
    """
    if HAS_LOTTIE:
        anim = load_lottie_file("loading.json")
        if anim:
            col1, col2 = st.columns([1, 2])
            with col1:
                # key random supaya refresh confirm
                st_lottie(anim, height=170, key=f"lottie_{time.time()}")
            with col2:
                st.markdown(f"### {message}")
                st.caption("Please wait while the system runs fuzzy inference and ML models.")
            return

    # fallback
    with st.spinner(message):
        time.sleep(0.8)


# =========================
# Cache: models & scaler params
# =========================
@st.cache_resource
def load_scaler_params():
    with open("scaler_params.json", "r") as f:
        return json.load(f)


@st.cache_resource
def load_models():
    lr = joblib.load("lr_model.joblib")
    rf = joblib.load("rf_model.joblib")
    return lr, rf


scaler_params = load_scaler_params()
FEATURE_ORDER = scaler_params["feature_order"]
FEATURE_MINS = scaler_params["feature_mins"]
FEATURE_MAXS = scaler_params["feature_maxs"]

lr_model, rf_model = load_models()


def minmax_scale_sample_for_ml(sample_dict):
    scaled_vals = []
    for feat in FEATURE_ORDER:
        x = float(sample_dict[feat])
        xmin = FEATURE_MINS[feat]
        xmax = FEATURE_MAXS[feat]
        val = (x - xmin) / (xmax - xmin) if xmax != xmin else 0.0
        scaled_vals.append(val)
    return scaled_vals


def label_to_text(lbl: int) -> str:
    return "Diabetic" if int(lbl) == 1 else "Non-diabetic"


def get_risk_category(score: float):
    if score < 0.34:
        return "Low Risk", "success", "Patient is in the low-risk group based on the fuzzy risk score."
    elif score < 0.67:
        return "Medium Risk", "warning", "Patient is (moderate) medium risk. Closer monitoring is recommended."
    else:
        return "High Risk", "error", "Patient is in the high-risk group. Further clinical investigation is advised."


@st.cache_data
def load_clean_diabetes():
    df = pd.read_csv("diabetes.csv")
    zero_invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid_cols:
        non_zero = df[df[col] != 0][col]
        median_value = non_zero.median()
        df.loc[df[col] == 0, col] = median_value
    return df


def _norm_col(s: str) -> str:
    """Normalize column name for matching: lower, remove spaces/underscores/dashes."""
    return re.sub(r"[^a-z0-9]", "", str(s).strip().lower())


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Auto-map external dataset column names to our expected schema (FEATURE_ORDER + Outcome).
    Example: 'blood_pressure', 'Blood Pressure', 'BP' -> 'BloodPressure'
    """
    df = df.copy()
    cols = list(df.columns)
    norm_map = {_norm_col(c): c for c in cols}  # normalized -> original

    synonyms = {
        "Pregnancies": ["pregnancies", "pregnancy", "preg", "numpreg", "numpregnancies"],
        "Glucose": ["glucose", "plasmaglucose", "bloodglucose", "glucoselevel", "glu"],
        "BloodPressure": ["bloodpressure", "blood_pressure", "bp", "diastolicbp", "diastolicbloodpressure", "diastolic"],
        "SkinThickness": ["skinthickness", "skin_thickness", "tricepsskinfoldthickness", "skinfold", "triceps"],
        "Insulin": ["insulin", "seruminsulin", "insulinlevel"],
        "BMI": ["bmi", "bodymassindex", "bodymass", "body_mass_index"],
        "DiabetesPedigreeFunction": ["diabetespedigreefunction", "dpf", "pedigree", "diabetespedigree"],
        "Age": ["age", "years", "patientage"],
        "Outcome": ["outcome", "label", "target", "class", "diabetes", "diagnosis"],
    }

    rename_dict = {}
    used_original = set()

    for target_col, syns in synonyms.items():
        found_original = None

        # 1) exact normalized match
        for s in [target_col] + syns:
            key = _norm_col(s)
            if key in norm_map:
                cand = norm_map[key]
                if cand not in used_original:
                    found_original = cand
                    break

        # 2) contains match (fallback)
        if found_original is None:
            for normed, orig in norm_map.items():
                if orig in used_original:
                    continue
                for s in syns:
                    if _norm_col(s) and _norm_col(s) in normed:
                        found_original = orig
                        break
                if found_original is not None:
                    break

        if found_original is not None and found_original != target_col:
            rename_dict[found_original] = target_col
            used_original.add(found_original)

    if rename_dict:
        df = df.rename(columns=rename_dict)

    return df


def clean_diabetes_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataframe similar to Pima preprocessing (auto-map columns + replace invalid zeros)."""
    df = standardize_columns(df)
    df = df.copy()

    if "Outcome" not in df.columns:
        raise ValueError("Dataset must contain 'Outcome' column (0/1) or an equivalent label column.")

    zero_invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid_cols:
        if col in df.columns:
            non_zero = df[df[col] != 0][col]
            if len(non_zero) > 0:
                median_value = non_zero.median()
                df.loc[df[col] == 0, col] = median_value

    return df


def build_scaled_matrix(dfX: pd.DataFrame, scaling_mode: str = "pima_scaler") -> np.ndarray:
    """
    scaling_mode:
      - 'pima_scaler'  : use min-max params from scaler_params.json (trained on Pima)
      - 'dataset_minmax': compute min-max from selected dataset (for fairer eval on new dataset)
    """
    X_scaled = []

    if scaling_mode == "dataset_minmax":
        mins = {f: float(dfX[f].min()) for f in FEATURE_ORDER}
        maxs = {f: float(dfX[f].max()) for f in FEATURE_ORDER}
    else:
        mins = FEATURE_MINS
        maxs = FEATURE_MAXS

    for _, row in dfX.iterrows():
        scaled_vals = []
        for feat in FEATURE_ORDER:
            x = float(row[feat])
            xmin = mins[feat]
            xmax = maxs[feat]
            val = (x - xmin) / (xmax - xmin) if xmax != xmin else 0.0
            scaled_vals.append(val)
        X_scaled.append(scaled_vals)

    return np.array(X_scaled)


@st.cache_data(show_spinner=False)
def evaluate_models_on_dataframe(df_raw: pd.DataFrame, scaling_mode: str):
    """
    Evaluate Fuzzy + ML on chosen dataset.
    Cached by dataframe content + scaling_mode.
    """
    df = clean_diabetes_df(df_raw)

    missing = [c for c in FEATURE_ORDER + ["Outcome"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    X = df[FEATURE_ORDER]
    y_true = df["Outcome"].astype(int).values

    # Fuzzy predictions
    y_pred_fuzzy = []
    for _, row in X.iterrows():
        feats = {feat: row[feat] for feat in FEATURE_ORDER}
        lbl, _, _ = fuzzy_predict_one(feats)
        y_pred_fuzzy.append(int(lbl))
    y_pred_fuzzy = np.array(y_pred_fuzzy)

    # ML predictions (scaled)
    X_scaled = build_scaled_matrix(X, scaling_mode=scaling_mode)
    y_pred_lr = lr_model.predict(X_scaled).astype(int)
    y_pred_rf = rf_model.predict(X_scaled).astype(int)

    def compute_metrics(y_t, y_p):
        return {
            "Accuracy": accuracy_score(y_t, y_p),
            "Precision": precision_score(y_t, y_p, zero_division=0),
            "Recall": recall_score(y_t, y_p, zero_division=0),
            "F1-score": f1_score(y_t, y_p, zero_division=0),
        }

    metrics = {
        "Fuzzy FRBS": compute_metrics(y_true, y_pred_fuzzy),
        "Logistic Regression": compute_metrics(y_true, y_pred_lr),
        "Random Forest": compute_metrics(y_true, y_pred_rf),
    }

    cms = {
        "Fuzzy FRBS": confusion_matrix(y_true, y_pred_fuzzy),
        "Logistic Regression": confusion_matrix(y_true, y_pred_lr),
        "Random Forest": confusion_matrix(y_true, y_pred_rf),
    }

    return metrics, cms, len(df)


# =========================
# Logo helpers (auto-crop padding)
# =========================
@st.cache_data
def load_and_crop_logo(path: str):
    """
    Auto-crop transparent/solid background padding so logo looks bigger.
    Return PIL image or None.
    """
    if not HAS_PIL:
        return None
    try:
        img = Image.open(path).convert("RGBA")
        # Create a background image (fully transparent) then diff
        bg = Image.new("RGBA", img.size, (0, 0, 0, 0))
        diff = ImageChops.difference(img, bg)
        bbox = diff.getbbox()
        if bbox:
            img = img.crop(bbox)
        return img
    except Exception:
        return None


def show_home():
    # ===== LOGO BLOCK (CENTER & SAME HEIGHT) =====
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Use HTML flex so alignment memang center
    # Height controlled, so UMS & MCG nampak seimbang
    ums_path = "logo ums.png"
    mcg_path = "logo mcg.png"

    logo_height = 70  # <-- tukar sini kalau mau besar (50-90 biasanya cantik)

    # Base64 embed to make size consistent
    def img_to_b64(path):
        try:
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        except Exception:
            return None

    ums_b64 = img_to_b64(ums_path)
    mcg_b64 = img_to_b64(mcg_path)

    if ums_b64 and mcg_b64:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:center; align-items:center; gap:32px; margin-bottom:10px;">
              <img src="data:image/png;base64,{ums_b64}" style="height:{logo_height}px; width:auto; object-fit:contain;" />
              <img src="data:image/png;base64,{mcg_b64}" style="height:{logo_height}px; width:auto; object-fit:contain;" />
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        # fallback streamlit image
        pad1, c1, gap, c2, pad2 = st.columns([3, 2.2, 0.4, 2.2, 3])
        with c1:
            st.image(ums_path, width=190)
        with c2:
            st.image(mcg_path, width=190)

    st.title("Fuzzy Rule-Based System for Early Diabetes Diagnosis")
    st.markdown(
        """
This web application is a prototype clinical decision support dashboard developed for a Final Year Project.

It combines:
1. **Interpretable Fuzzy Rule-Based System (FRBS)**,
2. Baseline ML models (**Logistic Regression** and **Random Forest**),
3. Analytics modules to explore dataset and fuzzy rules.
        """
    )
    st.info("Use the sidebar navigation to switch between pages.")


def show_patient_page():
    st.title("Patient Diagnosis")

    # =========================
    # Patient metadata inputs
    # =========================
    pid_col, pname_col = st.columns(2)
    patient_id = pid_col.text_input(
        "Patient ID (optional)",
        value=st.session_state["last_patient_meta"].get("id", "")
    )
    patient_name = pname_col.text_input(
        "Patient Name (optional)",
        value=st.session_state["last_patient_meta"].get("name", "")
    )

    # =========================
    # Feature inputs
    # =========================
    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
        glucose = st.number_input("Plasma Glucose", min_value=0.0, max_value=300.0, value=120.0)
        blood_pressure = st.number_input("Diastolic Blood Pressure", min_value=0.0, max_value=200.0, value=70.0)

    with col2:
        skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
        insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=28.0)

    with col3:
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)

    st.markdown("---")

    # =========================
    # Keep latest inputs in session
    # =========================
    features = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }
    st.session_state["last_features"] = features
    st.session_state["last_patient_meta"] = {"id": patient_id, "name": patient_name}

    # =========================
    # Trigger run (two-step so loading animation is visible)
    # =========================
    if st.button("Run Diagnosis"):
        st.session_state["pending_run"] = True
        st.rerun()

    # =========================
    # Run prediction after rerun
    # =========================
    if st.session_state.get("pending_run", False):
        placeholder = st.empty()

        # 1) show loading UI
        with placeholder.container():
            show_loading("Running diagnosis...")

        # 2) short delay so UI sempat render (important for lottie)
        time.sleep(1.2)

        # 3) remove loader
        placeholder.empty()
        st.session_state["pending_run"] = False

        # =========================
        # Prediction (Fuzzy + ML)
        # =========================
        fuzzy_label, risk_score, fired_rules = fuzzy_predict_one(st.session_state["last_features"])

        scaled = [minmax_scale_sample_for_ml(st.session_state["last_features"])]
        lr_label = int(lr_model.predict(scaled)[0])
        rf_label = int(rf_model.predict(scaled)[0])

        # =========================
        # Result Card (Fuzzy)
        # =========================
        st.subheader("Fuzzy Rule-Based System Result")

        category_label, category_style, category_msg = get_risk_category(risk_score)

        color_map = {
            "Low Risk": "#16a34a",
            "Medium Risk": "#f59e0b",
            "High Risk": "#dc2626",
        }

        st.markdown(
            f"""
            <div style="
                padding:20px;
                border-radius:12px;
                background-color: rgba(0,0,0,0.55);
                border-left: 6px solid {color_map.get(category_label, "#93c5fd")};
                margin-bottom:16px;
            ">
                <h3 style="margin:0 0 8px 0;">Risk Category: {category_label}</h3>
                <p style="margin:0 0 6px 0;"><b>Risk Score (0–1):</b> {risk_score:.3f}</p>
                <p style="margin:0 0 10px 0;"><b>Fuzzy Prediction:</b> {label_to_text(fuzzy_label)}</p>
                <p style="margin:0;">{category_msg}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### Risk Confidence Level")
        st.progress(min(int(risk_score * 100), 100))
        st.caption("Confidence based on fuzzy membership aggregation.")

        with st.expander("View Fired Rules"):
            if fired_rules:
                for r in fired_rules:
                    st.markdown(f"- {r}")
            else:
                st.write("No rule strongly activated (borderline case).")

        st.markdown("---")

        # =========================
        # Baseline ML
        # =========================
        st.subheader("Machine Learning Models (Baseline)")
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Logistic Regression:**", label_to_text(lr_label))
        with c2:
            st.write("**Random Forest:**", label_to_text(rf_label))

        # =========================
        # Save log record
        # =========================
        rec = {
            "Timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "PatientID": patient_id,
            "PatientName": patient_name,
            **st.session_state["last_features"],
            "FuzzyRiskScore": float(risk_score),
            "FuzzyPrediction": label_to_text(fuzzy_label),
            "LR_Prediction": label_to_text(lr_label),
            "RF_Prediction": label_to_text(rf_label),
        }
        st.session_state["diagnosis_log"].append(rec)

        try:
            existing = pd.read_csv("diagnosis_log.csv")
            updated = pd.concat([existing, pd.DataFrame([rec])], ignore_index=True)
        except FileNotFoundError:
            updated = pd.DataFrame([rec])

        updated.to_csv("diagnosis_log.csv", index=False)
        st.success("Diagnosis saved to diagnosis_log.csv ✅")

    # =========================
    # Show session log + download
    # =========================
    if st.session_state["diagnosis_log"]:
        st.markdown("---")
        st.subheader("Saved Diagnoses (this session)")

        log_df = pd.DataFrame(st.session_state["diagnosis_log"])
        st.dataframe(log_df, use_container_width=True)

        st.markdown("#### Download session log")
        csv_bytes = log_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name="diagnosis_log_session.csv",
            mime="text/csv"
        )

        output = BytesIO()
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            log_df.to_excel(writer, index=False, sheet_name="Diagnoses")

        st.download_button(
            "Download Excel (.xlsx)",
            data=output.getvalue(),
            file_name="diagnosis_log_session.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def show_batch_prediction():
    st.title("Batch Prediction (CSV Upload)")
    st.write("Upload CSV with these columns (or equivalent names; system will auto-map):")
    st.code(", ".join(FEATURE_ORDER))

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        return

    df_raw = pd.read_csv(uploaded)

    # auto-map columns
    df = standardize_columns(df_raw)

    # clean invalid zeros (even without Outcome)
    zero_invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid_cols:
        if col in df.columns:
            non_zero = df[df[col] != 0][col]
            if len(non_zero) > 0:
                df.loc[df[col] == 0, col] = non_zero.median()

    missing = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing:
        st.error(f"Missing required columns (after mapping): {', '.join(missing)}")
        st.info("Tip: rename your columns or use common names like BP/blood_pressure, glucose, bmi, age, etc.")
        return

    with st.spinner("Running batch prediction..."):
        time.sleep(0.3)

    fuzzy_labels, risk_scores, lr_labels, rf_labels = [], [], [], []

    for _, row in df.iterrows():
        feats = {feat: float(row[feat]) for feat in FEATURE_ORDER}
        fl, rs, _ = fuzzy_predict_one(feats)
        fuzzy_labels.append(fl)
        risk_scores.append(rs)

        scaled = [minmax_scale_sample_for_ml(feats)]
        lr_labels.append(int(lr_model.predict(scaled)[0]))
        rf_labels.append(int(rf_model.predict(scaled)[0]))

    df["FuzzyRiskScore"] = risk_scores
    df["FuzzyPrediction"] = [label_to_text(x) for x in fuzzy_labels]
    df["LR_Prediction"] = [label_to_text(x) for x in lr_labels]
    df["RF_Prediction"] = [label_to_text(x) for x in rf_labels]

    st.dataframe(df, use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download results CSV", data=csv_bytes, file_name="batch_predictions.csv", mime="text/csv")

    output = BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Predictions")
    st.download_button(
        "Download results Excel (.xlsx)",
        data=output.getvalue(),
        file_name="batch_predictions.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def show_model_performance():
    st.title("Model Performance")

    st.caption(
        "Evaluate performance on a selected dataset. Default benchmark = Pima (diabetes.csv). "
        "You may upload another diabetes dataset; the system will try to auto-map column names."
    )

    colA, colB = st.columns([2, 3])
    with colA:
        dataset_choice = st.selectbox(
            "Choose dataset source",
            ["Default (diabetes.csv - Pima benchmark)", "Upload new dataset (.csv)"],
            index=0
        )

    uploaded_df = None
    uploaded_file = None
    if dataset_choice == "Upload new dataset (.csv)":
        with colB:
            uploaded_file = st.file_uploader("Upload CSV for evaluation", type=["csv"])
        if uploaded_file is None:
            st.info("Upload a CSV file to evaluate performance.")
            return
        uploaded_df = pd.read_csv(uploaded_file)

    scaling_mode = st.radio(
        "Scaling mode for ML models",
        ["Use Pima scaler (from scaler_params.json)", "Use selected dataset min-max"],
        horizontal=True
    )
    scaling_mode_key = "pima_scaler" if "Pima scaler" in scaling_mode else "dataset_minmax"

    st.markdown("---")
    st.subheader("Evaluation Mode")

    use_retrain = st.checkbox(
        "Re-train ML models on the selected dataset (recommended for non-Pima datasets)",
        value=False
    )

    test_size = (
        st.slider("Test split (%) for retraining", 10, 40, 20, 5) / 100
        if use_retrain else 0.2
    )

    if dataset_choice.startswith("Default"):
        try:
            df_raw = pd.read_csv("diabetes.csv")
        except Exception as e:
            st.error(f"Cannot read diabetes.csv: {e}")
            return
        ds_name = "diabetes.csv (Pima)"
    else:
        df_raw = uploaded_df
        ds_name = f"Uploaded dataset ({uploaded_file.name})" if uploaded_file else "Uploaded dataset"

    df_mapped = standardize_columns(df_raw)

    with st.expander("Column mapping (auto-detected)"):
        st.write("**Original columns:**")
        st.write(list(df_raw.columns))

        st.write("**Mapped columns used by system (detected):**")
        detected = [c for c in df_mapped.columns if c in (FEATURE_ORDER + ["Outcome"])]
        st.write(detected)

        st.info(
            "If your dataset uses different naming (e.g., BP, blood_pressure), "
            "the system maps them to the expected schema."
        )

    with st.expander("Preview selected dataset (first 20 rows)"):
        st.dataframe(df_mapped.head(20), use_container_width=True)

    # ------------------ NEW: helper for dynamic CM explanation ------------------
    def _safe_div(a, b):
        return (a / b) if b else 0.0

    def explain_cm(cm, model_name: str):
        """
        cm format expected: [[TN, FP],
                            [FN, TP]]
        """
        TN, FP = int(cm[0, 0]), int(cm[0, 1])
        FN, TP = int(cm[1, 0]), int(cm[1, 1])
        total = TN + FP + FN + TP

        acc = _safe_div(TP + TN, total)
        prec = _safe_div(TP, TP + FP)        # precision / PPV
        rec = _safe_div(TP, TP + FN)         # recall / sensitivity / TPR
        spec = _safe_div(TN, TN + FP)        # specificity / TNR
        fpr = _safe_div(FP, FP + TN)         # false positive rate
        fnr = _safe_div(FN, FN + TP)         # false negative rate

        # Small dynamic highlights
        bigger_problem = "False Negatives (missed diabetic cases)" if FN >= FP else "False Positives (false alarms)"
        clinical_focus = (
            "If goal is **avoid missing diabetes**, focus on **lower FN** and **higher Recall**."
            if FN >= FP
            else "If goal is **reduce false alarms**, focus on **lower FP** and **higher Specificity**."
        )

        st.markdown(f"**Explanation (auto-generated) for {model_name}:**")
        st.markdown(
            f"""
- **TN = {TN}** → predicted **Non-diabetic**, actually **Non-diabetic**
- **FP = {FP}** → predicted **Diabetic**, actually **Non-diabetic** (*false alarm*)
- **FN = {FN}** → predicted **Non-diabetic**, actually **Diabetic** (*missed case*)
- **TP = {TP}** → predicted **Diabetic**, actually **Diabetic**

**Key rates from this dataset:**
- Accuracy: **{acc:.3f}**
- Precision (PPV): **{prec:.3f}**
- Recall / Sensitivity (TPR): **{rec:.3f}**
- Specificity (TNR): **{spec:.3f}**
- FPR: **{fpr:.3f}**
- FNR: **{fnr:.3f}**

**Main issue spotted:** {bigger_problem}  
**Practical note:** {clinical_focus}
"""
        )
    # --------------------------------------------------------------------------

    try:
        with st.spinner(f"Evaluating models on: {ds_name} ..."):
            if use_retrain:
                metrics, cms, nrows, split_info = retrain_and_evaluate_on_dataframe(
                    df_mapped,
                    test_size=test_size,
                    random_state=42
                )
            else:
                metrics, cms, nrows = evaluate_models_on_dataframe(df_mapped, scaling_mode_key)
                split_info = None

        st.success(f"Done ✅ Evaluated on **{ds_name}** | Records: **{nrows}**")
        if use_retrain and split_info:
            st.info(
            f"Retraining enabled ✅ | Train: {split_info['Train size']} rows | "
            f"Test: {split_info['Test size']} rows | Test ratio: {split_info['Test ratio']:.2f}"
        )
        else:
            st.caption("Retraining disabled: LR/RF use pre-trained Pima models (generalization test).")

        st.subheader("Overall Metrics")
        metrics_df = pd.DataFrame(metrics).T
        st.dataframe(metrics_df.style.format("{:.3f}"), use_container_width=True)

        st.markdown("---")
        st.subheader("Confusion Matrices")

        # NEW: “how to read” guide
        with st.expander("How to read the confusion matrix (what each cell means)"):
            st.markdown(
                """
Confusion matrix layout (binary classification):

- **Top-left (TN)**: Actual 0, Predicted 0  
- **Top-right (FP)**: Actual 0, Predicted 1  
- **Bottom-left (FN)**: Actual 1, Predicted 0  
- **Bottom-right (TP)**: Actual 1, Predicted 1  

Here: **1 = Diabetic**, **0 = Non-diabetic**.
"""
            )

        for name, cm in cms.items():
            st.write(f"### {name}")

            fig, ax = plt.subplots(figsize=(4.8, 3.8))
            im = ax.imshow(cm)
            plt.colorbar(im, ax=ax)

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Non-diabetic (0)", "Diabetic (1)"])
            ax.set_yticklabels(["Non-diabetic (0)", "Diabetic (1)"])

            for i in range(2):
                for j in range(2):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center")

            st.pyplot(fig)

            # NEW: dynamic explanation (changes with dataset)
            explain_cm(cm, name)

            st.markdown("---")

    except Exception as e:
        st.error(f"Cannot evaluate this dataset: {e}")
        st.info(
            "Dataset must contain columns (or mappable equivalents):\n"
            + ", ".join(FEATURE_ORDER + ["Outcome"])
        )
        st.info("Tip: Make sure label is binary (0/1) and represents diabetes outcome.")

def normalize_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert various label formats into standard 'Outcome' column with values {0,1}.
    """
    df = df.copy()

    candidate_cols = []
    for c in df.columns:
        cn = str(c).strip().lower()
        if cn in ["outcome", "label", "target", "class", "diagnosis", "diabetes"]:
            candidate_cols.append(c)

    label_col = None
    if "Outcome" in df.columns:
        label_col = "Outcome"
    elif candidate_cols:
        label_col = candidate_cols[0]

    if label_col is None:
        return df

    s = df[label_col]

    if s.dtype == bool:
        df["Outcome"] = s.astype(int)
        if label_col != "Outcome":
            df = df.drop(columns=[label_col])
        return df

    if pd.api.types.is_numeric_dtype(s):
        unique_vals = pd.Series(s.dropna().unique()).sort_values().tolist()
        if set(unique_vals).issubset({0, 1}):
            df["Outcome"] = s.astype(int)
        elif set(unique_vals).issubset({1, 2}):
            df["Outcome"] = s.map({1: 0, 2: 1}).astype(int)
        else:
            df["Outcome"] = (s >= pd.Series(s).median()).astype(int)

        if label_col != "Outcome":
            df = df.drop(columns=[label_col])
        return df

    s2 = s.astype(str).str.strip().str.lower()

    pos_tokens = {"1", "yes", "y", "true", "t", "positive", "pos", "diabetic", "diabetes", "dm"}
    neg_tokens = {"0", "no", "n", "false", "f", "negative", "neg", "non-diabetic", "nondiabetic", "normal", "no diabetes"}

    def map_token(x: str):
        x = re.sub(r"\s+", " ", x)
        if x in pos_tokens:
            return 1
        if x in neg_tokens:
            return 0
        if "non" in x and "diabet" in x:
            return 0
        if "diabet" in x:
            return 1
        if "yes" in x or "true" in x or "pos" in x:
            return 1
        if "no" in x or "false" in x or "neg" in x:
            return 0
        return np.nan

    mapped = s2.apply(map_token)
    if mapped.notna().mean() < 0.6:
        return df

    df["Outcome"] = mapped.fillna(0).astype(int)
    if label_col != "Outcome":
        df = df.drop(columns=[label_col])
    return df


def _fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def build_dataset_report_pdf(
    dataset_name: str,
    df_used: pd.DataFrame,
    feature_order: list,
    class_counts: dict,
    figs_png: dict
) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    margin = 40
    y = h - margin

    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "Dataset Explorer Report")
    y -= 22

    c.setFont("Helvetica", 10)
    c.drawString(margin, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 14
    c.drawString(margin, y, f"Dataset: {dataset_name}")
    y -= 14
    c.drawString(margin, y, f"Records used (after filter): {len(df_used)}")
    y -= 18

    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin, y, "Class Summary")
    y -= 14
    c.setFont("Helvetica", 10)
    c.drawString(margin, y, f"Non-diabetic (0): {int(class_counts.get(0, 0))}")
    y -= 14
    c.drawString(margin, y, f"Diabetic (1): {int(class_counts.get(1, 0))}")
    y -= 18

    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin, y, "Feature Means (filtered)")
    y -= 14
    c.setFont("Helvetica", 9)

    means = df_used[feature_order].mean(numeric_only=True)
    left_x = margin
    right_x = margin + 260
    col_toggle = 0
    row_h = 12

    for feat in feature_order:
        text = f"{feat}: {means.get(feat, np.nan):.3f}"
        x = left_x if col_toggle == 0 else right_x
        c.drawString(x, y, text)
        col_toggle ^= 1
        if col_toggle == 0:
            y -= row_h
        if y < 200:
            c.showPage()
            y = h - margin
            c.setFont("Helvetica", 9)

    y -= 18
    c.showPage()

    for title, png_bytes in figs_png.items():
        c.setFont("Helvetica-Bold", 13)
        c.drawString(margin, h - margin, title)

        img = ImageReader(io.BytesIO(png_bytes))
        img_w = w - 2 * margin
        img_h = h - 2 * margin - 30
        c.drawImage(img, margin, margin, width=img_w, height=img_h, preserveAspectRatio=True, anchor='c')
        c.showPage()

    c.save()
    buf.seek(0)
    return buf.read()


def show_dataset_explorer():
    st.title("Dataset Explorer")

    st.caption(
        "Explore dataset distributions and statistics. Default = Pima (diabetes.csv). "
        "You may upload another dataset; the system will auto-map columns, normalize labels, and clean invalid zeros."
    )

    colA, colB = st.columns([2, 3])

    with colA:
        dataset_choice = st.selectbox(
            "Choose dataset source",
            ["Default (diabetes.csv - Pima benchmark)", "Upload new dataset (.csv)"],
            index=0
        )

    uploaded_df = None
    uploaded_file = None
    if dataset_choice == "Upload new dataset (.csv)":
        with colB:
            uploaded_file = st.file_uploader("Upload CSV for exploration", type=["csv"])
        if uploaded_file is None:
            st.info("Upload a CSV file to explore dataset.")
            return
        uploaded_df = pd.read_csv(uploaded_file)

    if dataset_choice.startswith("Default"):
        try:
            df_raw = pd.read_csv("diabetes.csv")
        except Exception as e:
            st.error(f"Cannot read diabetes.csv: {e}")
            return
        ds_name = "diabetes.csv (Pima)"
    else:
        df_raw = uploaded_df
        ds_name = f"Uploaded dataset ({uploaded_file.name})" if uploaded_file else "Uploaded dataset"

    df_mapped = standardize_columns(df_raw)
    df_norm = normalize_outcome(df_mapped)

    with st.expander("Column mapping & label normalization"):
        st.write("**Original columns:**")
        st.write(list(df_raw.columns))

        st.write("**After mapping (detected expected columns):**")
        detected = [c for c in df_norm.columns if c in (FEATURE_ORDER + ["Outcome"])]
        st.write(detected)

        if "Outcome" in df_norm.columns:
            st.write("**Outcome value counts (after normalization):**")
            st.write(df_norm["Outcome"].value_counts(dropna=False))

        st.info(
            "If your dataset uses different naming (e.g., BP, blood_pressure), "
            "the system maps them to the expected schema. Labels like Yes/No or Diabetic/Non-diabetic "
            "are normalized into Outcome = 0/1."
        )

    try:
        df_clean = clean_diabetes_df(df_norm)
    except Exception as e:
        st.error(f"Cannot clean this dataset: {e}")
        st.info("Required (or mappable) columns: " + ", ".join(FEATURE_ORDER + ["Outcome"]))
        return

    missing = [c for c in (FEATURE_ORDER + ["Outcome"]) if c not in df_clean.columns]
    if missing:
        st.error(f"Missing required columns after mapping: {', '.join(missing)}")
        st.info("Required columns: " + ", ".join(FEATURE_ORDER + ["Outcome"]))
        return

    st.subheader("Filters (optional)")

    age_min, age_max = float(df_clean["Age"].min()), float(df_clean["Age"].max())
    bmi_min, bmi_max = float(df_clean["BMI"].min()), float(df_clean["BMI"].max())

    c1, c2 = st.columns(2)
    with c1:
        age_range = st.slider("Age range", min_value=int(age_min), max_value=int(age_max),
                              value=(int(age_min), int(age_max)))
    with c2:
        bmi_range = st.slider("BMI range", min_value=float(bmi_min), max_value=float(bmi_max),
                              value=(float(bmi_min), float(bmi_max)))

    df_used = df_clean[
        (df_clean["Age"] >= age_range[0]) & (df_clean["Age"] <= age_range[1]) &
        (df_clean["BMI"] >= bmi_range[0]) & (df_clean["BMI"] <= bmi_range[1])
    ].copy()

    st.write(f"**Dataset:** {ds_name}")
    st.write(f"**Records (after filter):** {len(df_used)}")

    with st.expander("Preview (cleaned + filtered)"):
        st.dataframe(df_used.head(30), use_container_width=True)

    csv_bytes = df_used.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned + filtered dataset (CSV)",
        data=csv_bytes,
        file_name="dataset_cleaned_filtered.csv",
        mime="text/csv"
    )

    st.markdown("---")

    outcome_counts = df_used["Outcome"].astype(int).value_counts().to_dict()
    non_dm = int(outcome_counts.get(0, 0))
    dm = int(outcome_counts.get(1, 0))

    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Non-diabetic (0)", non_dm)
    cc2.metric("Diabetic (1)", dm)
    cc3.metric("Diabetic Rate", f"{(dm / len(df_used) * 100):.1f}%" if len(df_used) else "0.0%")

    st.subheader("Summary Statistics (features)")
    stats_df = df_used[FEATURE_ORDER].describe().T
    st.dataframe(stats_df.style.format("{:.3f}"), use_container_width=True)

    st.markdown("---")

    st.subheader("Class Distribution")
    fig_class, ax = plt.subplots()
    ax.bar(["Non-diabetic (0)", "Diabetic (1)"], [non_dm, dm])
    ax.set_ylabel("Count")
    ax.set_title("Outcome Distribution (filtered)")
    st.pyplot(fig_class)

    st.markdown("---")

    st.subheader("Feature Distribution (Histogram)")
    default_feat = "Glucose" if "Glucose" in FEATURE_ORDER else FEATURE_ORDER[0]
    feat = st.selectbox("Select feature", FEATURE_ORDER, index=FEATURE_ORDER.index(default_feat))

    fig_hist, ax2 = plt.subplots()
    ax2.hist(df_used[feat].astype(float).values, bins=30)
    ax2.set_title(f"Histogram: {feat} (filtered)")
    ax2.set_xlabel(feat)
    ax2.set_ylabel("Frequency")
    st.pyplot(fig_hist)

    st.markdown("---")

    st.subheader("Correlation Heatmap (features)")
    X = df_used[FEATURE_ORDER].astype(float).values
    corr = np.corrcoef(X, rowvar=False)

    fig_corr, ax3 = plt.subplots(figsize=(9, 6))
    im = ax3.imshow(corr)
    plt.colorbar(im, ax=ax3)

    ax3.set_xticks(range(len(FEATURE_ORDER)))
    ax3.set_yticks(range(len(FEATURE_ORDER)))
    ax3.set_xticklabels(FEATURE_ORDER, rotation=45, ha="right")
    ax3.set_yticklabels(FEATURE_ORDER)
    ax3.set_title("Feature Correlation Matrix (filtered)")

    for i in range(len(FEATURE_ORDER)):
        for j in range(len(FEATURE_ORDER)):
            ax3.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
    st.pyplot(fig_corr)

    st.markdown("---")

    st.subheader("Outcome Relationship (Mean features by class)")
    means_0 = df_used[df_used["Outcome"].astype(int) == 0][FEATURE_ORDER].mean(numeric_only=True)
    means_1 = df_used[df_used["Outcome"].astype(int) == 1][FEATURE_ORDER].mean(numeric_only=True)
    mean_comp = pd.DataFrame({"Mean (Outcome=0)": means_0, "Mean (Outcome=1)": means_1})
    st.dataframe(mean_comp.style.format("{:.3f}"), use_container_width=True)

    st.markdown("---")

    st.subheader("Export Report (PDF)")

    figs_png = {
        "Class Distribution": _fig_to_png_bytes(fig_class),
        f"Histogram ({feat})": _fig_to_png_bytes(fig_hist),
        "Correlation Heatmap": _fig_to_png_bytes(fig_corr),
    }

    pdf_bytes = build_dataset_report_pdf(
        dataset_name=ds_name,
        df_used=df_used,
        feature_order=FEATURE_ORDER,
        class_counts=outcome_counts,
        figs_png=figs_png
    )

    st.download_button(
        "Download Dataset Explorer Report (PDF)",
        data=pdf_bytes,
        file_name="dataset_explorer_report.pdf",
        mime="application/pdf"
    )


def show_fuzzy_rules():
    st.title("Fuzzy Rules")

    # small improvement: search/filter
    q = st.text_input("Search rule (e.g., Glucose, BMI, Age, HighRisk)", "")

    rows = []
    for i, rule in enumerate(RULE_BASE, start=1):
        conds = " AND ".join([f"{feat} is {fs}" for feat, fs in rule["antecedents"]])
        cons = rule["consequent"]
        rows.append({"Rule ID": i, "IF (antecedents)": conds, "THEN (consequent)": cons})

    df_rules = pd.DataFrame(rows)

    if q.strip():
        qs = q.strip().lower()
        df_rules = df_rules[
            df_rules["IF (antecedents)"].str.lower().str.contains(qs) |
            df_rules["THEN (consequent)"].str.lower().str.contains(qs)
        ]

    st.dataframe(df_rules, use_container_width=True)

    st.download_button(
        "Download rules (CSV)",
        data=df_rules.to_csv(index=False).encode("utf-8"),
        file_name="fuzzy_rules.csv",
        mime="text/csv"
    )


# =========================
# Sidebar Navigation
# =========================
with st.sidebar:
    selected = option_menu(
        "Navigation",
        ["Home", "Patient Diagnosis", "Batch Prediction", "Model Performance", "Dataset Explorer", "Fuzzy Rules"],
        icons=["house", "person-lines-fill", "upload", "bar-chart-line", "database", "list-ul"],
        menu_icon="diagram-3",
        default_index=0,
        styles={
            "container": {"padding": "10px", "background-color": "rgba(0,0,0,0)"},
            "icon": {"color": "#93c5fd", "font-size": "18px"},
            "nav-link": {
                "color": "#f9fafb",
                "font-size": "15px",
                "text-align": "left",
                "margin": "4px 0",
                "--hover-color": "rgba(255,255,255,0.15)",
            },
            "nav-link-selected": {"background-color": "rgba(37,99,235,0.85)", "color": "white"},
        },
    )

def retrain_and_evaluate_on_dataframe(df_raw: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Retrain LR & RF on the selected dataset (after cleaning), then evaluate on a hold-out test set.
    Fuzzy FRBS is also evaluated on the same test set for fair comparison.
    Returns: metrics, cms, nrows_used, split_info
    """
    df = clean_diabetes_df(df_raw)

    # Validate required cols
    missing = [c for c in FEATURE_ORDER + ["Outcome"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    X = df[FEATURE_ORDER].astype(float)
    y = df["Outcome"].astype(int)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if y.nunique() == 2 else None
    )

    # Min-max scaling (fit on train only)
    train_mins = X_train.min()
    train_maxs = X_train.max()
    denom = (train_maxs - train_mins).replace(0, 1e-9)

    X_train_scaled = (X_train - train_mins) / denom
    X_test_scaled = (X_test - train_mins) / denom

    # Train models
    lr = LogisticRegression(max_iter=2000)
    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=random_state,
        n_jobs=-1
    )

    lr.fit(X_train_scaled, y_train)
    rf.fit(X_train_scaled, y_train)

    # Predict
    y_pred_lr = lr.predict(X_test_scaled).astype(int)
    y_pred_rf = rf.predict(X_test_scaled).astype(int)

    # Fuzzy predictions on TEST set
    y_pred_fuzzy = []
    for _, row in X_test.iterrows():
        feats = {feat: row[feat] for feat in FEATURE_ORDER}
        lbl, _, _ = fuzzy_predict_one(feats)
        y_pred_fuzzy.append(int(lbl))
    y_pred_fuzzy = np.array(y_pred_fuzzy)

    y_true = y_test.values.astype(int)

    def compute_metrics(y_t, y_p):
        return {
            "Accuracy": accuracy_score(y_t, y_p),
            "Precision": precision_score(y_t, y_p, zero_division=0),
            "Recall": recall_score(y_t, y_p, zero_division=0),
            "F1-score": f1_score(y_t, y_p, zero_division=0),
        }

    metrics = {
        "Fuzzy FRBS": compute_metrics(y_true, y_pred_fuzzy),
        "Logistic Regression (Retrained)": compute_metrics(y_true, y_pred_lr),
        "Random Forest (Retrained)": compute_metrics(y_true, y_pred_rf),
    }

    cms = {
        "Fuzzy FRBS": confusion_matrix(y_true, y_pred_fuzzy),
        "Logistic Regression (Retrained)": confusion_matrix(y_true, y_pred_lr),
        "Random Forest (Retrained)": confusion_matrix(y_true, y_pred_rf),
    }

    split_info = {
        "Train size": int(len(X_train)),
        "Test size": int(len(X_test)),
        "Test ratio": float(test_size),
    }

    return metrics, cms, len(df), split_info


# =========================
# Route Pages
# =========================
if selected == "Home":
    show_home()
elif selected == "Patient Diagnosis":
    show_patient_page()
elif selected == "Batch Prediction":
    show_batch_prediction()
elif selected == "Model Performance":
    show_model_performance()
elif selected == "Dataset Explorer":
    show_dataset_explorer()
elif selected == "Fuzzy Rules":
    show_fuzzy_rules()
