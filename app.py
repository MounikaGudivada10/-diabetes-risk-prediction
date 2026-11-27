import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Diabetes Risk Screening", page_icon="🩺", layout="centered")

DATA_URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

@st.cache_resource
def train_model():
    data = pd.read_csv(DATA_URL)
    data = data.replace(0, np.nan)
    # Zero is a missing-value code for several clinical measurements in this dataset.
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        data[col] = data[col].replace(0, np.nan)
    X = data[FEATURES]
    y = data["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=250, max_depth=6, min_samples_leaf=4,
            class_weight="balanced", random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    return model, score

st.title("🩺 Diabetes Risk Screening")
st.caption("A student machine-learning project using the Pima Indians Diabetes dataset.")

st.warning(
    "Educational demonstration only — not a medical device or diagnosis. "
    "Do not use this result to start, stop, or change treatment. Consult a qualified clinician."
)

try:
    model, test_accuracy = train_model()
except Exception as e:
    st.error("The public training dataset could not be loaded. Check your internet connection and try again.")
    st.stop()

st.write("Enter the measurements below to receive an illustrative model estimate.")
with st.form("risk_form"):
    c1, c2 = st.columns(2)
    with c1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=110)
        bp = st.number_input("Blood pressure (mm Hg)", min_value=0, max_value=200, value=72)
        skin = st.number_input("Skin thickness (mm)", min_value=0, max_value=100, value=20)
    with c2:
        insulin = st.number_input("Insulin (mu U/mL)", min_value=0, max_value=900, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=27.0, step=0.1)
        dpf = st.number_input("Diabetes pedigree function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=30)
    submitted = st.form_submit_button("Estimate")

if submitted:
    sample = pd.DataFrame([{
        "Pregnancies": pregnancies, "Glucose": glucose,
        "BloodPressure": bp, "SkinThickness": skin,
        "Insulin": insulin, "BMI": bmi,
        "DiabetesPedigreeFunction": dpf, "Age": age
    }], columns=FEATURES)
    probability = float(model.predict_proba(sample)[0][1])
    st.subheader("Model estimate")
    st.metric("Estimated positive-class probability", f"{probability * 100:.1f}%")
    if probability >= 0.5:
        st.error("The model classifies this sample in the higher-score group.")
    else:
        st.success("The model classifies this sample in the lower-score group.")
    st.caption("This is a model output, not an individual's actual probability of developing diabetes.")

with st.expander("About this project"):
    st.markdown("""
    - **Goal:** demonstrate a machine-learning classification workflow for diabetes screening.
    - **Dataset:** Pima Indians Diabetes dataset (public educational dataset).
    - **Algorithm:** Random Forest classifier.
    - **Preprocessing:** median imputation for missing/zero-coded measurements.
    - **Evaluation:** held-out test split; displayed accuracy is a dataset-specific teaching metric.
    - **Limitations:** the dataset is small and population-specific; performance may not generalize to other people or settings.
    """)
    st.write(f"Hold-out accuracy on this run: **{test_accuracy:.3f}**")
