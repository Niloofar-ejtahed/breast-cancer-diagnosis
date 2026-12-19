import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import joblib
import matplotlib.pyplot as plt
import shap

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_wdbc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

st.set_page_config(page_title="Breast Cancer Decision Support System", layout="wide")

st.title("Breast Cancer Decision Support System")
st.markdown("""
    This system uses a **Voting Classifier** (Logistic Regression + Random Forest + XGBoost) 
    to predict breast cancer malignancy based on **10 key cell nucleus features**.
""")

FEATURE_NAMES = ['feature_1', 'feature_2', 'feature_3', 'feature_4', 'feature_5',
                 'feature_6', 'feature_7', 'feature_8', 'feature_9', 'feature_10']

DISPLAY_NAMES = [
    'Radius Mean', 'Texture Mean', 'Perimeter Mean', 'Area Mean',
    'Smoothness Mean', 'Compactness Mean', 'Concavity Mean',
    'Concave Points Mean', 'Symmetry Mean', 'Fractal Dimension Mean'
]

@st.cache_resource
def load_or_train_model():
    model_path = 'models/voting_classifier_10feat.pkl'
    scaler_path = 'models/scaler_10feat.pkl'

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler

    with st.spinner("Training model on 10 features..."):
        df = load_wdbc()
        X = df[FEATURE_NAMES]
        y = df['diagnosis']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        lr = LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=42)
        rf = RandomForestClassifier(n_estimators=50, max_depth=None, min_samples_split=2, random_state=42)
        xgb = XGBClassifier(learning_rate=0.1, max_depth=6, n_estimators=50, subsample=0.8, random_state=42, eval_metric='logloss')

        model = VotingClassifier(estimators=[('LR', lr), ('RF', rf), ('XGB', xgb)], voting='soft')
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        os.makedirs('models', exist_ok=True)
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)

        st.success(f"Model trained! Accuracy: {acc*100:.2f}%, AUC: {auc:.4f}")
        return model, scaler

try:
    model, scaler = load_or_train_model()
    model_loaded = True
except Exception as e:
    st.error(f"Error: {e}")
    model_loaded = False
    st.stop()

st.header("Enter Patient Data (10 features)")

cols = st.columns(4)
input_data = []
for i, (display_name, feature_name) in enumerate(zip(DISPLAY_NAMES, FEATURE_NAMES)):
    col_idx = i % 4
    val = cols[col_idx].number_input(display_name, value=0.0, format="%.4f", key=feature_name)
    input_data.append(val)

if st.button("Predict"):
    if not model_loaded:
        st.error("Model is not available.")
        st.stop()

    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    pred = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)
    with col1:
        if pred == 1:
            st.error(f"Malignant (Cancer) — {proba[1]*100:.2f}%")
        else:
            st.success(f"Benign (Healthy) — {proba[0]*100:.2f}%")

    with col2:
        st.metric("Confidence", f"{max(proba)*100:.2f}%")

    # ============================================
    # SHAP - نسخه نهایی (سازگار با هر مدلی)
    # ============================================
    st.subheader("Why this prediction? (SHAP Explanation)")

    try:
        explainer = shap.TreeExplainer(model.estimators_[1])
        shap_values = explainer.shap_values(input_scaled)

        if isinstance(shap_values, list):
            n_classes = len(shap_values)
            if n_classes >= 2:
                shap_vals = shap_values[1][0]
                base_val = explainer.expected_value[1]
            else:
                shap_vals = shap_values[0]
                base_val = explainer.expected_value
        else:
            shap_vals = shap_values[0]
            base_val = explainer.expected_value

        fig, ax = plt.subplots(figsize=(8, 5))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_vals,
                base_values=base_val,
                data=input_scaled[0],
                feature_names=DISPLAY_NAMES
            ),
            show=False
        )
        st.pyplot(fig)
        plt.close(fig)
    except Exception as e:
        st.warning(f"SHAP explanation temporarily unavailable: {e}")

    st.subheader("Clinical Report")
    st.info(f"""
    **Breast Cancer Diagnostic Report**
    - **Prediction:** {'Malignant' if pred == 1 else 'Benign'}
    - **Probability:** {max(proba)*100:.2f}%
    - **Recommended Action:** {'Immediate specialist consultation recommended' if pred == 1 else 'Regular screening advised'}
    """)