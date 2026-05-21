import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

import pickle
import numpy as np
import pandas as pd
import streamlit as st
import shap
import plotly.graph_objects as go

from src.preprocessing import load_and_engineer_features
from decision_engine import score_customer, explain_decision


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Ethical Lender",
    layout="centered"
)

st.title("🛡️ Ethical Lender")
st.caption("Bank-grade Credit Risk Decision System")


# =========================================================
# CLEAN UI STYLE
# =========================================================
st.markdown("""
<style>
html, body, [class*="css"]  {
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# PATHS (FIXED STRUCTURE)
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, "data", "lender.db")
MODEL_PATH = os.path.join(BASE_DIR, "models", "risk_model_bank_grade.pkl")


# =========================================================
# LOAD MODEL (CACHED)
# =========================================================
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model = load_model()


# =========================================================
# LOAD DATA (CACHED - IMPORTANT FOR PERFORMANCE)
# =========================================================
@st.cache_data
def load_data():
    return load_and_engineer_features(DB_PATH)

df = load_data()


# Ensure stable ID
if "ID" not in df.columns:
    df.insert(0, "ID", np.arange(len(df)) + 1)


feature_names = model.feature_names_in_


# =========================================================
# SHAP EXPLAINER (CACHED)
# =========================================================
@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)

explainer = load_explainer(model)


# =========================================================
# SIDEBAR INPUT
# =========================================================
st.sidebar.header("Customer Search")

user_id = st.sidebar.number_input(
    "Customer ID",
    min_value=1,
    max_value=len(df),
    value=1
)


# =========================================================
# MAIN ACTION
# =========================================================
if st.button("Analyze Customer"):

    customer = df[df["ID"] == user_id]

    if customer.empty:
        st.error("Customer not found")
        st.stop()

    # SAFE FEATURE ALIGNMENT
    X_customer = customer.reindex(columns=feature_names)

    # =====================================================
    # PREDICTION + DECISION
    # =====================================================
    result = score_customer(model, X_customer)
    explanation = explain_decision(result)

    # =====================================================
    # HEADER RESULTS
    # =====================================================
    st.markdown(f"## Customer #{user_id}")

    st.metric("Decision", result["decision"])
    st.metric("Risk Score", f"{result['risk_score']}%")
    st.metric("Probability", f"{result['probability']:.2%}")

    st.markdown(f"### Risk Level: {result['risk_label']}")


    # =====================================================
    # GAUGE CHART
    # =====================================================
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=result["risk_score"],
            title={"text": result["decision"]},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": result["color"]},
                "steps": [
                    {"range": [0, 35], "color": "#b7efc5"},
                    {"range": [35, 60], "color": "#ffe066"},
                    {"range": [60, 100], "color": "#ffadad"}
                ]
            }
        )
    )

    st.plotly_chart(fig, use_container_width=True)


    # =====================================================
    # SHAP ANALYSIS
    # =====================================================
    shap_values = explainer.shap_values(X_customer)

    # Handle binary classification output
    if isinstance(shap_values, list):
        shap_vals = shap_values[1][0]
    else:
        shap_vals = shap_values[0]

    impact_df = pd.DataFrame({
        "feature": X_customer.columns,
        "impact": shap_vals
    })

    impact_df["abs_impact"] = impact_df["impact"].abs()

    top_features = impact_df.sort_values(
        by="abs_impact",
        ascending=False
    ).head(5)


    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================
    st.markdown("---")
    st.subheader("📊 Key Risk Drivers")

    st.bar_chart(top_features.set_index("feature")["abs_impact"])


    # =====================================================
    # FEATURE EXPLANATION
    # =====================================================
    st.markdown("---")
    st.subheader("🧠 Feature Explanation")

    for _, row in top_features.iterrows():

        feature = row["feature"]
        impact = row["impact"]

        if impact > 0:
            icon = "🔺"
            effect = "increases risk"
        else:
            icon = "🔻"
            effect = "reduces risk"

        st.write(f"{icon} **{feature}** → {effect}")


    # =====================================================
    # BUSINESS EXPLANATION
    # =====================================================
    st.markdown("---")
    st.subheader("📌 Decision Explanation")

    st.info(explanation)