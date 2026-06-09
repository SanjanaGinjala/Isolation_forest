import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ---------------------------------
# Page Config
# ---------------------------------

st.set_page_config(
    page_title="Isolation Forest",
    page_icon="🌲",
    layout="wide"
)

# ---------------------------------
# Header
# ---------------------------------

st.markdown("""
# 🌲 Isolation Forest Anomaly Detection

Detect anomalies (outliers) in datasets using the Isolation Forest algorithm.

---
""")

# ---------------------------------
# Sidebar
# ---------------------------------

st.sidebar.header("⚙️ Settings")

dataset_option = st.sidebar.selectbox(
    "Select Dataset",
    [
        "Iris",
        "Wine",
        "Breast Cancer"
    ]
)

# ---------------------------------
# Load Dataset
# ---------------------------------

if dataset_option == "Iris":
    dataset = load_iris(as_frame=True)

elif dataset_option == "Wine":
    dataset = load_wine(as_frame=True)

else:
    dataset = load_breast_cancer(as_frame=True)

df = dataset.frame

# ---------------------------------
# Dataset Preview
# ---------------------------------

st.subheader("📊 Dataset Preview")

col1, col2 = st.columns([3,1])

with col1:
    st.dataframe(df.head())

with col2:
    st.metric("Rows", df.shape[0])
    st.metric("Columns", df.shape[1])

# ---------------------------------
# Feature Selection
# ---------------------------------

numeric_cols = df.select_dtypes(
    include=["float64", "int64"]
).columns.tolist()

if "target" in numeric_cols:
    numeric_cols.remove("target")

st.subheader("🎯 Feature Selection")

selected_features = st.multiselect(
    "Choose Features",
    numeric_cols,
    default=numeric_cols
)

if len(selected_features) < 2:
    st.warning("Select at least 2 features.")
    st.stop()

# ---------------------------------
# Parameters
# ---------------------------------

st.subheader("⚙️ Isolation Forest Parameters")

c1, c2 = st.columns(2)

with c1:
    contamination = st.slider(
        "Contamination (%)",
        min_value=1,
        max_value=30,
        value=5
    )

with c2:
    n_estimators = st.slider(
        "Number of Trees",
        min_value=50,
        max_value=500,
        value=100,
        step=50
    )

# ---------------------------------
# Data Preparation
# ---------------------------------

X = df[selected_features]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ---------------------------------
# Run Model
# ---------------------------------

if st.button("🚀 Detect Anomalies"):

    with st.spinner("Detecting anomalies..."):

        model = IsolationForest(
            contamination=contamination/100,
            n_estimators=n_estimators,
            random_state=42
        )

        predictions = model.fit_predict(
            X_scaled
        )

        scores = model.decision_function(
            X_scaled
        )

        result_df = df.copy()

        result_df["Anomaly"] = predictions
        result_df["Anomaly Score"] = scores

    st.success("Detection Completed!")

    # ----------------------------
    # Statistics
    # ----------------------------

    total_anomalies = (
        result_df["Anomaly"] == -1
    ).sum()

    normal_points = (
        result_df["Anomaly"] == 1
    ).sum()

    st.subheader("📈 Detection Summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Total Samples",
            len(result_df)
        )

    with c2:
        st.metric(
            "Normal Points",
            normal_points
        )

    with c3:
        st.metric(
            "Anomalies",
            total_anomalies
        )

    # ----------------------------
    # Result Dataset
    # ----------------------------

    st.subheader("📋 Result Dataset")

    st.dataframe(result_df)

    # ----------------------------
    # Visualization
    # ----------------------------

    st.subheader("📉 Anomaly Visualization")

    feature_x = st.selectbox(
        "X Axis",
        selected_features,
        index=0
    )

    feature_y = st.selectbox(
        "Y Axis",
        selected_features,
        index=1
    )

    fig, ax = plt.subplots(
        figsize=(10,6)
    )

    normal = result_df[
        result_df["Anomaly"] == 1
    ]

    anomaly = result_df[
        result_df["Anomaly"] == -1
    ]

    ax.scatter(
        normal[feature_x],
        normal[feature_y],
        label="Normal"
    )

    ax.scatter(
        anomaly[feature_x],
        anomaly[feature_y],
        label="Anomaly"
    )

    ax.set_xlabel(feature_x)
    ax.set_ylabel(feature_y)

    ax.set_title(
        "Isolation Forest Anomaly Detection"
    )

    ax.legend()

    st.pyplot(fig)

    # ----------------------------
    # Top Anomalies
    # ----------------------------

    st.subheader("🚨 Top Anomalies")

    anomaly_df = result_df[
        result_df["Anomaly"] == -1
    ]

    st.dataframe(anomaly_df)

    # ----------------------------
    # Download
    # ----------------------------

    csv = result_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Results",
        csv,
        "isolation_forest_results.csv",
        "text/csv"
    )

# ---------------------------------
# Footer
# ---------------------------------

st.markdown("---")

st.info(
    "Isolation Forest works by isolating observations. Anomalies are easier to isolate and therefore require fewer splits in the random trees."
)