import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Supply Chain Analytics Dashboard", layout="wide")

# DEBUG MESSAGE (IMPORTANT)
st.write("✅ Streamlit app started")

from module1 import load_data, preprocess_data, train_model

# -----------------------------
# Load Dataset
# -----------------------------
DATA_PATH = "../DataCoSupplyChainDataset.csv"

df = load_data(DATA_PATH)

st.write("📌 Dataset loaded successfully")
st.write("📌 Available columns:")
st.write(df.columns)

# -----------------------------
# Sidebar Filter
# -----------------------------
st.sidebar.header("Filters")

if "Customer Country" in df.columns:
    country_list = ["All"] + sorted(df["Customer Country"].dropna().unique().tolist())
    selected_country = st.sidebar.selectbox("Select Customer Country", country_list)

    if selected_country != "All":
        df = df[df["Customer Country"] == selected_country]

# -----------------------------
# KPIs
# -----------------------------
st.subheader("📊 Key Performance Indicators")

col1, col2, col3 = st.columns(3)

col1.metric("Total Orders", len(df))

if "Days for shipping (real)" in df.columns:
    col2.metric("Avg Actual Shipping Days", round(df["Days for shipping (real)"].mean(), 2))
else:
    col2.metric("Avg Actual Shipping Days", "N/A")

if "Days for shipment (scheduled)" in df.columns:
    col3.metric("Avg Scheduled Shipping Days", round(df["Days for shipment (scheduled)"].mean(), 2))
else:
    col3.metric("Avg Scheduled Shipping Days", "N/A")

# -----------------------------
# Delay Analysis
# -----------------------------
if "Days for shipping (real)" in df.columns and "Days for shipment (scheduled)" in df.columns:
    st.subheader("⏱ Delivery Delay Analysis")

    delay = df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]

    fig, ax = plt.subplots()
    ax.hist(delay, bins=30)
    ax.set_xlabel("Delivery Delay (Days)")
    ax.set_ylabel("Number of Orders")

    st.pyplot(fig)

# -----------------------------
# Delivery Risk Analysis
# -----------------------------
if "Delivery Status" in df.columns:
    st.subheader("⚠️ Delivery Risk Distribution")

    risk_counts = df["Delivery Status"].value_counts()

    fig2, ax2 = plt.subplots()
    risk_counts.plot(kind="bar", ax=ax2)
    ax2.set_ylabel("Number of Orders")

    st.pyplot(fig2)

# -----------------------------
# Machine Learning Section
# -----------------------------
st.subheader("🤖 Delivery Risk Prediction (Machine Learning)")

df_ml = preprocess_data(df)

if len(df_ml) > 0:
    accuracy, conf_matrix = train_model(df_ml)

    st.write(f"**Model Accuracy:** {round(accuracy * 100, 2)}%")
    st.write("**Confusion Matrix:**")
    st.write(conf_matrix)
else:
    st.write("Not enough data to train model.")
