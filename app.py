
import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_openml
import joblib
import plotly.express as px
import os

from database import save_predictions

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection")
st.caption("Machine Learning Based Fraud Detection Dashboard")

MODEL_PATH = "models/fraud_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found!")
    st.stop()

model = joblib.load(MODEL_PATH)

st.success("Machine Learning Model Loaded Successfully!")

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Fraud Prediction"]
)

if page == "Dashboard":

    st.header("Transaction Analysis")
    os.makedirs("data", exist_ok=True)

    if not os.path.exists("data/creditcard.csv"):
        with st.spinner("Downloading Credit Card Dataset..."):
            data = fetch_openml(
                "creditcard",
                version=1,
                as_frame=True
            )

            df = data.frame
            df["Class"] = df["Class"].astype(int)
            df.to_csv("data/creditcard.csv", index=False)

    df = pd.read_csv("data/creditcard.csv")

    total = len(df)
    fraud = int(df["Class"].sum())
    genuine = total - fraud

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", f"{total:,}")
    col2.metric("Fraud Transactions", f"{fraud:,}")
    col3.metric("Genuine Transactions", f"{genuine:,}")

    st.subheader("Transaction Distribution")

    chart_data = pd.DataFrame({
        "Transaction Type": ["Genuine", "Fraud"],
        "Count": [genuine, fraud]
    })

    fig = px.pie(
        chart_data,
        names="Transaction Type",
        values="Count",
        hole=0.5,
        title="Fraud vs Genuine Transactions"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)


elif page == "Fraud Prediction":

    st.header("Predict Fraud Transactions")

    st.write(
        "Upload a CSV containing 29 input columns "
        "without Class."
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        if "Class" in data.columns:
            data = data.drop(columns=["Class"])

        expected_columns = list(model.feature_names_in_)

        if set(data.columns) != set(expected_columns):

            st.error("CSV columns do not match the trained model.")

        elif data.isnull().any().any():

            st.error("CSV contains missing values.")

        else:

            data = data[expected_columns]

            predictions = model.predict(data)

            results = data.copy()

            results["Prediction"] = [
                "Fraud" if p == 1 else "Genuine"
                for p in predictions
            ]

            st.success("Prediction Completed!")

            fraud_count = int((predictions == 1).sum())
            genuine_count = int((predictions == 0).sum())

            col1, col2 = st.columns(2)

            col1.metric("Fraud Detected", fraud_count)
            col2.metric("Genuine Transactions", genuine_count)

            st.subheader("Prediction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            if st.button("Save Results to SQL Database"):

                save_predictions(results)

                st.success("Results saved successfully!")

            csv = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Prediction Results",
                csv,
                "fraud_predictions.csv",
                "text/csv"
            )
