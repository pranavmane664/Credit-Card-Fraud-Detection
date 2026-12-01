
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "creditcard.csv"

MODEL_PATHS = [
    BASE_DIR / "models" / "fraud_model.pkl",
    BASE_DIR / "fraud_model.pkl"
]

# --------------------------------------------------
# CUSTOM CSS

# --------------------------------------------------
# DARK NAVY + TEAL THEME
# --------------------------------------------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background: #101827;
    color: #F1F5F9;
}

/* Main content */
section[data-testid="stMain"] {
    background: #101827;
}

/* All normal text */
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp div {
    color: #F1F5F9;
}

/* Headings */
h1, h2, h3, h4 {
    color: #38D6C5 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #17243A;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1D2D46;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #31506D;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #38D6C5 !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background: #1D2D46;
}

/* Buttons */
.stButton > button {
    background: #159B9A;
    color: #FFFFFF !important;
    border: none;
    border-radius: 8px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #117C7B;
    color: #FFFFFF !important;
}

/* Download button */
.stDownloadButton > button {
    background: #159B9A;
    color: white !important;
}

/* Input boxes */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background: #24344D !important;
    color: white !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #1D2D46;
    border-radius: 10px;
    padding: 10px;
}

/* Alerts */
.stAlert {
    background: #1D2D46;
}

/* Caption */
.stCaption {
    color: #CBD5E1 !important;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# --------------------------------------------------
# DATASET FUNCTIONS
# --------------------------------------------------
def clean_columns(df):
    """Clean spaces and BOM characters from column names."""
    df.columns = [
        str(col).replace("\ufeff", "").strip()
        for col in df.columns
    ]
    return df


def find_column(df, possible_names):
    """Find a column without depending on upper/lower case."""
    lookup = {str(col).strip().lower(): col for col in df.columns}

    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def load_dataset(uploaded_file=None):
    """Load CSV from upload or the project's data folder."""
    try:
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
        elif DATA_FILE.exists():
            df = pd.read_csv(DATA_FILE)
        else:
            return None, (
                f"Dataset file not found: {DATA_FILE}\n"
                "Upload your creditcard.csv file using the uploader below."
            )

        df = clean_columns(df)

        if df.empty:
            return None, "The CSV file is empty."

        return df, None

    except Exception as error:
        return None, f"Could not read the CSV file: {error}"


# --------------------------------------------------
# MODEL FUNCTIONS
# --------------------------------------------------
def load_model():
    for model_path in MODEL_PATHS:
        if model_path.exists():
            try:
                return joblib.load(model_path), None
            except Exception as error:
                return None, f"Model could not be loaded: {error}"

    return None, "Model file not found. Expected models/fraud_model.pkl"


# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("💳 Credit Card Fraud Detection")
st.caption("Machine Learning Based Fraud Analysis Dashboard")

st.markdown("---")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Fraud Prediction",
        "Dataset Information",
        "Model Information"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Credit Card Fraud Detection\n\n"
    "Python | Machine Learning | Streamlit | Plotly"
)


# --------------------------------------------------
# DATASET UPLOAD AND LOAD
# --------------------------------------------------
uploaded_file = st.sidebar.file_uploader(
    "Upload Credit Card CSV",
    type=["csv"]
)

df, data_error = load_dataset(uploaded_file)

if data_error:
    st.error(data_error)
    st.stop()

# Detect important columns
class_col = find_column(
    df,
    ["Class", "class", "is_fraud", "fraud", "target", "label"]
)

amount_col = find_column(
    df,
    ["Amount", "amount", "transaction_amount"]
)

time_col = find_column(
    df,
    ["Time", "time", "transaction_time"]
)

# Convert detected numeric columns safely
for col in [class_col, amount_col, time_col]:
    if col is not None:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows with missing target values if target exists
if class_col is not None:
    df = df.dropna(subset=[class_col])

# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------
if page == "Dashboard":

    st.header("📊 Fraud Detection Dashboard")

    if class_col is None:
        st.warning(
            "Fraud target column was not found. "
            "Expected a column such as Class or is_fraud. "
            "Please check your dataset."
        )
        st.write("Available columns:", df.columns.tolist())
        st.dataframe(df.head(20), use_container_width=True)
        st.stop()

    # Fraud and genuine counts
    total_transactions = len(df)
    fraud_count = int((df[class_col] == 1).sum())
    genuine_count = int((df[class_col] == 0).sum())

    fraud_percentage = (
        (fraud_count / total_transactions) * 100
        if total_transactions > 0 else 0
    )

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", f"{total_transactions:,}")
    c2.metric("Fraud Transactions", f"{fraud_count:,}")
    c3.metric("Genuine Transactions", f"{genuine_count:,}")
    c4.metric("Fraud Rate", f"{fraud_percentage:.2f}%")

    st.markdown("---")

    # Amount filter
    filtered_df = df.copy()

    if amount_col is not None:
        st.subheader("Transaction Amount Filter")

        valid_amounts = df[amount_col].dropna()

        if not valid_amounts.empty:
            min_amount = float(valid_amounts.min())
            max_amount = float(valid_amounts.max())

            if min_amount < max_amount:
                selected_range = st.slider(
                    "Select amount range",
                    min_value=min_amount,
                    max_value=max_amount,
                    value=(min_amount, max_amount)
                )

                filtered_df = df[
                    df[amount_col].between(
                        selected_range[0],
                        selected_range[1]
                    )
                ]
            else:
                st.info("All transactions have the same amount.")

    st.markdown("---")

    # Charts
    left, right = st.columns(2)

    with left:
        st.subheader("Fraud vs Genuine Transactions")

        counts = (
            filtered_df[class_col]
            .map({0: "Genuine", 1: "Fraud"})
            .fillna("Other")
            .value_counts()
            .reset_index()
        )

        counts.columns = ["Transaction Type", "Count"]

        fig = px.pie(
            counts,
            names="Transaction Type",
            values="Count",
            hole=0.45,
            title="Transaction Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Transaction Class Count")

        class_counts = (
            filtered_df[class_col]
            .map({0: "Genuine", 1: "Fraud"})
            .fillna("Other")
            .value_counts()
            .reset_index()
        )

        class_counts.columns = ["Transaction Type", "Count"]

        fig = px.bar(
            class_counts,
            x="Transaction Type",
            y="Count",
            color="Transaction Type",
            title="Number of Transactions"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Amount charts
    if amount_col is not None:
        st.markdown("---")
        left, right = st.columns(2)

        with left:
            st.subheader("Transaction Amount Distribution")

            fig = px.histogram(
                filtered_df,
                x=amount_col,
                color=class_col,
                nbins=40,
                title="Amount Distribution by Class"
            )

            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.subheader("Fraud vs Genuine Amount")

            box_df = filtered_df.copy()
            box_df["Transaction Type"] = (
                box_df[class_col]
                .map({0: "Genuine", 1: "Fraud"})
                .fillna("Other")
            )

            fig = px.box(
                box_df,
                x="Transaction Type",
                y=amount_col,
                color="Transaction Type",
                title="Amount Comparison"
            )

            st.plotly_chart(fig, use_container_width=True)

    # Time chart only if Time exists
    if time_col is not None:
        st.markdown("---")
        st.subheader("Transaction Time Analysis")

        time_df = filtered_df.dropna(subset=[time_col]).copy()

        if not time_df.empty:
            time_df["Hour"] = (
                (time_df[time_col] / 3600) % 24
            ).astype(int)

            hourly = (
                time_df.groupby(["Hour", class_col])
                .size()
                .reset_index(name="Transactions")
            )

            hourly["Transaction Type"] = (
                hourly[class_col]
                .map({0: "Genuine", 1: "Fraud"})
                .fillna("Other")
            )

            fig = px.line(
                hourly,
                x="Hour",
                y="Transactions",
                color="Transaction Type",
                markers=True,
                title="Transactions by Hour"
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No valid time values are available.")

    st.markdown("---")
    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(100),
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Filtered Dataset",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_credit_card_data.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FRAUD PREDICTION PAGE
# --------------------------------------------------
elif page == "Fraud Prediction":

    st.header("🔍 Fraud Prediction")

    st.write(
        "Upload a transaction CSV file containing the same input "
        "features used when training your saved ML model."
    )

    model, model_error = load_model()

    if model is None:
        st.warning(model_error)
        st.info(
            "Place your trained model at "
            "models/fraud_model.pkl to enable prediction."
        )
    else:
        prediction_file = st.file_uploader(
            "Upload transaction file for prediction",
            type=["csv"],
            key="prediction_csv"
        )

        if prediction_file is not None:
            try:
                prediction_df = pd.read_csv(prediction_file)
                prediction_df = clean_columns(prediction_df)

                if not hasattr(model, "feature_names_in_"):
                    st.error(
                        "This model does not contain saved feature names. "
                        "Prediction cannot be safely matched automatically."
                    )
                else:
                    required_features = list(model.feature_names_in_)
                    missing_features = [
                        col for col in required_features
                        if col not in prediction_df.columns
                    ]

                    if missing_features:
                        st.error(
                            "The uploaded CSV is missing required model "
                            f"features: {missing_features}"
                        )
                        st.write(
                            "Required columns:",
                            required_features
                        )
                        st.write(
                            "Uploaded columns:",
                            prediction_df.columns.tolist()
                        )
                    else:
                        X = prediction_df[required_features].copy()

                        for col in X.columns:
                            X[col] = pd.to_numeric(
                                X[col],
                                errors="coerce"
                            )

                        if X.isna().any().any():
                            st.error(
                                "Some required feature values are missing "
                                "or non-numeric. Please correct the CSV."
                            )
                        else:
                            if st.button("Predict Transactions"):
                                predictions = model.predict(X)

                                result_df = prediction_df.copy()
                                result_df["Prediction"] = predictions
                                result_df["Result"] = np.where(
                                    predictions == 1,
                                    "Fraud",
                                    "Genuine"
                                )

                                st.success("Prediction completed!")

                                fraud_total = int(
                                    (predictions == 1).sum()
                                )
                                genuine_total = int(
                                    (predictions == 0).sum()
                                )

                                a, b = st.columns(2)
                                a.metric(
                                    "Predicted Fraud",
                                    fraud_total
                                )
                                b.metric(
                                    "Predicted Genuine",
                                    genuine_total
                                )

                                st.dataframe(
                                    result_df,
                                    use_container_width=True
                                )

                                st.download_button(
                                    "Download Prediction Results",
                                    data=result_df.to_csv(
                                        index=False
                                    ).encode("utf-8"),
                                    file_name="fraud_predictions.csv",
                                    mime="text/csv"
                                )

            except Exception as error:
                st.error(f"Prediction error: {error}")


# --------------------------------------------------
# DATASET INFORMATION PAGE
# --------------------------------------------------
elif page == "Dataset Information":

    st.header("📁 Dataset Information")

    st.metric("Total Rows", f"{len(df):,}")
    st.metric("Total Columns", len(df.columns))

    st.subheader("Column Names")
    st.write(df.columns.tolist())

    st.subheader("Data Types")
    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": [str(dtype) for dtype in df.dtypes]
    })
    st.dataframe(dtype_df, use_container_width=True)

    st.subheader("Missing Values")
    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })
    st.dataframe(missing_df, use_container_width=True)

    st.subheader("Statistical Summary")
    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.subheader("First 20 Rows")
    st.dataframe(df.head(20), use_container_width=True)


# --------------------------------------------------
# MODEL INFORMATION PAGE
# --------------------------------------------------
elif page == "Model Information":

    st.header("🤖 Machine Learning Model Information")

    model, model_error = load_model()

    if model is None:
        st.warning(model_error)
    else:
        st.success("Trained model loaded successfully!")

        st.write("Model Type:", type(model).__name__)

        if hasattr(model, "feature_names_in_"):
            st.subheader("Model Input Features")
            st.write(list(model.feature_names_in_))
        else:
            st.info("Saved model feature names are not available.")
        if hasattr(model, "feature_importances_") and hasattr(model, "feature_names_in_"):
            st.subheader("Feature Importance")

            importance_df = pd.DataFrame({
                "Feature": model.feature_names_in_,
                "Importance": model.feature_importances_
            }).sort_values(
                "Importance",
                ascending=False
            )

            fig = px.bar(
                importance_df.head(20),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 20 Important Features"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info(
                "Feature importance is not available for this model type."
            )

st.markdown("---")
st.caption("Credit Card Fraud Detection | Machine Learning Project")
