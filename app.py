
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Trustworthy AI | Cybersecurity SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_DIR = Path(__file__).resolve().parent

ARTIFACTS_DIR = Path(r"E:\Trustworthy_AI_Cybersecurity")
MODEL_PATH = ARTIFACTS_DIR / "models" / "best_mlp_model.keras"
PROCESSED_DIR = ARTIFACTS_DIR / "processed"

RESULTS_DIR = PROJECT_DIR / "results"

SCALER_PATH = PROCESSED_DIR / "robust_scaler.pkl"
LABEL_PATH = PROCESSED_DIR / "label_mapping.json"
LOG_PATH = PROCESSED_DIR / "log_features.json"
FEATURES_PATH = PROCESSED_DIR / "feature_names.json"


# ============================================================
# 2. CUSTOM DARK THEME
# ============================================================

st.markdown("""
<style>
    .stApp {
        background-color: #080e19;
        color: #e5edf8;
    }

    [data-testid="stSidebar"] {
        background-color: #0b1422;
        border-right: 1px solid #1c2b42;
    }

    [data-testid="stMetric"] {
        background-color: #142238;
        border: 1px solid #243b59;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #9aabc3;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff;
    }

    h1, h2, h3 {
        color: #f1f5fb;
    }

    .main-header {
        font-size: 30px;
        font-weight: 700;
        color: #ffffff;
    }

    .sub-header {
        color: #91a4bd;
        font-size: 14px;
    }

    .status-card {
        background: #142238;
        border: 1px solid #243b59;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 12px;
    }

    div[data-testid="stFileUploader"] {
        background-color: #111e30;
        border-radius: 10px;
        padding: 12px;
    }

    .stButton button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        border: none;
    }

    .stButton button:hover {
        background-color: #1d4ed8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD MODEL AND PREPROCESSING FILES
# ============================================================

@st.cache_resource
def load_artifacts():

    required_files = [
        MODEL_PATH,
        SCALER_PATH,
        LABEL_PATH,
        LOG_PATH,
        FEATURES_PATH
    ]

    missing = [str(p) for p in required_files if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(missing)
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)

    with open(LOG_PATH, "r", encoding="utf-8") as f:
        log_features = json.load(f)

    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    reverse_mapping = {
        int(index): label
        for label, index in label_mapping.items()
    }

    return (
        model,
        scaler,
        label_mapping,
        reverse_mapping,
        log_features,
        feature_names
    )


@st.cache_data
def load_json_file(path):

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_file(filename):

    path = RESULTS_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return None


# ============================================================
# 4. COMMON FUNCTIONS
# ============================================================

def apply_preprocessing(data, scaler, log_features, feature_names):

    data = data.copy()

    # Keep the exact feature order used during training
    data = data[feature_names]

    # Convert all features to numeric
    for column in feature_names:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.replace([np.inf, -np.inf], np.nan)

    if data.isna().any().any():
        raise ValueError(
            "The uploaded file contains missing or invalid values. "
            "Please clean the file before prediction."
        )

    # Same signed log transformation used during training
    for column in log_features:
        if column in data.columns:
            values = data[column].to_numpy(dtype=np.float64)

            data[column] = (
                np.sign(values) * np.log1p(np.abs(values))
            )

    # Same scaler fitted on training data
    transformed = scaler.transform(data)

    return transformed.astype(np.float32)


def make_prediction(data, artifacts):

    (
        model,
        scaler,
        label_mapping,
        reverse_mapping,
        log_features,
        feature_names
    ) = artifacts

    transformed_data = apply_preprocessing(
        data,
        scaler,
        log_features,
        feature_names
    )

    probabilities = model.predict(
        transformed_data,
        verbose=0
    )

    predicted_indices = np.argmax(probabilities, axis=1)

    confidence = np.max(probabilities, axis=1) * 100

    predicted_labels = [
        reverse_mapping[int(index)]
        for index in predicted_indices
    ]

    results = pd.DataFrame({
        "Predicted Class": predicted_labels,
        "Confidence (%)": np.round(confidence, 2)
    })

    results["Status"] = results["Predicted Class"].apply(
        lambda x: "BENIGN" if x == "BENIGN" else "ATTACK"
    )

    return results, probabilities


def show_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080e19",
        plot_bgcolor="#111e30",
        font=dict(color="#e5edf8"),
        margin=dict(l=20, r=20, t=45, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)


def show_image(filename, caption=None):

    path = RESULTS_DIR / filename

    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Report image not found: {filename}")


# ============================================================
# 5. LOAD ARTIFACTS
# ============================================================

st.sidebar.title("🛡️ TRUST AI")
st.sidebar.caption("Network Intrusion Detection System")
st.sidebar.divider()

try:
    artifacts = load_artifacts()
    model_ready = True

except Exception as error:
    model_ready = False
    artifacts = None
    st.error(f"Model loading error: {error}")


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

pages = [
    "Dashboard",
    "Live Prediction",
    "Model Evaluation",
    "Robustness Testing",
    "Confidence Calibration",
    "OOD Detection",
    "Reports"
]

selected_page = st.sidebar.radio(
    "NAVIGATION",
    pages
)

st.sidebar.divider()

if model_ready:
    st.sidebar.success("AI Model: Loaded")
else:
    st.sidebar.error("AI Model: Not Loaded")

st.sidebar.caption("MLP | 10 Attack Classes")
st.sidebar.caption("CICIDS2017 Dataset")


# ============================================================
# 7. DASHBOARD
# ============================================================

if selected_page == "Dashboard":

    st.markdown(
        '<div class="main-header">Security Operations Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">Trustworthy AI-powered Network Intrusion Detection</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Test Accuracy", "99.31%")

    with col2:
        st.metric("Weighted F1-Score", "99.50%")

    with col3:
        st.metric("Macro F1-Score", "74.72%")

    with col4:
        st.metric("Attack Classes", "9 + BENIGN")

    st.markdown("### Model Overview")

    left, right = st.columns(2)

    with left:
        st.markdown('<div class="status-card">', unsafe_allow_html=True)
        st.subheader("AI Detection Model")
        st.write("Multi-Layer Perceptron (MLP)")
        st.write("65 Network Traffic Features")
        st.write("10 Output Classes")
        st.write("Softmax Classification")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="status-card">', unsafe_allow_html=True)
        st.subheader("Trustworthiness Components")
        st.write("✓ RobustScaler preprocessing")
        st.write("✓ Confidence Calibration")
        st.write("✓ Gaussian Noise Testing")
        st.write("✓ Out-of-Distribution Detection")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Model Confusion Matrix")
    show_image("mlp_confusion_matrix.png")

    st.caption(
        "These are saved experimental results from the CICIDS2017 test set. "
        "This dashboard does not monitor a live network connection."
    )


# ============================================================
# 8. LIVE PREDICTION
# ============================================================

elif selected_page == "Live Prediction":

    st.title("Network Traffic Prediction")

    st.write(
        "Upload a CSV file containing network traffic records. "
        "The trained MLP model will classify each record."
    )

    st.info(
        "The uploaded CSV must contain the same 65 feature columns "
        "used during model training. The Label column is not required."
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            input_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")

            st.dataframe(
                input_data.head(),
                use_container_width=True
            )

            feature_names = artifacts[5]

            missing_features = [
                col for col in feature_names
                if col not in input_data.columns
            ]

            if missing_features:

                st.error(
                    f"Missing {len(missing_features)} required features."
                )

                st.write(missing_features)

            else:

                st.success(
                    f"All {len(feature_names)} required features are available."
                )

                if st.button("Run AI Detection", type="primary"):

                    with st.spinner("Analyzing network traffic..."):

                        predictions, probabilities = make_prediction(
                            input_data,
                            artifacts
                        )

                    st.success("Prediction completed successfully!")

                    total_records = len(predictions)

                    attack_count = (
                        predictions["Status"] == "ATTACK"
                    ).sum()

                    benign_count = (
                        predictions["Status"] == "BENIGN"
                    ).sum()

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Total Records", total_records)
                    col2.metric("Benign Records", int(benign_count))
                    col3.metric("Detected Attacks", int(attack_count))

                    st.markdown("### Prediction Results")

                    display_results = predictions.copy()
                    display_results.insert(
                        0,
                        "Record",
                        range(1, len(display_results) + 1)
                    )

                    st.dataframe(
                        display_results,
                        use_container_width=True
                    )

                    st.markdown("### Predicted Class Distribution")

                    distribution = (
                        predictions["Predicted Class"]
                        .value_counts()
                        .reset_index()
                    )

                    distribution.columns = ["Attack Class", "Count"]

                    fig = px.bar(
                        distribution,
                        x="Attack Class",
                        y="Count",
                        color="Attack Class",
                        title="Detected Traffic Classes"
                    )

                    show_chart(fig)

                    csv_data = display_results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="prediction_results.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

elif selected_page == "Model Evaluation":

    st.title("Model Evaluation")

    st.write("Performance evaluation on the held-out test dataset.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "99.31%")
    col2.metric("Macro Precision", "72.95%")
    col3.metric("Macro Recall", "90.90%")
    col4.metric("Macro F1", "74.72%")

    st.markdown("### Confusion Matrix")
    show_image("mlp_confusion_matrix.png")

    report = read_csv_file("mlp_classification_report.csv")

    if report is not None:

        st.markdown("### Classification Report")
        st.dataframe(report, use_container_width=True)

    metrics = load_json_file(
        RESULTS_DIR / "mlp_test_metrics.json"
    )

    if metrics:
        st.markdown("### Detailed Test Metrics")
        st.json(metrics)


# ============================================================
# 10. ROBUSTNESS TESTING
# ============================================================

elif selected_page == "Robustness Testing":

    st.title("Gaussian Noise Robustness")

    st.write(
        "Evaluation of model performance under different synthetic "
        "Gaussian noise levels."
    )

    robustness = read_csv_file(
        "gaussian_noise_robustness.csv"
    )

    if robustness is not None:

        st.markdown("### Robustness Results")

        st.dataframe(
            robustness,
            use_container_width=True
        )

        numeric_columns = robustness.select_dtypes(
            include=np.number
        ).columns.tolist()

        if len(numeric_columns) >= 2:

            x_column = st.selectbox(
                "X-axis",
                numeric_columns,
                index=0
            )

            y_column = st.selectbox(
                "Performance Metric",
                numeric_columns,
                index=min(1, len(numeric_columns) - 1)
            )

            fig = px.line(
                robustness,
                x=x_column,
                y=y_column,
                markers=True,
                title="Model Performance Under Gaussian Noise"
            )

            show_chart(fig)

    else:
        st.warning("Robustness results file was not found.")

    st.markdown("### Saved Robustness Visualization")
    show_image("gaussian_noise_robustness.png")

    st.caption(
        "Gaussian noise is a synthetic robustness test, "
        "not a simulation of every real-world cyberattack."
    )


# ============================================================
# 11. CONFIDENCE CALIBRATION
# ============================================================

elif selected_page == "Confidence Calibration":

    st.title("Confidence Calibration")

    st.write(
        "Evaluation of confidence calibration using Temperature Scaling."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Optimal Temperature", "1.08495")
    col2.metric("ECE Before", "0.002812")
    col3.metric("ECE After", "0.002494")

    st.markdown("### Reliability Diagram")
    show_image("calibration_reliability_diagram.png")

    st.markdown("### Calibration Metrics")
    show_image("calibration_metrics_comparison.png")

    st.markdown("### Confidence Distribution")
    show_image("calibration_confidence_distribution.png")

    calibration = read_csv_file(
        "calibration_comparison.csv"
    )

    if calibration is not None:

        st.markdown("### Calibration Comparison")
        st.dataframe(
            calibration,
            use_container_width=True
        )


# ============================================================
# 12. OOD DETECTION
# ============================================================

elif selected_page == "OOD Detection":

    st.title("Out-of-Distribution Detection")

    st.write(
        "Comparison of three OOD scoring methods: "
        "Maximum Softmax Probability, Predictive Entropy, and Energy."
    )

    ood = read_csv_file("ood_detection_metrics.csv")

    if ood is not None:

        st.markdown("### OOD Detection Results")

        st.dataframe(
            ood,
            use_container_width=True
        )

    st.markdown("### AUROC Comparison")
    show_image("ood_comparison_AUROC.png")

    st.markdown("### AUPR Comparison")
    show_image("ood_comparison_AUPR.png")

    st.markdown("### FPR at 95% TPR")
    show_image("ood_comparison_FPR_95TPR.png")

    st.markdown("### OOD Detection Rate")
    show_image("ood_comparison_OOD_Detection_Rate.png")

    st.markdown("### ROC Curves")
    show_image("ood_roc_curves.png")

    st.caption(
        "OOD experiments use synthetic Gaussian noise as unfamiliar input. "
        "They do not represent real unseen attack families."
    )


# ============================================================
# 13. REPORTS
# ============================================================

elif selected_page == "Reports":

    st.title("Project Reports")

    st.write(
        "Browse and download the generated experimental reports."
    )

    report_files = [
        "mlp_classification_report.csv",
        "mlp_confusion_matrix.csv",
        "mlp_test_metrics.json",
        "gaussian_noise_robustness.csv",
        "gaussian_noise_performance_drop.csv",
        "calibration_comparison.csv",
        "calibration_per_class.csv",
        "ood_detection_metrics.csv",
        "ood_threshold_comparison.csv",
        "ood_score_distribution_summary.csv"
    ]

    st.markdown("### Available Data Reports")

    for filename in report_files:

        file_path = RESULTS_DIR / filename

        if file_path.exists():

            with open(file_path, "rb") as f:
                file_bytes = f.read()

            st.download_button(
                label=f"Download {filename}",
                data=file_bytes,
                file_name=filename,
                key=f"download_{filename}"
            )

    st.divider()

    image_files = [
        "mlp_confusion_matrix.png",
        "gaussian_noise_robustness.png",
        "calibration_reliability_diagram.png",
        "calibration_metrics_comparison.png",
        "calibration_confidence_distribution.png",
        "calibration_per_class_comparison.png",
        "ood_roc_curves.png",
        "ood_precision_recall_curves.png",
        "ood_confidence_distributions.png",
        "ood_metrics_comparison.png",
        "ood_comparison_AUROC.png",
        "ood_comparison_AUPR.png",
        "ood_comparison_FPR_95TPR.png",
        "ood_comparison_OOD_Detection_Rate.png"
    ]

    st.markdown("### Available Visualizations")

    for filename in image_files:

        file_path = RESULTS_DIR / filename

        if file_path.exists():

            with open(file_path, "rb") as f:
                image_bytes = f.read()

            st.download_button(
                label=f"Download {filename}",
                data=image_bytes,
                file_name=filename,
                mime="image/png",
                key=f"image_{filename}"
            )


# ============================================================
# 14. FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "Trustworthy AI for Cybersecurity"
)

st.sidebar.caption(
    "CICIDS2017 | Deep Learning Project"
)
