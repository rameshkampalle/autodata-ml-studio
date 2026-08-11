import streamlit as st
import pandas as pd
import numpy as np

from src.styles import apply_custom_styles
from src.data_processing import clean_dataset
from src.eda import plot_correlation_matrix, plot_distribution, plot_scatter
from src.modeling import detect_task_type, build_and_train_pipeline
from src.metrics import (
    calculate_classification_metrics, calculate_regression_metrics,
    plot_confusion_matrix, plot_actual_vs_predicted, plot_feature_importance
)

st.set_page_config(page_title="AutoData ML Studio", page_icon="🤖", layout="wide")
apply_custom_styles()

st.markdown('<p class="main-header">🤖 AutoData ML Studio</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Automated data ingestion, cleaning, exploratory analysis, and ML model benchmarking.</p>', unsafe_allow_html=True)

# Session state initializations
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None
if "model_results" not in st.session_state:
    st.session_state.model_results = None

with st.sidebar:
    st.header("⚙️ Data Cleaning Settings")
    drop_dups = st.checkbox("Drop Duplicate Rows", value=True)
    drop_high_nulls = st.checkbox("Drop Columns > 50% Missing", value=True)
    impute_missing = st.checkbox("Impute Remaining Missing Values", value=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "📂 Data Ingestion & Cleaning",
    "📊 Visual EDA",
    "⚙️ Model Workbench",
    "📈 Performance Diagnostics"
])

# --- TAB 1 ---
with tab1:
    st.subheader("1. Load & Inspect Raw Data")
    uploaded_file = st.file_uploader("Upload a CSV file to get started", type=["csv"])

    if uploaded_file is not None:
        try:
            st.session_state.raw_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Error loading CSV file: {e}")

    if st.session_state.raw_df is not None:
        df = st.session_state.raw_df
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", df.shape[0])
        c2.metric("Total Columns", df.shape[1])
        c3.metric("Total Missing Values", int(df.isna().sum().sum()))

        if st.button("🧼 Clean Data", type="primary"):
            st.session_state.cleaned_df = clean_dataset(df, drop_dups, drop_high_nulls, impute_missing)
            st.success("Data cleaned and saved!")

        if st.session_state.cleaned_df is not None:
            st.info(f"Cleaned Data Shape: {st.session_state.cleaned_df.shape}")
            st.dataframe(st.session_state.cleaned_df.head(), use_container_width=True)

# --- TAB 2 ---
with tab2:
    if st.session_state.cleaned_df is None:
        st.warning("Please upload and clean your dataset in Tab 1 first.")
    else:
        cdf = st.session_state.cleaned_df
        st.subheader("1. Correlation Matrix")
        corr_fig = plot_correlation_matrix(cdf)
        if corr_fig:
            st.plotly_chart(corr_fig, use_container_width=True)

        st.subheader("2. Distributions & Relationships")
        col1, col2 = st.columns(2)
        with col1:
            dist_col = st.selectbox("Select Feature for Distribution", options=cdf.columns)
            st.plotly_chart(plot_distribution(cdf, dist_col), use_container_width=True)
        with col2:
            numeric_cols = cdf.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                x_c = st.selectbox("X-Axis Feature", options=cdf.columns, key="eda_x")
                
                # Default Y to a different column than X if available
                default_y_idx = 1 if (len(numeric_cols) > 1 and numeric_cols[0] == x_c) else 0
                y_c = st.selectbox("Y-Axis Feature", options=numeric_cols, index=default_y_idx, key="eda_y")
                
                st.plotly_chart(plot_scatter(cdf, x_c, y_c), use_container_width=True)

# --- TAB 3 ---
with tab3:
    if st.session_state.cleaned_df is None:
        st.warning("Please clean your dataset in Tab 1 first.")
    else:
        cdf = st.session_state.cleaned_df
        target_col = st.selectbox("Select Target Variable (Y)", options=cdf.columns)
        default_task = detect_task_type(cdf, target_col)
        task_type = st.radio("Task Type", ["Classification", "Regression"], index=0 if default_task == "Classification" else 1)
        test_size = st.slider("Test Set Split Ratio (%)", 10, 40, 20) / 100.0

        model_opts = ["Logistic Regression", "Decision Tree Classifier", "Random Forest Classifier"] if task_type == "Classification" else ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor"]
        model_name = st.selectbox("Algorithm", model_opts)
        
        available_features = [c for c in cdf.columns if c != target_col]
        selected_features = st.multiselect("Select Predictor Features (X)", options=available_features, default=available_features)

        if st.button("🚀 Train Model", type="primary"):
            res = build_and_train_pipeline(cdf, target_col, selected_features, task_type, model_name, test_size)
            st.session_state.model_results = res
            st.success("Model trained! Check Tab 4 for results.")

# --- TAB 4 ---
with tab4:
    if st.session_state.model_results is None:
        st.warning("Train a model in Tab 3 first.")
    else:
        res = st.session_state.model_results
        col1, col2 = st.columns(2)

        if res["task"] == "Classification":
            metrics = calculate_classification_metrics(res["y_test"], res["y_pred"])
            st.json(metrics)
            with col1:
                st.plotly_chart(plot_confusion_matrix(res["y_test"], res["y_pred"]), use_container_width=True)
        else:
            metrics = calculate_regression_metrics(res["y_test"], res["y_pred"])
            st.json(metrics)
            with col1:
                st.plotly_chart(plot_actual_vs_predicted(res["y_test"], res["y_pred"]), use_container_width=True)

        with col2:
            fi_fig = plot_feature_importance(res["pipeline"], res["feature_names"])
            if fi_fig:
                st.plotly_chart(fi_fig, use_container_width=True)
