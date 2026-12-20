import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Student Digital Habits & Productivity Analysis",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_model.pkl"
COMPARISON_PATH = OUTPUT_DIR / "model_comparison.csv"
FEATURES_PATH = OUTPUT_DIR / "necessary_features.csv"
METADATA_PATH = OUTPUT_DIR / "model_metadata.json"

REQUIRED_FILES = [DATA_PATH, MODEL_PATH, COMPARISON_PATH, FEATURES_PATH, METADATA_PATH]
missing_files = [str(p.relative_to(BASE_DIR)) for p in REQUIRED_FILES if not p.exists()]
if missing_files:
    st.error("Missing files:\n- " + "\n- ".join(missing_files))
    st.stop()


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    comparison_df = pd.read_csv(COMPARISON_PATH)
    features_df = pd.read_csv(FEATURES_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return df, comparison_df, features_df, metadata


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def format_label(name: str) -> str:
    return name.replace("_", " ").title()


def build_input_widget(col: str, df: pd.DataFrame, metadata: dict, key_prefix: str = "input"):
    label = format_label(col)
    if col in metadata["numeric_cols"]:
        series = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        min_val = float(np.min(series))
        max_val = float(np.max(series))
        med_val = float(np.median(series))
        is_int = bool(np.all(np.isclose(series % 1, 0)))

        if min_val == max_val:
            st.number_input(label, value=med_val, disabled=True, key=f"{key_prefix}_{col}")
            return med_val

        if is_int:
            return st.slider(
                label,
                min_value=int(round(min_val)),
                max_value=int(round(max_val)),
                value=int(round(med_val)),
                step=1,
                key=f"{key_prefix}_{col}",
            )
        step = 0.5 if (max_val - min_val) > 20 else 0.1
        return st.slider(
            label,
            min_value=round(min_val, 1),
            max_value=round(max_val, 1),
            value=round(med_val, 1),
            step=step,
            key=f"{key_prefix}_{col}",
        )

    options = metadata["categorical_options"].get(
        col, sorted(df[col].dropna().astype(str).unique().tolist())
    )
    mode_series = df[col].dropna().astype(str).mode()
    default_val = mode_series.iloc[0] if not mode_series.empty else options[0]
    default_idx = options.index(default_val) if default_val in options else 0
    return st.selectbox(label, options=options, index=default_idx, key=f"{key_prefix}_{col}")


def generate_tips(inputs: dict) -> list[str]:
    tips = []
    if inputs.get("study_hours_per_day", 4) < 4.0:
        tips.append("Increase focused daily study time gradually (aim for 4+ distraction-free hours).")
    if inputs.get("social_media_hours", 0) > 2.5:
        tips.append("Reduce daily social media scrolling below 2.5 hours, especially before study blocks.")
    if inputs.get("netflix_hours", 0) > 2.0:
        tips.append("Limit streaming/entertainment hours under 2 hours per day to protect revision time.")
    if inputs.get("sleep_hours", 7) < 7.0:
        tips.append("Target 7 to 8 hours of sleep per night to improve concentration and retention.")
    if inputs.get("exercise_frequency", 3) < 3:
        tips.append("Add light physical activity at least 3 days a week to boost focus.")
    if inputs.get("mental_health_rating", 6) < 6:
        tips.append("Prioritize stress management, short walks, and balanced breaks.")
    if inputs.get("attendance_percentage", 85) < 85:
        tips.append("Keeping class attendance above 85% helps maintain steady coursework progress.")
    return tips


df, comparison_df, features_df, metadata = load_data()
model = load_model()

target_col = metadata["target_col"]
feature_cols = metadata["feature_cols"]
numeric_cols = metadata["numeric_cols"]
categorical_cols = metadata["categorical_cols"]
best_model_name = metadata["best_model_name"]

is_necessary_mask = features_df["Necessary_Feature"].astype(str).str.lower() == "true"
necessary_features = features_df.loc[is_necessary_mask, "Feature"].tolist()
optional_features = [c for c in feature_cols if c not in necessary_features]

best_row = comparison_df.iloc[0]
avg_score = float(df[target_col].mean())

st.title("Student Digital Habits & Study Productivity Analysis")
st.caption("Interactive Plotly ML dashboard")

tab_overview, tab_models, tab_features, tab_predict = st.tabs(
    ["Overview & EDA", "Model Comparison", "Necessary Features", "Live Score Predictor"]
)

with tab_overview:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{len(df):,}")
    k2.metric("Average Exam Score", f"{avg_score:.2f}")
    k3.metric("Best ML Model", best_model_name)
    k4.metric("Best R2 Score", f"{float(best_row['R2_Score']):.4f}")

    selected_feature = st.selectbox(
        "Compare a numeric habit with Exam Score",
        options=numeric_cols,
        format_func=format_label,
    )

    x_vals = pd.to_numeric(df[selected_feature], errors="coerce")
    y_vals = pd.to_numeric(df[target_col], errors="coerce")
    valid = x_vals.notna() & y_vals.notna()
    plot_df = pd.DataFrame({selected_feature: x_vals[valid], target_col: y_vals[valid]})

    fig_scatter = px.scatter(
        plot_df,
        x=selected_feature,
        y=target_col,
        opacity=0.65,
        title=f"{format_label(selected_feature)} vs Exam Score",
    )
    if len(plot_df) > 1 and plot_df[selected_feature].nunique() > 1:
        slope, intercept = np.polyfit(plot_df[selected_feature], plot_df[target_col], 1)
        x_line = np.linspace(plot_df[selected_feature].min(), plot_df[selected_feature].max(), 100)
        fig_scatter.add_trace(
            go.Scatter(x=x_line, y=slope * x_line + intercept, mode="lines", name="Trend Line")
        )
    st.plotly_chart(fig_scatter, use_container_width=True)

    eda_c1, eda_c2 = st.columns(2)
    with eda_c1:
        fig_hist = px.histogram(df, x=target_col, nbins=25, title="Distribution of Exam Score")
        st.plotly_chart(fig_hist, use_container_width=True)

    with eda_c2:
        corr_num_cols = [c for c in numeric_cols if c != target_col] + [target_col]
        corr_series = df[corr_num_cols].corr()[target_col].drop(labels=[target_col]).sort_values()
        fig_corr = px.bar(
            x=corr_series.values,
            y=[format_label(c) for c in corr_series.index],
            orientation="h",
            title="Correlation with Exam Score",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    corr_num_cols = [c for c in numeric_cols if c != target_col] + [target_col]
    corr_matrix = df[corr_num_cols].corr().round(2)
    fig_heat = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Interactive Correlation Heatmap",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with tab_models:
    st.dataframe(comparison_df, hide_index=True)
    fig_models = px.bar(comparison_df, x="R2_Score", y="Model", orientation="h", title="Model R2 Comparison")
    st.plotly_chart(fig_models, use_container_width=True)

    X_eval = df[feature_cols].copy()
    for col in categorical_cols:
        X_eval[col] = X_eval[col].astype(str)
    y_eval = df[target_col].to_numpy(dtype=float)
    y_eval_pred = np.clip(model.predict(X_eval), 0.0, 100.0)
    pred_df = pd.DataFrame({"Actual": y_eval, "Predicted": y_eval_pred})
    fig_actual = px.scatter(pred_df, x="Actual", y="Predicted", opacity=0.6, title="Actual vs Predicted")
    st.plotly_chart(fig_actual, use_container_width=True)

with tab_features:
    st.dataframe(features_df, hide_index=True)
    feat_plot = features_df.copy()
    feat_plot["Label"] = feat_plot["Feature"].apply(format_label)
    fig_feat = px.bar(
        feat_plot.sort_values("Importance_Pct", ascending=True),
        x="Importance_Pct",
        y="Label",
        orientation="h",
        title="Feature Importance (%)",
    )
    st.plotly_chart(fig_feat, use_container_width=True)

with tab_predict:
    user_inputs = {}
    with st.form("prediction_form"):
        primary_cols = st.columns(2)
        for idx, col in enumerate(necessary_features):
            with primary_cols[idx % 2]:
                user_inputs[col] = build_input_widget(col, df, metadata, key_prefix="primary")

        if optional_features:
            with st.expander("Additional Profile Inputs"):
                opt_cols = st.columns(2)
                for idx, col in enumerate(optional_features):
                    with opt_cols[idx % 2]:
                        user_inputs[col] = build_input_widget(col, df, metadata, key_prefix="opt")

        submitted = st.form_submit_button("Predict Exam Score", type="primary")

    if submitted:
        input_row = {col: user_inputs[col] for col in feature_cols}
        input_df = pd.DataFrame([input_row])
        for col in categorical_cols:
            input_df[col] = input_df[col].astype(str)

        raw_pred = float(model.predict(input_df)[0])
        predicted_score = float(np.clip(raw_pred, 0.0, 100.0))
        st.metric("Predicted Exam Score", f"{predicted_score:.2f} / 100")

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=predicted_score,
                title={"text": "Predicted Exam Score"},
                gauge={"axis": {"range": [0, 100]}},
            )
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        tips = generate_tips(user_inputs)
        if tips:
            for tip in tips:
                st.write(f"- {tip}")
