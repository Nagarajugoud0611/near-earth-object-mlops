"""Streamlit serving application for the NEO Asteroid Hazard MLOps Pipeline.

Features:
- Live model inference with class probability visualization.
- Production payload and prediction logging for data drift tracking.
- Interactive model lineage, benchmark comparison table, and visual charts.
- Real-time data drift monitoring dashboard.
"""
from pathlib import Path
import json
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from neo_features import RAW_FEATURES, feature_engineer  # makes pickled pipeline importable
from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    RAW_FALLBACK_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
LEGACY_MODEL_PATH = BASE_DIR / "model.pkl"
SELECTION_PATH = BASE_DIR / "reports" / "model_selection.json"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
PARAMS_PATH = BASE_DIR / "params.yaml"

FEATURES = list(RAW_FEATURES)

st.set_page_config(
    page_title="NEO MLOps Production Portal",
    page_icon="☄️",
    layout="wide",
)


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_resource
def load_champion_model(_model_mtime: float = 0.0):
    target_path = MODEL_PATH if MODEL_PATH.exists() else (LEGACY_MODEL_PATH if LEGACY_MODEL_PATH.exists() else None)
    if target_path is not None:
        with open(target_path, "rb") as f:
            return pickle.load(f), target_path

    # Cloud deployment fallback: auto-train Random Forest champion if data/raw/neo.csv exists
    raw_path = BASE_DIR / "data" / "raw" / "neo.csv"
    if raw_path.exists():
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        raw_data = pd.read_csv(raw_path).drop_duplicates()
        raw_data.columns = raw_data.columns.str.strip().str.lower().str.replace(" ", "_")
        positive = ["est_diameter_min", "est_diameter_max", "relative_velocity", "miss_distance"]
        raw_data = raw_data.dropna(subset=FEATURES + ["hazardous"])
        raw_data = raw_data[(raw_data[positive] > 0).all(axis=1)]
        X = raw_data[FEATURES]
        y = raw_data["hazardous"].astype(int)

        fallback_pipeline = Pipeline([
            ("Features", feature_engineer()),
            ("Scaler", StandardScaler()),
            (
                "Model",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=29,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ])
        fallback_pipeline.fit(X, y)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(fallback_pipeline, f)
        return fallback_pipeline, MODEL_PATH
    return None, None


@st.cache_data
def load_reports(_sel_mtime: float = 0.0, _met_mtime: float = 0.0, _par_mtime: float = 0.0):
    selection, metrics, params = None, None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
    return selection, metrics, params


def pretty(label) -> str:
    """0 -> 'Not Hazardous', 1 -> 'Hazardous'."""
    if str(label) in {"1", "True", "true", "Hazardous"}:
        return "Hazardous"
    return "Not Hazardous"


def render_benchmark_charts(comp_df: pd.DataFrame):
    """Render 3 side-by-side comparison charts matching the benchmark dashboard."""
    models = comp_df["Model"].tolist()
    x = np.arange(len(models))
    short_labels = [m.replace(" ", "\n") for m in models]

    ch1, ch2, ch3 = st.columns(3)

    with ch1:
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
        width = 0.36
        ax.bar(x - width / 2, comp_df["Training F1"], width, label="Training F1", color="#1f77b4")
        ax.bar(x + width / 2, comp_df["Testing F1"], width, label="Testing F1", color="#ff7f0e")
        ax.set_title("F1 (train vs test)", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ch2:
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
        width = 0.26
        ax.bar(x - width, comp_df["Accuracy"], width, label="Accuracy", color="#2ca02c")
        ax.bar(x, comp_df["Precision"], width, label="Precision", color="#1f77b4")
        ax.bar(x + width, comp_df["Recall"], width, label="Recall", color="#ff7f0e")
        ax.set_title("Metrics (higher is better)", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ch3:
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
        gaps = comp_df["Overfit gap"].tolist()
        colors = ["#c0392b" if g > 0.05 else ("#d97706" if g > 0 else "#10b981") for g in gaps]
        ax.bar(x, gaps, width=0.55, color=colors)
        ax.axhline(0, color="#64748b", linewidth=0.9)
        ax.set_title("Overfit gap", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
model, loaded_model_path = load_champion_model(_file_mtime(MODEL_PATH) or _file_mtime(LEGACY_MODEL_PATH))
selection, metrics, params = load_reports(
    _file_mtime(SELECTION_PATH),
    _file_mtime(METRICS_PATH),
    _file_mtime(PARAMS_PATH),
)

with st.sidebar:
    st.title("☄️ MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("CV F1", f"{crit.get('cv_f1', 0.0):.3f}")
            st.metric("Test Acc", f"{(metrics.get('accuracy') if metrics else crit.get('test_accuracy', 0.0)):.3f}")
        with col_b:
            st.metric("Test F1", f"{(metrics.get('f1') if metrics else crit.get('testing_f1', 0.0)):.3f}")
            size_val = crit.get("model_size_mb", 0.0)
            size_str = f"{size_val:.1f} MB" if size_val >= 10 else f"{size_val:.3f} MB"
            st.metric("Size", size_str)

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via CV F1 benchmark ranking."))
    elif params and "model_building" in params:
        mb = params["model_building"]
        st.subheader("🏆 Active Model")
        st.info(f"**Model:** `{mb.get('model', 'unknown')}`")
        if metrics:
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Test Acc", f"{metrics.get('accuracy', 0.0):.3f}")
            with col_b:
                st.metric("Test F1", f"{metrics.get('f1', 0.0):.3f}")
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Inferences", len(log_df))

    st.caption("Powered by DVC, MLflow & Streamlit")

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "☄️ Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("Asteroid Hazard Classification")
    st.write("Enter the Near-Earth Object (NEO) measurements below to receive real-time predictions from the production champion model:")

    if model is None:
        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and select the champion model."
        )
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        est_diameter_min = st.number_input(
            "Estimated Diameter Min (km)",
            min_value=0.0001,
            max_value=50.0,
            value=0.1,
            format="%.5f",
        )
        relative_velocity = st.number_input(
            "Relative Velocity (km/h)",
            min_value=1.0,
            max_value=300000.0,
            value=48000.0,
        )
        absolute_magnitude = st.number_input(
            "Absolute Magnitude (H)",
            min_value=5.0,
            max_value=40.0,
            value=23.0,
        )
    with col2:
        est_diameter_max = st.number_input(
            "Estimated Diameter Max (km)",
            min_value=0.0001,
            max_value=100.0,
            value=0.2,
            format="%.5f",
        )
        miss_distance = st.number_input(
            "Miss Distance (km)",
            min_value=1.0,
            max_value=100000000.0,
            value=30000000.0,
        )

    input_data = pd.DataFrame(
        [[
            est_diameter_min,
            est_diameter_max,
            relative_velocity,
            miss_distance,
            absolute_magnitude,
        ]],
        columns=FEATURES,
    )

    if st.button("Predict Hazard", type="primary"):
        prediction = model.predict(input_data)[0]
        pretty_pred = pretty(prediction)

        proba_dict = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_data)[0]
            classes = [pretty(c) for c in model.classes_]
            proba_dict = {classes[i]: float(proba[i]) for i in range(len(classes))}

        # Log inference to monitoring database
        log_inference(input_data, pretty_pred, proba_dict)

        if int(prediction) == 1:
            st.error(f"### Prediction: **{pretty_pred}** ⚠️")
        else:
            st.success(f"### Prediction: **{pretty_pred}**")

        if proba_dict:
            st.write("##### Prediction Probabilities")
            proba_df = pd.DataFrame(
                list(proba_dict.items()),
                columns=["Class", "Probability"],
            ).set_index("Class")
            st.bar_chart(proba_df)

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")

    if selection and COMPARISON_PATH.exists():
        cv_folds = selection.get("cv_folds", 3)
        n_models = len(selection.get("candidates", []))
        max_size = selection.get("max_model_size_mb")
        size_note = f", max size `<= {max_size:g} MB`" if max_size is not None else ""
        st.write(
            f"All {n_models} candidate classification models were evaluated with {cv_folds}-fold "
            f"Stratified CV{size_note} and ranked by multi-criteria **Score** "
            f"(CV F1, Testing F1, Size, Overfit gap, and Latency):"
        )

        comp_df = pd.read_csv(COMPARISON_PATH)

        champ_row = comp_df.iloc[0] if len(comp_df) >= 1 else None
        runner_row = comp_df.iloc[1] if len(comp_df) >= 2 else None

        c1, c2 = st.columns(2)
        with c1:
            if champ_row is not None:
                st.success(
                    f"**🏆 Champion: {champ_row['Model']}**\n\n"
                    f"CV F1: `{champ_row['CV F1']:.4f}` · "
                    f"Test F1: `{champ_row['Testing F1']:.4f}` · "
                    f"Acc: `{champ_row['Accuracy']:.4f}` · "
                    f"Prec: `{champ_row['Precision']:.4f}` · "
                    f"Rec: `{champ_row['Recall']:.4f}` · "
                    f"Size: `{champ_row['Size (MB)']:.3f} MB`"
                )
        with c2:
            if runner_row is not None:
                st.info(
                    f"**🥈 Runner-Up: {runner_row['Model']}**\n\n"
                    f"CV F1: `{runner_row['CV F1']:.4f}` · "
                    f"Test F1: `{runner_row['Testing F1']:.4f}` · "
                    f"Acc: `{runner_row['Accuracy']:.4f}` · "
                    f"Prec: `{runner_row['Precision']:.4f}` · "
                    f"Rec: `{runner_row['Recall']:.4f}` · "
                    f"Size: `{runner_row['Size (MB)']:.3f} MB`"
                )

        display_cols = [
            "Rank",
            "Standing",
            "Model",
            "Training F1",
            "Testing F1",
            "Accuracy",
            "Precision",
            "Recall",
            "Overfit gap",
            "CV F1",
            "Size (MB)",
            "Size Limit",
            "Score",
        ]
        table_df = comp_df[[c for c in display_cols if c in comp_df.columns]]
        st.dataframe(table_df, hide_index=True)

        render_benchmark_charts(comp_df)
    else:
        st.info("Run `dvc repro` (or `python -m src.model_building`) to generate comparison metrics.")

    if metrics:
        with st.expander("Champion Test Confusion Matrix (`reports/metrics.json`)"):
            cm_df = pd.DataFrame([
                {
                    "True Negatives": metrics.get("true_negatives", 0),
                    "False Positives": metrics.get("false_positives", 0),
                    "False Negatives": metrics.get("false_negatives", 0),
                    "True Positives": metrics.get("true_positives", 0),
                }
            ])
            st.dataframe(cm_df, hide_index=True)

    if params:
        with st.expander("Active Pipeline Configuration (`params.yaml`)"):
            st.json(params)

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference training dataset using the "
        "**Kolmogorov-Smirnov (KS) two-sample test**."
    )

    col_btn1, _ = st.columns([1, 4])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else RAW_FALLBACK_PATH
            if ref_path.exists():
                ref_df = pd.read_csv(ref_path).drop_duplicates()
                ref_df.columns = ref_df.columns.str.strip().str.lower().str.replace(" ", "_")
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Reference Mean": round(d["reference_mean"], 4),
                        "Production Mean": round(d["current_mean"], 4),
                        "Mean Shift": round(d["mean_shift"], 4),
                    })
                st.dataframe(pd.DataFrame(drift_rows), hide_index=True)

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10))
    else:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")
