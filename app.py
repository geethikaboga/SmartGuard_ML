"""
app.py
======
MODULE 5 - STREAMLIT DASHBOARD (MAIN APPLICATION)

Integrates:
  - train_model.py      (Random Forest Classifier & baseline reference)
  - data_simulator.py   (Simulated production batches + CSV upload)
  - drift_detection.py  (KS Test, PSI, Chi-Square & severity classification)
  - performance.py      (Baseline vs Current Batch performance comparison)
  - recommendations.py  (Rule-based human-in-the-loop retraining advisor)
  - database.py         (SQLite monitoring history persistence)
"""

from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_simulator import SCENARIOS, simulate_production_batch
from database import clear_history, get_history, save_run
from drift_detection import detect_drift
from performance import evaluate_model_performance
from recommendations import DEFAULT_PERF_DROP_THRESHOLD, generate_recommendation
from train_model import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COL,
    load_artifacts,
    train_and_save_model,
)

st.set_page_config(
    page_title="SmartGuard ML | Drift & Model Monitoring",
    page_icon="🛡️",
    layout="wide",
)

# Load model, baseline data, and metadata
model, baseline_df, metadata = load_artifacts()

# Initialize session state for the active monitoring run
if "active_batch" not in st.session_state:
    initial_df = simulate_production_batch(SCENARIOS[0], n_samples=600, include_labels=True, seed=101)
    st.session_state.active_batch = initial_df
    st.session_state.batch_source = SCENARIOS[0]
    st.session_state.batch_id = f"BATCH-{datetime.now().strftime('%H%M%S')}"
    st.session_state.saved_current = False

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.title("🛡️ SmartGuard ML")
st.sidebar.caption("Model Monitoring & Drift Detection")

st.sidebar.markdown("### Model Info")
st.sidebar.info(
    f"**Model:** Random Forest Classifier\n\n"
    f"**Version:** `{metadata['version']}`\n\n"
    f"**Trained:** `{metadata['trained_at']}`\n\n"
    f"**Baseline Acc / F1:** `{metadata['baseline_metrics']['accuracy']:.3f}` / `{metadata['baseline_metrics']['f1']:.3f}`"
)

st.sidebar.markdown("### 1. Incoming Batch Source")
source_mode = st.sidebar.radio("Choose input source:", ["Simulate Production Batch", "Upload CSV File"])

if source_mode == "Simulate Production Batch":
    selected_scenario = st.sidebar.selectbox("Select Scenario:", SCENARIOS)
    n_samples = st.sidebar.slider("Batch Size (rows):", min_value=200, max_value=2000, value=600, step=100)
    include_labels = st.sidebar.checkbox("Include Ground-Truth Labels (`default`)", value=True)

    if st.sidebar.button("Generate & Analyze Batch", type="primary", use_container_width=True):
        new_df = simulate_production_batch(
            scenario=selected_scenario,
            n_samples=n_samples,
            include_labels=include_labels,
        )
        st.session_state.active_batch = new_df
        st.session_state.batch_source = selected_scenario
        st.session_state.batch_id = f"BATCH-{datetime.now().strftime('%H%M%S')}"
        st.session_state.saved_current = False
else:
    uploaded_file = st.sidebar.file_uploader("Upload Production Batch (.csv)", type=["csv"])
    st.sidebar.caption(f"Required columns: {', '.join(ALL_FEATURES)} (optional: `{TARGET_COL}`)")
    if uploaded_file is not None:
        up_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in ALL_FEATURES if c not in up_df.columns]
        if missing_cols:
            st.sidebar.error(f"Missing required feature columns: {missing_cols}")
        else:
            if st.sidebar.button("Analyze Uploaded CSV", type="primary", use_container_width=True):
                st.session_state.active_batch = up_df
                st.session_state.batch_source = f"CSV: {uploaded_file.name}"
                st.session_state.batch_id = f"CSV-{datetime.now().strftime('%H%M%S')}"
                st.session_state.saved_current = False

st.sidebar.markdown("### 2. Detection Thresholds")
alpha = st.sidebar.slider("Statistical Test Alpha (p-value)", 0.01, 0.10, 0.05, 0.01)
perf_drop_thresh = st.sidebar.slider(
    "Max Allowable Performance Drop",
    min_value=0.01,
    max_value=0.15,
    value=DEFAULT_PERF_DROP_THRESHOLD,
    step=0.01,
)

# ---------------- RUN PIPELINE ON ACTIVE BATCH ----------------
current_df = st.session_state.active_batch
drift_summary, feature_df = detect_drift(
    reference_df=baseline_df,
    current_df=current_df,
    numerical_features=NUMERICAL_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
    alpha=alpha,
)
perf_result = evaluate_model_performance(
    model=model,
    batch_df=current_df,
    baseline_metrics=metadata["baseline_metrics"],
)
recommendation = generate_recommendation(
    drift_summary=drift_summary,
    perf_result=perf_result,
    perf_drop_threshold=perf_drop_thresh,
)

# Persist each newly analyzed batch once to SQLite
if not st.session_state.saved_current:
    save_run(
        batch_id=st.session_state.batch_id,
        batch_source=st.session_state.batch_source,
        model_version=metadata["version"],
        drift_summary=drift_summary,
        perf_result=perf_result,
        recommendation=recommendation,
    )
    st.session_state.saved_current = True

# ---------------- MAIN HEADER & KPI ROW ----------------
st.title("🛡️ SmartGuard ML — Model Monitoring & Drift Detection")
st.caption(f"Active Batch: **{st.session_state.batch_id}** | Source: **{st.session_state.batch_source}** | Rows: **{drift_summary['n_rows']}**")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Overall Drift Severity", drift_summary["overall_severity"])
k2.metric("Drifted Features", f"{drift_summary['n_drifted']} / {drift_summary['n_checked']}")
k3.metric("Max PSI / Avg PSI", f"{drift_summary['max_psi']:.3f} / {drift_summary['avg_psi']:.3f}")

if perf_result["labels_available"]:
    curr_acc = perf_result["metrics"]["accuracy"]
    acc_delta = curr_acc - metadata["baseline_metrics"]["accuracy"]
    k4.metric("Batch Accuracy", f"{curr_acc:.3f}", delta=f"{acc_delta:+.3f}")
else:
    k4.metric("Batch Accuracy", "No Labels")

k5.metric("System Recommendation", recommendation["action"])

# ---------------- RECOMMENDATION BANNER ----------------
st.markdown("---")
level = recommendation["level"]
banner_text = f"**Decision: {recommendation['action']}**\n\n" + "\n".join(
    [f"- {r}" for r in recommendation["reasons"]]
)
if level == "high":
    st.error(banner_text, icon="🚨")
elif level == "medium":
    st.warning(banner_text, icon="⚠️")
else:
    st.success(banner_text, icon="✅")

# ---------------- TABS ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Drift Detection & Explanations",
    "🎯 Model Performance Comparison",
    "🧠 Retraining & Governance",
    "🗄️ Monitoring History (SQLite)",
])

# === TAB 1: DRIFT DETECTION ===
with tab1:
    st.subheader("Feature-Level Drift Summary")

    col_chart, col_table = st.columns([1.1, 1.3])
    with col_chart:
        fig_psi = px.bar(
            feature_df.sort_values("psi", ascending=True),
            x="psi",
            y="feature",
            color="severity",
            orientation="h",
            title="Population Stability Index (PSI) by Feature",
            color_discrete_map={"High": "#EF553B", "Medium": "#FFA15A", "Low": "#00CC96"},
            text="psi",
        )
        fig_psi.add_vline(x=0.10, line_dash="dash", line_color="orange", annotation_text="Moderate (0.10)")
        fig_psi.add_vline(x=0.25, line_dash="dash", line_color="red", annotation_text="High (0.25)")
        fig_psi.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_psi, use_container_width=True)

    with col_table:
        display_cols = ["feature", "type", "test_used", "statistic", "p_value", "psi", "severity", "drifted"]
        st.dataframe(feature_df[display_cols], use_container_width=True, height=420)

    st.subheader("Feature-Wise Drift Explanations")
    for _, row in feature_df.iterrows():
        badge = "🔴" if row["severity"] == "High" else ("🟠" if row["severity"] == "Medium" else "🟢")
        st.markdown(f"{badge} **{row['feature']}** (`{row['severity']}`): {row['explanation']}")

    st.markdown("---")
    st.subheader("Interactive Feature Distribution Inspector")
    inspect_col = st.selectbox("Select a feature to compare Baseline vs. Current Batch:", ALL_FEATURES)

    if inspect_col in NUMERICAL_FEATURES:
        comp_df = pd.DataFrame({
            "Value": pd.concat([baseline_df[inspect_col], current_df[inspect_col]], ignore_index=True),
            "Dataset": ["Baseline (Train)"] * len(baseline_df) + ["Current Batch"] * len(current_df),
        })
        fig_dist = px.histogram(
            comp_df,
            x="Value",
            color="Dataset",
            barmode="overlay",
            histnorm="probability density",
            nbins=30,
            title=f"Distribution Shift: {inspect_col}",
            color_discrete_map={"Baseline (Train)": "#636EFA", "Current Batch": "#EF553B"},
        )
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        ref_cat = baseline_df[inspect_col].value_counts(normalize=True).reset_index()
        ref_cat.columns = [inspect_col, "Proportion"]
        ref_cat["Dataset"] = "Baseline (Train)"

        cur_cat = current_df[inspect_col].value_counts(normalize=True).reset_index()
        cur_cat.columns = [inspect_col, "Proportion"]
        cur_cat["Dataset"] = "Current Batch"

        cat_comp = pd.concat([ref_cat, cur_cat], ignore_index=True)
        fig_cat = px.bar(
            cat_comp,
            x=inspect_col,
            y="Proportion",
            color="Dataset",
            barmode="group",
            title=f"Category Proportion Shift: {inspect_col}",
            color_discrete_map={"Baseline (Train)": "#636EFA", "Current Batch": "#EF553B"},
        )
        st.plotly_chart(fig_cat, use_container_width=True)

# === TAB 2: MODEL PERFORMANCE ===
with tab2:
    st.subheader("Baseline vs. Current Batch Model Performance")

    if not perf_result["labels_available"]:
        st.info(
            "Ground-truth labels (`default`) are not present in this batch. "
            "Prediction distribution is shown below, while accuracy/F1 evaluation awaits label arrival."
        )
        pred_counts = pd.Series(perf_result["predictions"]).map({0: "No Default (0)", 1: "Default (1)"}).value_counts().reset_index()
        pred_counts.columns = ["Predicted Class", "Count"]
        fig_pred = px.bar(pred_counts, x="Predicted Class", y="Count", title="Predicted Class Breakdown (Unlabeled Batch)")
        st.plotly_chart(fig_pred, use_container_width=True)
    else:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            comp_df = perf_result["comparison_df"]
            melted = comp_df.melt(id_vars="Metric", value_vars=["Baseline", "Current Batch"], var_name="Split", value_name="Score")
            fig_perf = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Split",
                barmode="group",
                range_y=[0, 1.05],
                title="Metric Comparison: Baseline vs. Production Batch",
                color_discrete_map={"Baseline": "#636EFA", "Current Batch": "#00CC96"},
            )
            st.plotly_chart(fig_perf, use_container_width=True)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        with c2:
            cm = perf_result["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Pred: 0 (No Default)", "Pred: 1 (Default)"],
                    y=["Actual: 0 (No Default)", "Actual: 1 (Default)"],
                    text=cm,
                    texttemplate="%{text}",
                    colorscale="Blues",
                )
            )
            fig_cm.update_layout(title="Current Batch Confusion Matrix", height=380)
            st.plotly_chart(fig_cm, use_container_width=True)

# === TAB 3: RETRAINING & GOVERNANCE ===
with tab3:
    st.subheader("Smart Retraining Decision Engine")
    st.info(f"**Core Principle:** {recommendation['note']}")

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.markdown("#### Why this decision was made")
        for reason in recommendation["reasons"]:
            st.markdown(f"- {reason}")

    with col_r2:
        st.markdown("#### Recommended Next Steps")
        for step in recommendation["next_steps"]:
            st.markdown(f"- {step}")

    st.markdown("---")
    st.subheader("Human-in-the-Loop Model Retraining")
    st.write(
        "SmartGuard ML never retrains automatically. Review the drift and performance evidence above, "
        "then approve retraining below if new labeled data is available."
    )

    if perf_result["labels_available"]:
        if st.button("Approve & Retrain Model on Combined Baseline + Current Batch", type="primary"):
            combined_df = pd.concat([baseline_df, current_df[ALL_FEATURES + [TARGET_COL]]], ignore_index=True)
            new_meta = train_and_save_model(df=combined_df)
            st.session_state.saved_current = False
            st.success(
                f"Model retrained and promoted to **{new_meta['version']}**! "
                f"New Baseline Accuracy: `{new_meta['baseline_metrics']['accuracy']:.3f}`, "
                f"F1: `{new_meta['baseline_metrics']['f1']:.3f}`."
            )
            st.rerun()
    else:
        st.warning("Retraining requires ground-truth labels (`default`) in the active batch.")

# === TAB 4: MONITORING HISTORY ===
with tab4:
    st.subheader("Historical Monitoring Runs (`data/monitoring_history.db`)")
    history_df = get_history()

    if history_df.empty:
        st.info("No monitoring runs recorded yet.")
    else:
        if len(history_df) > 1:
            hist_sorted = history_df.sort_values("id", ascending=True)
            fig_trend = px.line(
                hist_sorted,
                x="batch_id",
                y=["avg_psi", "max_psi", "drift_share"],
                markers=True,
                title="Drift Metrics Across Monitoring Runs",
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        st.dataframe(history_df, use_container_width=True, hide_index=True)

        if st.button("Clear Monitoring History"):
            clear_history()
            st.rerun()