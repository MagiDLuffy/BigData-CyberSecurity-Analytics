"""
Module 6: Cyber Security Real-Time Dashboard
----------------------------------------------
Streamlit dashboard that:
  - Loads the trained sklearn RandomForest model (from Module 5) at startup.
  - Reads live_logs.csv (grown by Module 1) every 2 seconds.
  - Adds ML predictions + confidence % to every row.
  - Shows 6 Plotly charts (dark theme) and key metrics.

Run Module 1 in a separate terminal first, then:
    streamlit run modules/module6_dashboard/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import time

# ── Paths ─────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOG_FILE     = os.path.join(PROJECT_ROOT, "logs",   "live_logs.csv")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models")

# All 8 categorical columns used during training
CATEGORICAL_COLS = [
    "Protocol", "Packet Type", "Traffic Type", "Severity Level",
    "Attack Signature", "Action Taken", "Network Segment", "Log Source",
]
NUMERIC_COLS = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]

PLOTLY_THEME = "plotly_dark"


# ── Feature engineering (must match ml_attack_detection.py exactly) ──
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sparse_cols = [
        "Malware Indicators", "Alerts/Warnings",
        "Firewall Logs", "IDS/IPS Alerts", "Proxy Information",
    ]
    for col in sparse_cols:
        if col in df.columns:
            df[col + "_present"] = df[col].notna().astype(np.int8)
        else:
            df[col + "_present"] = np.int8(0)

    df["src_port_wellknown"]  = (df["Source Port"] < 1024).astype(np.int8)
    df["dst_port_wellknown"]  = (df["Destination Port"] < 1024).astype(np.int8)
    df["dst_port_registered"] = (
        (df["Destination Port"] >= 1024) & (df["Destination Port"] < 49152)
    ).astype(np.int8)
    df["dst_port_dynamic"]    = (df["Destination Port"] >= 49152).astype(np.int8)
    df["port_diff"]           = np.abs(df["Source Port"] - df["Destination Port"])
    df["port_diff_bin"]       = pd.cut(
        df["port_diff"], bins=[0, 1000, 10000, 30000, 65535], labels=[0, 1, 2, 3]
    ).astype(float)

    df["anomaly_high"] = (df["Anomaly Scores"] > 70).astype(np.int8)
    df["anomaly_low"]  = (df["Anomaly Scores"] < 30).astype(np.int8)
    df["anomaly_bin"]  = pd.cut(df["Anomaly Scores"], bins=5, labels=False).astype(float)

    df["pkt_large"] = (df["Packet Length"] > 900).astype(np.int8)
    df["pkt_small"] = (df["Packet Length"] < 400).astype(np.int8)
    df["pkt_bin"]   = pd.cut(df["Packet Length"], bins=5, labels=False).astype(float)

    ts = pd.to_datetime(df.get("Timestamp", pd.Series(dtype=str)), errors="coerce")
    df["hour"]      = ts.dt.hour.fillna(12).astype(np.int8)
    df["dayofweek"] = ts.dt.dayofweek.fillna(0).astype(np.int8)
    df["month"]     = ts.dt.month.fillna(1).astype(np.int8)

    for col_name, prefix in [
        ("Source IP Address", "src"), ("Destination IP Address", "dst")
    ]:
        if col_name in df.columns:
            parts = df[col_name].str.split(".", expand=True)
            df[f"{prefix}_ip_a"] = pd.to_numeric(parts[0], errors="coerce").fillna(0).astype(np.int16)
            df[f"{prefix}_ip_b"] = pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(np.int16)
        else:
            df[f"{prefix}_ip_a"] = np.int16(0)
            df[f"{prefix}_ip_b"] = np.int16(0)

    df["anomaly_x_pkt"] = df["Anomaly Scores"] * df["Packet Length"] / 1000.0
    df["port_ratio"]    = df["Source Port"] / (df["Destination Port"] + 1)
    return df


# ── Model loading (cached – runs once per session) ────────────────
@st.cache_resource
def load_models():
    model_path   = os.path.join(MODELS_DIR, "rf_attack_model.joblib")
    label_path   = os.path.join(MODELS_DIR, "label_encoder.joblib")
    feature_path = os.path.join(MODELS_DIR, "feature_encoders.joblib")
    feat_cols_path = os.path.join(MODELS_DIR, "feature_columns.joblib")

    if not all(os.path.exists(p) for p in [model_path, label_path, feature_path]):
        return None, None, None, None

    rf           = joblib.load(model_path)
    label_enc    = joblib.load(label_path)
    feat_enc     = joblib.load(feature_path)
    feature_cols = joblib.load(feat_cols_path) if os.path.exists(feat_cols_path) else None
    return rf, label_enc, feat_enc, feature_cols


def load_data() -> pd.DataFrame:
    if os.path.exists(LOG_FILE):
        try:
            return pd.read_csv(LOG_FILE)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def add_predictions(df: pd.DataFrame, rf, label_enc, feat_enc, feature_cols) -> pd.DataFrame:
    """Run inference and append Predicted_Attack + Confidence_Pct columns."""
    if rf is None or df.empty:
        return df

    try:
        dfc = df.copy()

        # 1. Numeric base columns
        for col in NUMERIC_COLS:
            dfc[col] = pd.to_numeric(dfc[col], errors="coerce").fillna(0)

        # 2. Fill categoricals with Unknown before engineering
        for col in CATEGORICAL_COLS:
            if col in dfc.columns:
                dfc[col] = dfc[col].fillna("Unknown").astype(str)
            else:
                dfc[col] = "Unknown"

        # 3. Apply the same feature engineering as training
        dfc = engineer_features(dfc)

        # 4. Encode all 8 categorical columns
        for col in CATEGORICAL_COLS:
            if col in feat_enc:
                le = feat_enc[col]
                known = set(le.classes_)
                dfc[col] = dfc[col].apply(lambda v: v if v in known else le.classes_[0])
                dfc[col + "_enc"] = le.transform(dfc[col])
            else:
                dfc[col + "_enc"] = 0

        # 5. Build feature matrix using saved column list (exact training order)
        cols_to_use = feature_cols if feature_cols is not None else (
            NUMERIC_COLS + [c + "_enc" for c in CATEGORICAL_COLS]
        )
        # Fill any missing engineered cols with 0
        for c in cols_to_use:
            if c not in dfc.columns:
                dfc[c] = 0.0
        X = dfc[cols_to_use].astype(float)

        proba = rf.predict_proba(X)
        preds = rf.predict(X)

        dfc["Predicted_Attack"] = label_enc.inverse_transform(preds)
        dfc["Confidence_Pct"]   = (proba.max(axis=1) * 100).round(1)
        return dfc

    except Exception as e:
        df["Predicted_Attack"] = f"Error: {e}"
        df["Confidence_Pct"]   = 0.0
        return df


# ── Dashboard layout ──────────────────────────────────────────────
def run_dashboard():
    st.set_page_config(
        page_title="CyberSecurity Analytics Dashboard",
        page_icon="🛡️",
        layout="wide",
    )

    # Custom CSS for dark premium feel
    st.markdown(
        """
        <style>
        body { background-color: #0e1117; }
        .metric-card { background: #1e2130; border-radius: 10px; padding: 12px; }
        .block-container { padding-top: 1rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🛡️ CyberSecurity Attack Detection — Live Dashboard")
    st.caption("Auto-refreshes every 5 seconds. Run Module 1 to start the log stream.")

    rf, label_enc, feat_enc, feature_cols = load_models()

    model_loaded = rf is not None
    if model_loaded:
        n_feats = len(feature_cols) if feature_cols else "?"
        st.success(f"✅ ML model loaded ({n_feats} features) — live predictions active", icon="🤖")
    else:
        st.warning(
            "⚠️ Model not found. Run `py -3 modules/module5_ml/ml_attack_detection.py` first. "
            "Charts will still show without predictions.",
            icon="⚠️",
        )

    # Placeholders
    metrics_ph = st.empty()
    charts1_ph = st.empty()
    charts2_ph = st.empty()
    charts3_ph = st.empty()
    table_ph   = st.empty()

    while True:
        raw_df = load_data()

        if raw_df.empty:
            st.info("⏳ Waiting for log data… run Module 1 first.")
        else:
            df = add_predictions(raw_df, rf, label_enc, feat_enc, feature_cols)

            total_logs      = len(df)
            attack_types    = df["Attack Type"].nunique() if "Attack Type" in df.columns else 0
            high_severity   = int((df["Severity Level"] == "High").sum()) if "Severity Level" in df.columns else 0
            avg_anomaly     = round(df["Anomaly Scores"].mean(), 3) if "Anomaly Scores" in df.columns else 0

            # ── Metrics row ───────────────────────────────────────
            with metrics_ph.container():
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("📋 Total Logs",          f"{total_logs:,}")
                c2.metric("🔣 Unique Attack Types",  attack_types)
                c3.metric("🚨 High Severity",        f"{high_severity:,}")
                c4.metric("📈 Avg Anomaly Score",    avg_anomaly)

            # ── Row 1: Attack distribution + Protocol ─────────────
            with charts1_ph.container():
                col1, col2 = st.columns(2)

                if "Attack Type" in df.columns:
                    fig_atk = px.pie(
                        df, names="Attack Type",
                        title="Attack Type Distribution",
                        template=PLOTLY_THEME,
                        hole=0.35,
                    )
                    col1.plotly_chart(fig_atk, use_container_width=True)

                if "Protocol" in df.columns:
                    proto_counts = df["Protocol"].value_counts().reset_index()
                    proto_counts.columns = ["Protocol", "count"]
                    fig_proto = px.bar(
                        proto_counts, x="Protocol", y="count",
                        title="Protocol Distribution",
                        template=PLOTLY_THEME,
                        color="count",
                        color_continuous_scale="Blues",
                    )
                    col2.plotly_chart(fig_proto, use_container_width=True)

            # ── Row 2: Severity bar + Traffic Type pie ────────────
            with charts2_ph.container():
                col1, col2 = st.columns(2)

                if "Severity Level" in df.columns:
                    sev_counts = df["Severity Level"].value_counts().reset_index()
                    sev_counts.columns = ["Severity Level", "count"]
                    color_map  = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"}
                    fig_sev = px.bar(
                        sev_counts, x="Severity Level", y="count",
                        title="Severity Level Breakdown",
                        template=PLOTLY_THEME,
                        color="Severity Level",
                        color_discrete_map=color_map,
                    )
                    col1.plotly_chart(fig_sev, use_container_width=True)

                if "Traffic Type" in df.columns:
                    fig_traffic = px.pie(
                        df, names="Traffic Type",
                        title="Traffic Type Distribution",
                        template=PLOTLY_THEME,
                        hole=0.35,
                    )
                    col2.plotly_chart(fig_traffic, use_container_width=True)

            # ── Row 3: Anomaly Score histogram + Top Source IPs ───
            with charts3_ph.container():
                col1, col2 = st.columns(2)

                if "Anomaly Scores" in df.columns:
                    fig_hist = px.histogram(
                        df, x="Anomaly Scores",
                        nbins=40,
                        title="Anomaly Score Distribution",
                        template=PLOTLY_THEME,
                        color_discrete_sequence=["#6366f1"],
                    )
                    col1.plotly_chart(fig_hist, use_container_width=True)

                if "Source IP Address" in df.columns:
                    top_ips = (
                        df["Source IP Address"]
                        .value_counts()
                        .head(10)
                        .reset_index()
                    )
                    top_ips.columns = ["Source IP", "event_count"]
                    fig_ips = px.bar(
                        top_ips, x="event_count", y="Source IP",
                        orientation="h",
                        title="Top 10 Source IPs by Event Count",
                        template=PLOTLY_THEME,
                        color="event_count",
                        color_continuous_scale="Reds",
                    )
                    fig_ips.update_layout(yaxis=dict(autorange="reversed"))
                    col2.plotly_chart(fig_ips, use_container_width=True)

            # ── Recent Logs Table (with predictions if available) ─
            with table_ph.container():
                st.subheader("🗒️ Recent Activity Logs (last 15 rows)")
                display_cols = [
                    "Emit_Timestamp", "Source IP Address", "Attack Type",
                    "Severity Level", "Protocol", "Anomaly Scores",
                ]
                if model_loaded and "Predicted_Attack" in df.columns:
                    display_cols += ["Predicted_Attack", "Confidence_Pct"]

                available = [c for c in display_cols if c in df.columns]
                recent    = df.tail(15)[available]

                # Color-highlight Predicted_Attack column
                if "Predicted_Attack" in recent.columns:
                    st.dataframe(recent, use_container_width=True, hide_index=True)
                else:
                    st.dataframe(recent, use_container_width=True, hide_index=True)

        time.sleep(5)
        st.rerun()


if __name__ == "__main__":
    run_dashboard()
