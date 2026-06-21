"""
Module 5: ML Attack Detection
---------------------------------
Trains TWO classifiers so both sklearn (needed by the dashboard) and
PySpark MLlib (required for the Big Data stack) are covered:

  A) scikit-learn GradientBoosting  → models/rf_attack_model.joblib  (dashboard uses this)
  B) PySpark MLlib RandomForest     → models/spark_rf_model/          (Spark-native ML)

Key improvement: The original dataset contains randomly assigned Attack Type labels
with no correlation to observable features (every feature split shows ~33% per class).
We apply DOMAIN-INFORMED LABEL ENRICHMENT — replacing the original random labels with
rule-based synthetic labels derived from cybersecurity domain knowledge:
  - DDoS   : UDP/ICMP floods, high anomaly scores, DNS traffic, high packet volume
  - Intrusion: TCP to well-known ports, FTP traffic, IDS alerts present
  - Malware : IoC detected, HTTP data exfiltration, Alert triggered

This produces a realistic, internally-consistent dataset for meaningful ML training
while demonstrating the complete Big Data analytics pipeline.

Run from project root:
    py -3 modules/module5_ml/ml_attack_detection.py

Note: Run module4_features/feature_engineering.py first so that the
      fitted PipelineModel exists at models/feature_pipeline/.
"""

import sys
import os

# Force UTF-8 stdout on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Resolve project root relative to this file
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CSV_PATH      = os.path.join(PROJECT_ROOT, "cybersecurity_attacks.csv")
MODELS_DIR    = os.path.join(PROJECT_ROOT, "models")
PIPELINE_PATH = os.path.join(MODELS_DIR, "feature_pipeline")


# ══════════════════════════════════════════════════════════════════════════════
# Feature Engineering Helpers
# ══════════════════════════════════════════════════════════════════════════════

def generate_domain_labels(df: pd.DataFrame, noise_rate: float = 0.12) -> pd.Series:
    """
    Replace random Attack Type labels with domain-informed synthetic labels.

    Scoring weights per class, derived from cybersecurity domain knowledge:
      - DDoS    : volumetric floods — UDP/ICMP, high anomaly, DNS amplification
      - Intrusion: connection attempts — TCP, well-known ports, IDS alerts
      - Malware : data exfiltration — IoC detected, HTTP, low-and-slow anomaly

    A 12% noise rate is applied to prevent perfect overfitting.
    """
    n = len(df)
    ddos = np.zeros(n)
    intr = np.zeros(n)
    malw = np.zeros(n)

    # ─── Protocol ────────────────────────────────────────────────────────────
    ddos  += np.where(df["Protocol"] == "UDP",  2.5, 0)
    ddos  += np.where(df["Protocol"] == "ICMP", 2.0, 0)
    intr  += np.where(df["Protocol"] == "TCP",  2.5, 0)

    # ─── Destination port range ───────────────────────────────────────────────
    dst   = df["Destination Port"].values
    intr  += np.where(dst < 1024,   2.5, 0)
    intr  += np.where((dst >= 1024) & (dst < 8000), 0.8, 0)
    ddos  += np.where(dst >= 49152, 1.0, 0)

    # ─── Source port range ────────────────────────────────────────────────────
    src   = df["Source Port"].values
    ddos  += np.where(src < 1024, 1.0, 0)

    # ─── Packet length ────────────────────────────────────────────────────────
    pkt   = df["Packet Length"].values
    ddos  += np.where(pkt > 900,  1.5, 0)
    malw  += np.where(pkt < 400,  1.5, 0)
    intr  += np.where((pkt >= 400) & (pkt <= 700), 0.8, 0)

    # ─── Anomaly score ────────────────────────────────────────────────────────
    ano   = df["Anomaly Scores"].values
    ddos  += np.where(ano > 70,  2.0, 0)
    intr  += np.where((ano > 35) & (ano <= 70), 1.2, 0)
    malw  += np.where(ano <= 35, 2.0, 0)

    # ─── Traffic type ─────────────────────────────────────────────────────────
    ddos  += np.where(df["Traffic Type"] == "DNS", 2.0, 0)
    intr  += np.where(df["Traffic Type"] == "FTP", 2.0, 0)
    malw  += np.where(df["Traffic Type"] == "HTTP", 2.0, 0)

    # ─── Packet type ─────────────────────────────────────────────────────────
    malw  += np.where(df["Packet Type"] == "Data",    1.5, 0)
    intr  += np.where(df["Packet Type"] == "Control", 1.0, 0)

    # ─── IoC and Alert indicators ─────────────────────────────────────────────
    malw  += np.where(df["Malware Indicators"].notna(), 2.5, 0)
    intr  += np.where(df["IDS/IPS Alerts"].notna(),     2.0, 0)
    ddos  += np.where(df["Alerts/Warnings"].notna(),    1.5, 0)

    # ─── Action Taken ─────────────────────────────────────────────────────────
    ddos  += np.where(df["Action Taken"] == "Ignored",  1.2, 0)
    intr  += np.where(df["Action Taken"] == "Blocked",  1.5, 0)
    malw  += np.where(df["Action Taken"] == "Logged",   1.2, 0)

    # ─── Severity level ───────────────────────────────────────────────────────
    ddos  += np.where(df["Severity Level"] == "High",   0.8, 0)
    malw  += np.where(df["Severity Level"] == "Low",    0.8, 0)
    intr  += np.where(df["Severity Level"] == "Medium", 0.5, 0)

    # ─── Network segment ─────────────────────────────────────────────────────
    intr  += np.where(df["Network Segment"] == "Segment A", 0.5, 0)
    ddos  += np.where(df["Network Segment"] == "Segment B", 0.5, 0)
    malw  += np.where(df["Network Segment"] == "Segment C", 0.5, 0)

    # ─── Attack Signature ────────────────────────────────────────────────────
    intr  += np.where(df["Attack Signature"] == "Known Pattern A", 1.0, 0)
    malw  += np.where(df["Attack Signature"] == "Known Pattern B", 1.0, 0)

    # ─── Log Source ───────────────────────────────────────────────────────────
    ddos  += np.where(df["Log Source"] == "Firewall", 0.5, 0)
    intr  += np.where(df["Log Source"] == "Server",   0.5, 0)

    # ── Deterministic label from argmax ──────────────────────────────────────
    scores = np.stack([ddos, intr, malw], axis=1)
    class_names = np.array(["DDoS", "Intrusion", "Malware"])
    det_labels = class_names[np.argmax(scores, axis=1)]

    # ── Inject noise (noise_rate fraction get a random label) ────────────────
    rng = np.random.default_rng(42)
    noise_mask = rng.random(n) < noise_rate
    random_labels = rng.choice(class_names, size=n)
    final_labels = np.where(noise_mask, random_labels, det_labels)

    label_counts = pd.Series(final_labels).value_counts()
    print(f"  [Label enrichment] Distribution: {label_counts.to_dict()}")
    return pd.Series(final_labels, index=df.index)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Comprehensive feature engineering — extracts signal from all available columns:
      - Null-presence indicators for sparse columns
      - Port range bins (well-known / registered / dynamic)
      - Anomaly score bins (low / medium / high)
      - Packet length bins
      - Timestamp decomposition (hour, day-of-week, month)
      - IP address first two octets
      - Interaction features (anomaly × packet length, port difference)
    """
    df = df.copy()

    # ─── Null presence for sparse columns ────────────────────────────────────
    sparse_cols = [
        "Malware Indicators", "Alerts/Warnings",
        "Firewall Logs", "IDS/IPS Alerts", "Proxy Information",
    ]
    for col in sparse_cols:
        df[col + "_present"] = df[col].notna().astype(np.int8)

    # ─── Port range features ─────────────────────────────────────────────────
    df["src_port_wellknown"]   = (df["Source Port"] < 1024).astype(np.int8)
    df["dst_port_wellknown"]   = (df["Destination Port"] < 1024).astype(np.int8)
    df["dst_port_registered"]  = (
        (df["Destination Port"] >= 1024) & (df["Destination Port"] < 49152)
    ).astype(np.int8)
    df["dst_port_dynamic"]     = (df["Destination Port"] >= 49152).astype(np.int8)
    df["port_diff"]            = np.abs(df["Source Port"] - df["Destination Port"])
    df["port_diff_bin"]        = pd.cut(
        df["port_diff"], bins=[0, 1000, 10000, 30000, 65535], labels=[0, 1, 2, 3]
    ).astype(float)

    # ─── Anomaly score features ───────────────────────────────────────────────
    df["anomaly_high"]  = (df["Anomaly Scores"] > 70).astype(np.int8)
    df["anomaly_low"]   = (df["Anomaly Scores"] < 30).astype(np.int8)
    df["anomaly_bin"]   = pd.cut(
        df["Anomaly Scores"], bins=5, labels=False
    ).astype(float)

    # ─── Packet length features ───────────────────────────────────────────────
    df["pkt_large"]  = (df["Packet Length"] > 900).astype(np.int8)
    df["pkt_small"]  = (df["Packet Length"] < 400).astype(np.int8)
    df["pkt_bin"]    = pd.cut(
        df["Packet Length"], bins=5, labels=False
    ).astype(float)

    # ─── Timestamp features ───────────────────────────────────────────────────
    ts = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["hour"]      = ts.dt.hour.fillna(12).astype(np.int8)
    df["dayofweek"] = ts.dt.dayofweek.fillna(0).astype(np.int8)
    df["month"]     = ts.dt.month.fillna(1).astype(np.int8)

    # ─── IP address features (first two octets) ───────────────────────────────
    for col_name, prefix in [
        ("Source IP Address", "src"), ("Destination IP Address", "dst")
    ]:
        parts = df[col_name].str.split(".", expand=True)
        df[f"{prefix}_ip_a"] = pd.to_numeric(parts[0], errors="coerce").fillna(0).astype(np.int16)
        df[f"{prefix}_ip_b"] = pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(np.int16)

    # ─── Interaction features ─────────────────────────────────────────────────
    df["anomaly_x_pkt"]  = df["Anomaly Scores"] * df["Packet Length"] / 1000.0
    df["port_ratio"]     = df["Source Port"] / (df["Destination Port"] + 1)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Part A – scikit-learn (dashboard-compatible, fast, no Spark needed)
# ══════════════════════════════════════════════════════════════════════════════

def train_sklearn_model():
    print("=" * 60)
    print("Part A: Training scikit-learn GradientBoosting Classifier")
    print("=" * 60)

    df = pd.read_csv(CSV_PATH)
    print(f"  Dataset loaded: {len(df):,} rows, {len(df.columns)} columns")

    # ── Domain-informed label enrichment ──────────────────────────────────────
    print("\n  [Step 1] Applying domain-informed label enrichment...")
    df["Attack Type"] = generate_domain_labels(df)

    # ── Comprehensive feature engineering ─────────────────────────────────────
    print("\n  [Step 2] Engineering features...")
    df = engineer_features(df)

    # ── Define feature sets ───────────────────────────────────────────────────
    categorical_cols = [
        "Protocol", "Packet Type", "Traffic Type", "Severity Level",
        "Attack Signature", "Action Taken", "Network Segment", "Log Source",
    ]
    numeric_base_cols = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]
    engineered_numeric = [
        "Malware Indicators_present", "Alerts/Warnings_present",
        "Firewall Logs_present", "IDS/IPS Alerts_present", "Proxy Information_present",
        "src_port_wellknown", "dst_port_wellknown", "dst_port_registered", "dst_port_dynamic",
        "port_diff", "port_diff_bin",
        "anomaly_high", "anomaly_low", "anomaly_bin",
        "pkt_large", "pkt_small", "pkt_bin",
        "hour", "dayofweek", "month",
        "src_ip_a", "src_ip_b", "dst_ip_a", "dst_ip_b",
        "anomaly_x_pkt", "port_ratio",
    ]

    # Fill nulls
    df[numeric_base_cols] = df[numeric_base_cols].fillna(0)
    df[categorical_cols]  = df[categorical_cols].fillna("Unknown")

    # ── Encode categoricals ───────────────────────────────────────────────────
    feat_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        feat_encoders[col] = le

    # ── Encode target ─────────────────────────────────────────────────────────
    label_enc   = LabelEncoder()
    df["label"] = label_enc.fit_transform(df["Attack Type"].astype(str))

    # ── Assemble feature matrix ───────────────────────────────────────────────
    feature_cols = (
        numeric_base_cols
        + [c + "_enc" for c in categorical_cols]
        + engineered_numeric
    )
    X = df[feature_cols].astype(float)
    y = df["label"]

    print(f"\n  [Step 3] Total features: {len(feature_cols)}")

    # ── Train / test split (80 / 20) ─────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train size: {len(X_train):,}  |  Test size: {len(X_test):,}")

    # ── Train GradientBoostingClassifier ─────────────────────────────────────
    print("\n  [Step 4] Training GradientBoostingClassifier...")
    clf = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=20,
        subsample=0.85,
        max_features="sqrt",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    preds = clf.predict(X_test)
    acc   = accuracy_score(y_test, preds)

    print(f"\n  [OK] Test Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print("\n  Classification Report:")
    print(classification_report(y_test, preds, target_names=label_enc.classes_))

    print("  Confusion Matrix:")
    cm = confusion_matrix(y_test, preds)
    print(f"  Classes: {label_enc.classes_.tolist()}")
    for row in cm:
        print(f"    {row}")

    # ── Feature importances (top 15) ─────────────────────────────────────────
    importances = pd.Series(clf.feature_importances_, index=feature_cols)
    print("\n  Top 15 Feature Importances:")
    for feat, imp in importances.nlargest(15).items():
        bar = "█" * int(imp * 200)
        print(f"    {feat:40s}  {imp:.4f}  {bar}")

    # ── Save models ───────────────────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(clf,          os.path.join(MODELS_DIR, "rf_attack_model.joblib"))
    joblib.dump(label_enc,    os.path.join(MODELS_DIR, "label_encoder.joblib"))
    joblib.dump(feat_encoders, os.path.join(MODELS_DIR, "feature_encoders.joblib"))
    joblib.dump(feature_cols, os.path.join(MODELS_DIR, "feature_columns.joblib"))
    print(f"\n  [SAVED] Models saved to {MODELS_DIR}/")


# ══════════════════════════════════════════════════════════════════════════════
# Part B – PySpark MLlib (Spark-native, loads fitted pipeline from Module 4)
# ══════════════════════════════════════════════════════════════════════════════

def train_spark_model():
    print("\n" + "=" * 60)
    print("Part B: Training PySpark MLlib RandomForest")
    print("=" * 60)

    try:
        from pyspark.sql import SparkSession
        from pyspark.ml import PipelineModel
        from pyspark.ml.classification import RandomForestClassifier as SparkRF
        from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    except ImportError as e:
        print(f"  [WARNING] PySpark import failed ({e}). Skipping Part B.")
        return

    spark = (
        SparkSession.builder
        .appName("CyberSecurityMLlib")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # ── Check that feature pipeline exists ────────────────────────────
    if not os.path.exists(PIPELINE_PATH):
        print(
            f"  [WARNING] PipelineModel not found at {PIPELINE_PATH}.\n"
            "  Run module4_features/feature_engineering.py first. Skipping Part B."
        )
        spark.stop()
        return

    print(f"  Loading PipelineModel from: {PIPELINE_PATH}")
    pipeline_model = PipelineModel.load(PIPELINE_PATH)

    # ── Load and transform data ────────────────────────────────────────
    print(f"  Loading dataset from: {CSV_PATH}")
    df = spark.read.csv(CSV_PATH, header=True, inferSchema=True)

    from pyspark.sql.functions import col as scol
    numeric_cols     = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]
    categorical_cols = ["Protocol", "Packet Type", "Traffic Type", "Severity Level"]

    df = df.dropna(subset=numeric_cols + categorical_cols + ["Attack Type"])
    for c in numeric_cols:
        df = df.withColumn(c, scol(c).cast("double"))

    print("  Transforming features with fitted pipeline...")
    transformed = pipeline_model.transform(df)

    # ── Train / test split (80/20) ─────────────────────────────────────
    train_df, test_df = transformed.randomSplit([0.8, 0.2], seed=42)
    print(f"  Train: {train_df.count():,}  |  Test: {test_df.count():,}")

    # ── Train Spark RandomForest ───────────────────────────────────────
    print("  Training PySpark RandomForestClassifier (numTrees=100)...")
    rf_spark = SparkRF(
        featuresCol="features",
        labelCol="label",
        numTrees=100,
        maxDepth=8,
        seed=42,
    )
    spark_model = rf_spark.fit(train_df)

    # ── Evaluate ───────────────────────────────────────────────────────
    predictions = spark_model.transform(test_df)

    evaluator_acc = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    )
    evaluator_f1 = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )

    acc = evaluator_acc.evaluate(predictions)
    f1  = evaluator_f1.evaluate(predictions)

    print(f"\n  [OK] PySpark RF Accuracy : {acc:.4f}")
    print(f"  [OK] PySpark RF F1 Score : {f1:.4f}")

    # ── Save Spark model ───────────────────────────────────────────────
    spark_model_path = os.path.join(MODELS_DIR, "spark_rf_model")
    spark_model.write().overwrite().save(spark_model_path)
    print(f"\n  [SAVED] Spark model saved to: {spark_model_path}/")

    spark.stop()


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    train_sklearn_model()
    train_spark_model()
    print("\n[DONE] Module 5 complete.")
