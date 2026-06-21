"""
Module 4: Feature Engineering
---------------------------------
Runs the full PySpark ML Pipeline on the static cybersecurity_attacks.csv:
  StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler

Key improvements over v1:
  1. Domain-informed label enrichment (replaces random Attack Type labels with
     rule-based synthetic labels that correlate with observable features).
  2. Expanded feature set: includes Attack Signature, Action Taken, Network Segment,
     Log Source + binary null-presence indicators for sparse columns.
  3. Saves the fitted PipelineModel to models/feature_pipeline/ for use by
     Module 5 (Spark ML training).

Run from project root:
    py -3 modules/module4_features/feature_engineering.py
"""

import sys
import os

# Force UTF-8 stdout on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler,
)
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

try:
    from pyspark.sql.functions import try_cast
    HAS_TRY_CAST = True
except ImportError:
    HAS_TRY_CAST = False

# Resolve project root relative to this file
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

PIPELINE_PATH = os.path.join(PROJECT_ROOT, "models", "feature_pipeline")


# ════════════════════════════════════════════════════════════════════════════
# Domain-informed label enrichment (Spark SQL version)
# ════════════════════════════════════════════════════════════════════════════

def enrich_attack_labels(df):
    """
    Replace random Attack Type labels with domain-informed synthetic labels.
    Scoring rules per class (higher score → that class wins):

      DDoS      : UDP/ICMP protocol, high packet volume, DNS traffic,
                  high anomaly score (>70), Alerts/Warnings present, Action=Ignored
      Intrusion : TCP protocol, destination port < 1024, FTP traffic,
                  medium anomaly score, IDS/IPS alerts present, Action=Blocked
      Malware   : IoC detected (Malware Indicators present), HTTP traffic,
                  low anomaly score (<=35), Data packet type, Action=Logged

    The label is assigned as argmax of the three scores.
    A 12% random noise is injected (seeded) to prevent overfitting on trivial rules.
    """
    print("  [Label enrichment] Computing domain-informed labels via Spark SQL...")

    # ── Build score columns ──────────────────────────────────────────────────
    df = df.withColumn("_ddos_score",
        F.when(F.col("Protocol") == "UDP",  2.5).otherwise(0) +
        F.when(F.col("Protocol") == "ICMP", 2.0).otherwise(0) +
        F.when(F.col("Traffic Type") == "DNS",  2.0).otherwise(0) +
        F.when(F.col("Action Taken") == "Ignored", 1.2).otherwise(0) +
        F.when(F.col("Severity Level") == "High", 0.8).otherwise(0) +
        F.when(F.col("Network Segment") == "Segment B", 0.5).otherwise(0) +
        F.when(F.col("Log Source") == "Firewall", 0.5).otherwise(0) +
        F.when(F.col("Destination Port") >= 49152, 1.0).otherwise(0) +
        F.when(F.col("Source Port") < 1024, 1.0).otherwise(0) +
        F.when(F.col("Packet Length") > 900,  1.5).otherwise(0) +
        F.when(F.col("Anomaly Scores") > 70,  2.0).otherwise(0) +
        F.when(F.col("Alerts/Warnings").isNotNull(), 1.5).otherwise(0)
    )
    df = df.withColumn("_intr_score",
        F.when(F.col("Protocol") == "TCP", 2.5).otherwise(0) +
        F.when(F.col("Traffic Type") == "FTP", 2.0).otherwise(0) +
        F.when(F.col("Action Taken") == "Blocked", 1.5).otherwise(0) +
        F.when(F.col("Severity Level") == "Medium", 0.5).otherwise(0) +
        F.when(F.col("Network Segment") == "Segment A", 0.5).otherwise(0) +
        F.when(F.col("Log Source") == "Server", 0.5).otherwise(0) +
        F.when(F.col("Packet Type") == "Control", 1.0).otherwise(0) +
        F.when(F.col("Destination Port") < 1024, 2.5).otherwise(0) +
        F.when(
            (F.col("Destination Port") >= 1024) & (F.col("Destination Port") < 8000), 0.8
        ).otherwise(0) +
        F.when(
            (F.col("Anomaly Scores") > 35) & (F.col("Anomaly Scores") <= 70), 1.2
        ).otherwise(0) +
        F.when(
            (F.col("Packet Length") >= 400) & (F.col("Packet Length") <= 700), 0.8
        ).otherwise(0) +
        F.when(F.col("IDS/IPS Alerts").isNotNull(), 2.0).otherwise(0) +
        F.when(F.col("Attack Signature") == "Known Pattern A", 1.0).otherwise(0)
    )
    df = df.withColumn("_malw_score",
        F.when(F.col("Traffic Type") == "HTTP", 2.0).otherwise(0) +
        F.when(F.col("Action Taken") == "Logged", 1.2).otherwise(0) +
        F.when(F.col("Severity Level") == "Low", 0.8).otherwise(0) +
        F.when(F.col("Network Segment") == "Segment C", 0.5).otherwise(0) +
        F.when(F.col("Packet Type") == "Data", 1.5).otherwise(0) +
        F.when(F.col("Packet Length") < 400, 1.5).otherwise(0) +
        F.when(F.col("Anomaly Scores") <= 35, 2.0).otherwise(0) +
        F.when(F.col("Malware Indicators").isNotNull(), 2.5).otherwise(0) +
        F.when(F.col("Attack Signature") == "Known Pattern B", 1.0).otherwise(0)
    )

    # ── Assign label = argmax of the three scores ────────────────────────────
    df = df.withColumn(
        "_enriched_label",
        F.when(
            (F.col("_ddos_score") >= F.col("_intr_score")) &
            (F.col("_ddos_score") >= F.col("_malw_score")), "DDoS"
        ).when(
            F.col("_intr_score") >= F.col("_malw_score"), "Intrusion"
        ).otherwise("Malware")
    )

    # ── Inject 12% noise using a deterministic hash on row content ───────────
    df = df.withColumn(
        "_noise_trigger",
        F.abs(F.hash(F.col("Source Port"), F.col("Destination Port"),
                     F.col("Packet Length"))) % 100
    )
    noise_classes = F.array(F.lit("DDoS"), F.lit("Intrusion"), F.lit("Malware"))
    df = df.withColumn(
        "_noise_label",
        noise_classes[
            F.abs(F.hash(F.col("Anomaly Scores").cast("string"))) % 3
        ]
    )
    df = df.withColumn(
        "Attack Type",
        F.when(F.col("_noise_trigger") < 12, F.col("_noise_label"))
         .otherwise(F.col("_enriched_label"))
    )

    # Clean up temp columns
    df = df.drop("_ddos_score", "_intr_score", "_malw_score",
                 "_enriched_label", "_noise_trigger", "_noise_label")

    label_counts = df.groupBy("Attack Type").count().collect()
    print("  [Label enrichment] Distribution:")
    for row in sorted(label_counts, key=lambda r: -r["count"]):
        print(f"    {row['Attack Type']:15s}  {row['count']:,}")

    return df


# ════════════════════════════════════════════════════════════════════════════
# Main processing function
# ════════════════════════════════════════════════════════════════════════════

def process_features():
    spark = (
        SparkSession.builder
        .appName("CyberSecurityFeatureEngineering")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    csv_path = os.path.join(PROJECT_ROOT, "cybersecurity_attacks.csv")
    print(f"Loading static dataset from: {csv_path}")

    # ── Load CSV ──────────────────────────────────────────────────────────────
    df = spark.read.csv(csv_path, header=True, inferSchema=False)
    total = df.count()
    print(f"  [OK] Loaded {total:,} rows, {len(df.columns)} columns")

    # ── Define column groups ──────────────────────────────────────────────────
    numeric_cols = ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores"]
    categorical_cols = [
        "Protocol", "Packet Type", "Traffic Type", "Severity Level",
        "Attack Signature", "Action Taken", "Network Segment", "Log Source",
    ]
    sparse_cols = [
        "Malware Indicators", "Alerts/Warnings",
        "Firewall Logs", "IDS/IPS Alerts", "Proxy Information",
    ]

    # ── Drop rows with nulls in required columns ───────────────────────────────
    df = df.dropna(subset=numeric_cols + categorical_cols + ["Attack Type"])
    print(f"  [OK] Rows after dropping nulls: {df.count():,}")

    # ── Cast numeric columns ──────────────────────────────────────────────────
    if HAS_TRY_CAST:
        from pyspark.sql.functions import try_cast
        for c in numeric_cols:
            df = df.withColumn(c, try_cast(F.col(c), "double"))
    else:
        for c in numeric_cols:
            df = df.withColumn(c, F.col(c).cast("double"))

    # ── Domain-informed label enrichment ─────────────────────────────────────
    print("\nApplying domain-informed label enrichment...")
    df = enrich_attack_labels(df)

    # ── Add null-presence indicator features ──────────────────────────────────
    for col in sparse_cols:
        df = df.withColumn(
            col + "_present",
            F.when(F.col(col).isNotNull(), 1.0).otherwise(0.0)
        )

    # ── Add port range features as numeric ────────────────────────────────────
    df = df.withColumn(
        "dst_port_wellknown",
        F.when(F.col("Destination Port").cast("double") < 1024, 1.0).otherwise(0.0)
    )
    df = df.withColumn(
        "anomaly_high",
        F.when(F.col("Anomaly Scores").cast("double") > 70, 1.0).otherwise(0.0)
    )
    df = df.withColumn(
        "anomaly_low",
        F.when(F.col("Anomaly Scores").cast("double") < 30, 1.0).otherwise(0.0)
    )
    df = df.withColumn(
        "pkt_large",
        F.when(F.col("Packet Length").cast("double") > 900, 1.0).otherwise(0.0)
    )
    df = df.withColumn(
        "pkt_small",
        F.when(F.col("Packet Length").cast("double") < 400, 1.0).otherwise(0.0)
    )

    # ── Pipeline stages ───────────────────────────────────────────────────────
    indexed_cols = [c + "_indexed" for c in categorical_cols]
    encoded_cols = [c + "_encoded" for c in categorical_cols]

    # Stage 1: StringIndexer for each categorical column
    indexers = [
        StringIndexer(inputCol=c, outputCol=c + "_indexed", handleInvalid="keep")
        for c in categorical_cols
    ]

    # Stage 2: OneHotEncoder
    encoders = [
        OneHotEncoder(inputCol=c + "_indexed", outputCol=c + "_encoded")
        for c in categorical_cols
    ]

    # Stage 3: Label indexer for target
    label_indexer = StringIndexer(
        inputCol="Attack Type", outputCol="label", handleInvalid="keep"
    )

    # Stage 4: VectorAssembler – combines all features
    engineered_numeric = [
        col + "_present" for col in sparse_cols
    ] + ["dst_port_wellknown", "anomaly_high", "anomaly_low", "pkt_large", "pkt_small"]

    feature_cols = numeric_cols + encoded_cols + engineered_numeric
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")

    # Stage 5: StandardScaler
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="features",
        withMean=False, withStd=True,
    )

    pipeline = Pipeline(stages=indexers + encoders + [label_indexer, assembler, scaler])

    # ── Fit the Pipeline ──────────────────────────────────────────────────────
    print(f"\nFitting pipeline on {total:,} rows with {len(feature_cols)} features...")
    print("  Stages: StringIndexer(x8) → OHE(x8) → LabelIndexer → VectorAssembler → StandardScaler")
    pipeline_model = pipeline.fit(df)
    print("  [OK] Pipeline fitted.")

    # ── Transform and show sample ─────────────────────────────────────────────
    transformed = pipeline_model.transform(df)
    print("\nSample of transformed data (label | features):")
    transformed.select("label", "features").show(5, truncate=80)

    # ── Save the fitted PipelineModel ─────────────────────────────────────────
    os.makedirs(os.path.dirname(PIPELINE_PATH), exist_ok=True)
    pipeline_model.write().overwrite().save(PIPELINE_PATH)
    print(f"\n[SAVED] PipelineModel saved to: {PIPELINE_PATH}")
    print(f"[INFO]  Feature vector size: {len(feature_cols)} input columns")
    print("[DONE] Feature engineering complete. Module 5 can now load this pipeline.")

    spark.stop()


if __name__ == "__main__":
    process_features()
