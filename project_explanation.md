# Big Data Cyber Security Analytics Project Overview

This project implements a scalable, real-time cyber attack detection system built using a modern Big Data machine learning pipeline. It is designed to simulate live network traffic, ingest that traffic in real-time, perform feature engineering, run machine learning models, and present the analytical results on an interactive dashboard.

The architecture is broken down into **6 core modules** representing a conventional data engineering and analysis pipeline.

---

## Architecture & Modules Breakdown

### 1. Module 1: Log Generator ([module1_log_generator/log_generator.py](file:///d:/Sem6/BigData/project/modules/module1_log_generator/log_generator.py))
**Purpose: Simulate a real-time stream of network logs.**
* **How it works:** In real-world environments, logs come in streams (like Kafka or Syslog). Since we only have a static dataset ([cybersecurity_attacks.csv](file:///d:/Sem6/BigData/project/cybersecurity_attacks.csv)), this module simulates a live environment by reading the heavy 17MB CSV dataset into memory and then writing it out row-by-row to a continuous [logs/live_logs.csv](file:///d:/Sem6/BigData/project/logs/live_logs.csv) file. 
* It shuffles the data and appends a single network event every second. This enables the rest of the project to treat `live_logs.csv` as an active, streaming data source.

### 2. Module 2: Data Ingestion ([module2_ingestion/data_ingestion.py](file:///d:/Sem6/BigData/project/modules/module2_ingestion/data_ingestion.py))
**Purpose: Ingest the raw streaming log data.**
* **How it works:** This module uses **PySpark Structured Streaming** to continuously monitor the [logs/](file:///d:/Sem6/BigData/project/modules/module1_log_generator/log_generator.py#13-41) directory for new data. 
* It enforces a strict data schema (defining data types for Ports, IP addresses, Packet lengths, Protocol, malware indicators, etc.). Currently, it reads the stream and outputs it continuously to the console for monitoring. In a production pipeline, this would act as the entry point from a message broker (like Kafka).

### 3. Module 3: Spark Batch Processor ([module3_spark/spark_processor.py](file:///d:/Sem6/BigData/project/modules/module3_spark/spark_processor.py))
**Purpose: High-speed analytics on large datasets at scale.**
* **How it works:** This module demonstrates Big Data Analytics through **Apache Spark batch processing**. Unlike the streaming components, it loads the entire historical dataset into a distributed Spark DataFrame.
* It rapidly calculates aggregate statistics, such as Attack Type Distributions, Severity Level Breakdowns, and Protocol Usage Metrics. It handles operations that would crash a standard Pandas environment if the data reached Big Data sizes (e.g., Gigabytes/Terabytes).

### 4. Module 4: Feature Engineering ([module4_features/feature_engineering.py](file:///d:/Sem6/BigData/project/modules/module4_features/feature_engineering.py))
**Purpose: Prepare raw networking data for Machine Learning.**
* **How it works:** ML models cannot understand raw text strings like `"TCP"` or `"High Severity"`. This module uses PySpark's ML library (`pyspark.ml`) to transform the raw data into numerical vectors.
* **String Indexing & One-Hot Encoding**: It converts categorical columns (like Protocol, Packet Type, Traffic Type) into numeric indices, and then expands them into binary vectors.
* **Vector Assembler**: It takes numerical fields (like Source Port, Packet Length) and the encoded categorical fields and assembles them into a single [features](file:///d:/Sem6/BigData/project/modules/module4_features/feature_engineering.py#11-86) array column which is required by Spark's machine learning models.

### 5. Module 5: ML Attack Detection ([module5_ml/ml_attack_detection.py](file:///d:/Sem6/BigData/project/modules/module5_ml/ml_attack_detection.py))
**Purpose: Train the Artificial Intelligence model to identify attacks.**
* **How it works:** This is the brains of the system. It uses `scikit-learn` to build a **Random Forest Classifier**.
* It takes the dataset, maps categorical text to numeric encoders, and splits the data into Training and Testing sets (80/20 split). 
* It builds a Random Forest model of decision trees that learns how a "DDoS" attack differs from a "Malware" attack based on the ports, packets, and anomalies.
* Once trained, it uses `joblib` to save the trained model (`rf_attack_model.joblib`) to the disk so it can be deployed to production (or used in the dashboard) without needing to be retrained.

### 6. Module 6: Dashboard ([module6_dashboard/dashboard.py](file:///d:/Sem6/BigData/project/modules/module6_dashboard/dashboard.py))
**Purpose: Visualize the security health in real-time.**
* **How it works:** This module acts as the front-end user interface using **Streamlit** and **Plotly**.
* It runs in an infinite loop, constantly polling the [logs/live_logs.csv](file:///d:/Sem6/BigData/project/logs/live_logs.csv) every 2 seconds for new data. 
* Once new data arrives, it dynamically updates High-Level Metrics (Total Logs, Unique Attacks, High Severity Alerts) and renders dynamic visualization charts (Attack Type pie charts, Protocol bar charts).
* It provides the Security Operation Center (SOC) a live view into the active stream generated by Module 1.

---

## Overall Flow:
1. **Module 1** creates artificial live traffic.
2. **Modules 2/3/4** demonstrate how you process that traffic at scale using distributed computing (Spark).
3. **Module 5** provides the "brain" trained on the historical data.
4. **Module 6** provides the "eyes", letting users visualize the ongoing traffic network events generated by Module 1.
