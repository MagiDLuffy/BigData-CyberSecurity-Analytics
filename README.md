# Big Data Cyber Security Analytics Project

This project implements a real-time cyber attack detection system using a Big Data architecture.

## Architecture
1. **Log Generator**: Simulates real-time network logs from a CSV dataset.
2. **Data Ingestion**: Uses PySpark Structured Streaming to ingest logs.
3. **Big Data Processing**: Transforms raw logs into structured features.
4. **ML Attack Detection**: Classifies attacks using a Random Forest model trained on Spark ML.
5. **Dashboard**: Visualizes live metrics and attack distributions using Streamlit.

## How to Run

### Step 1: Start the Log Generator
This script will start appending rows from the dataset to `logs/live_logs.csv` every second.
```bash
python modules/module1_log_generator/log_generator.py
```

### Step 2: Train the ML Model (Optional - First Time)
Train the Random Forest model on the full dataset.
```bash
python modules/module5_ml/ml_attack_detection.py
```

### Step 3: Run the Dashboard
Visualize the live data.
```bash
streamlit run modules/module6_dashboard/dashboard.py
```

### Step 4: Run Spark Ingestion/Processing (Advanced)
To see the Spark processing in action:
```bash
python modules/module2_ingestion/data_ingestion.py
```

## Requirements
- Python 3.8+
- PySpark
- Pandas
- Streamlit
- Plotly
