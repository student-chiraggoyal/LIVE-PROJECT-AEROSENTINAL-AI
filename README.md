# AeroSentinel AI – Aircraft Engine Predictive Maintenance & Health Monitoring System

**AeroSentinel AI** is an AI-powered predictive maintenance and aircraft engine health monitoring system designed to predict potential engine failures before they occur. Built using NASA's CMAPSS Turbofan Engine Degradation Dataset, the system leverages Machine Learning models and an interactive Streamlit dashboard to estimate the **Remaining Useful Life (RUL)** of aircraft engines and monitor their operational health.

The platform combines **Random Forest and XGBoost/Gradient Boosting** models through a weighted ensemble approach to deliver reliable predictions, detect abnormal sensor behavior, and support proactive maintenance decisions.

## Key Features

### 1. Executive Engine Health Overview
- Engine Health Score and Remaining Useful Life (RUL) estimation.
- Failure probability indicators for monitoring engine conditions.
- Automated maintenance alerts with three operational states:
  -  **Healthy:** Engine operating within normal parameters.
  -  **Warning:** Early signs of degradation detected.
  -  **Critical:** High-risk engine condition requiring maintenance attention.

### 2. Live Sensor Telemetry & Visualization
- Interactive monitoring of 14 active aircraft engine sensors.
- Multi-sensor time-series visualizations to track operational trends.
- 3D sensor-space visualization for understanding relationships between sensor readings.
- Interactive Plotly charts for exploring engine performance.

### 3. Machine Learning Prediction Center
- Interactive sensor input interface for real-time RUL prediction.
- Weighted ensemble of Random Forest and XGBoost/Gradient Boosting models.
- Individual model prediction comparison.
- Dynamic engine health assessment based on predicted RUL.

### 4. Statistical Anomaly Detection
- Z-score-based sensor deviation analysis.
- Sensor-wise anomaly heatmaps.
- Individual sensor risk scoring.
- Identification of abnormal operating patterns to support early fault detection.

### 5. RUL Degradation Forecasting
- Visual representation of predicted engine degradation over time.
- Remaining Useful Life forecasting curves.
- Confidence bands for understanding prediction uncertainty.
- Failure threshold visualization for maintenance planning.

### 6. Explainable AI (XAI)
- Feature importance analysis to identify influential engine sensors.
- SHAP-based model interpretability.
- SHAP waterfall visualizations to explain individual predictions.
- Improved transparency and understanding of machine learning decisions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend & Dashboard | Streamlit |
| Data Visualization | Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Explainable AI | SHAP |
| Dataset | NASA CMAPSS Turbofan Engine Degradation Dataset |

## Project Structure

```text
AeroSentinel-AI/
│
├── dataset/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
│
├── outputs/
│   └── Exploratory Data Analysis & Model Evaluation Plots
│
├── dashboard.py
├── predictive_maintenance_fixed.ipynb
├── requirements.txt
└── README.md
```

## Installation & Setup

Follow these steps to run AeroSentinel AI locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/student-chiraggoyal/LIVE-PROJECT-AERSENTINAL-AI.git
cd LIVE-PROJECT-AERSENTINAL-AI
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Launch the Streamlit Dashboard

```bash
streamlit run dashboard.py
```

The application will start locally and can be accessed through the URL displayed in your terminal.
