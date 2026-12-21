✈️ AeroSentinel AI — Aircraft Engine Predictive Maintenance System

A real-time predictive maintenance and engine health monitoring dashboard built on the NASA CMAPSS Turbofan Engine Degradation dataset, using a weighted ensemble of Random Forest and XGBoost/Gradient Boosting models to estimate Remaining Useful Life (RUL).

🚀 Key Features

• Executive Health Overview: Real-time Health Score, Remaining Useful Life (RUL) gauge, and Failure Probability indicators with automated maintenance status alerts (Healthy, Warning, Critical).
• Live Sensor Telemetry: Multi-sensor time-series tracking and 3D sensor space visualization across 14 active aircraft engine sensors.
• ML Prediction Center: Interactive sensor input panel to run real-time ensemble inference and compare Random Forest vs. XGBoost/Gradient Boosting predictions.
• Statistical Anomaly Detection: Z-score deviation heatmaps and per-sensor risk scoring to flag abnormal engine behavior early.
• RUL Degradation Forecasting: Visualizes remaining engine lifecycle curves with confidence bands and failure thresholds.
• Explainable AI (XAI): Feature importance rankings and SHAP value waterfall charts for transparent model interpretability.

🛠️ Tech Stack

• Language: Python
• Frontend & Visualization: Streamlit, Plotly
• Machine Learning & Data: Scikit-learn, XGBoost, Pandas, NumPy, SHAP

📂 Project Structure

├── dataset/                             # NASA CMAPSS train, test, and RUL text files
├── outputs/                             # Exploratory & model evaluation plots
├── dashboard.py                         # Main Streamlit web application
├── predictive_maintenance_fixed.ipynb   # Model experimentation & training notebook
└── requirements.txt                     # Python dependencies


💻 Run Locally

1. Clone the repository:bash
git clone https://github.com/student-chiraggoyal/LIVE-PROJECT-AERSENTINAL-AI.git
cd LIVE-PROJECT-AERSENTINAL-AI
Use code with caution.
2. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
3. Launch the dashboard:bash
streamlit run dashboard.py
Use code with caution.
