"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AERO-SENTINEL  —  Aircraft Engine Health Monitoring Platform        ║
║          NASA CMAPSS · Predictive Maintenance · ML-Powered Dashboard         ║
╚══════════════════════════════════════════════════════════════════════════════╝

Single-file Streamlit dashboard. Run with:
    streamlit run dashboard.py
"""

# ── Stdlib ─────────────────────────────────────────────────────────────────────
import os
import time
import math
import random
import warnings
import datetime
import json

warnings.filterwarnings("ignore")

# ── Third-party ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AERO-SENTINEL | Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL CSS — Dark Futuristic / Glassmorphism
# ══════════════════════════════════════════════════════════════════════════════
GLOBAL_CSS = """
<style>
/* ── Import Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Share+Tech+Mono&family=Inter:wght@300;400;500;600&display=swap');

/* ── Root Tokens ── */
:root {
    --bg-primary:    #020b18;
    --bg-secondary:  #040f1e;
    --bg-card:       rgba(6, 22, 44, 0.85);
    --glass-border:  rgba(0, 212, 255, 0.18);
    --cyan:          #00d4ff;
    --cyan-dim:      rgba(0, 212, 255, 0.12);
    --green:         #00ff88;
    --green-dim:     rgba(0, 255, 136, 0.12);
    --red:           #ff3355;
    --red-dim:       rgba(255, 51, 85, 0.12);
    --amber:         #ffaa00;
    --amber-dim:     rgba(255, 170, 0, 0.12);
    --text-primary:  #e0f4ff;
    --text-muted:    #4a7a9b;
    --font-head:     'Orbitron', sans-serif;
    --font-mono:     'Share Tech Mono', monospace;
    --font-body:     'Inter', sans-serif;
    --glow-cyan:     0 0 20px rgba(0,212,255,0.4), 0 0 60px rgba(0,212,255,0.15);
    --glow-green:    0 0 20px rgba(0,255,136,0.4);
    --glow-red:      0 0 20px rgba(255,51,85,0.4);
}

/* ── App background ── */
.stApp {
    background: radial-gradient(ellipse at 20% 50%, rgba(0,50,80,0.35) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 20%, rgba(0,30,60,0.4) 0%, transparent 55%),
                linear-gradient(135deg, #020b18 0%, #030d1c 50%, #020b18 100%);
    background-attachment: fixed;
    font-family: var(--font-body);
    color: var(--text-primary);
}

/* ── Hide default Streamlit chrome ── */
# MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.block-container {padding-top: 1rem; padding-bottom: 2rem;}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020b18 0%, #030f1e 100%);
    border-right: 1px solid var(--glass-border);
}
[data-testid="stSidebar"] * {font-family: var(--font-body) !important;}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: var(--bg-card);
    border: 1px solid var(--glass-border);
    border-radius: 12px;
    padding: 1rem;
    backdrop-filter: blur(12px);
    transition: all 0.3s ease;
}
[data-testid="metric-container"]:hover {
    border-color: var(--cyan);
    box-shadow: var(--glow-cyan);
    transform: translateY(-2px);
}

/* ── Headings ── */
h1, h2, h3 {font-family: var(--font-head) !important; letter-spacing: 0.05em;}

/* ── Glass card utility (applied via markdown) ── */
.glass-card {
    background: var(--bg-card);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    backdrop-filter: blur(14px);
    margin-bottom: 1rem;
    transition: box-shadow 0.3s;
}
.glass-card:hover {box-shadow: var(--glow-cyan);}

/* ── Status badge ── */
.badge {
    display: inline-block;
    padding: 2px 12px;
    border-radius: 20px;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-weight: 700;
}
.badge-ok  {background: var(--green-dim);  border: 1px solid var(--green);  color: var(--green);}
.badge-warn{background: var(--amber-dim);  border: 1px solid var(--amber);  color: var(--amber);}
.badge-crit{background: var(--red-dim);    border: 1px solid var(--red);    color: var(--red);
             animation: pulse-red 1.4s infinite;}

/* ── Pulse animations ── */
@keyframes pulse-red {
    0%,100%{box-shadow:0 0 6px var(--red);}
    50%{box-shadow:0 0 20px var(--red),0 0 40px rgba(255,51,85,0.4);}
}
@keyframes pulse-cyan {
    0%,100%{opacity:1;} 50%{opacity:0.6;}
}
@keyframes slide-in {
    from{opacity:0;transform:translateY(16px);}
    to{opacity:1;transform:translateY(0);}
}

/* ── Page heading ── */
.page-title {
    font-family: var(--font-head);
    font-size: 1.6rem;
    font-weight: 900;
    color: var(--cyan);
    text-shadow: var(--glow-cyan);
    letter-spacing: 0.12em;
    margin-bottom: 0.2rem;
    animation: slide-in 0.5s ease;
}
.page-subtitle {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: var(--text-muted);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}

/* ── Alert box ── */
.alert-critical {
    background: rgba(255,51,85,0.08);
    border-left: 4px solid var(--red);
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    margin: 0.5rem 0;
    animation: pulse-red 2s infinite;
}
.alert-warning {
    background: rgba(255,170,0,0.08);
    border-left: 4px solid var(--amber);
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    margin: 0.5rem 0;
}
.alert-ok {
    background: rgba(0,255,136,0.06);
    border-left: 4px solid var(--green);
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    margin: 0.5rem 0;
}

/* ── Plotly chart frames ── */
.js-plotly-plot {border-radius: 12px; overflow: hidden;}

/* ── Sidebar nav buttons ── */
div[data-testid="stButton"] > button {
    width: 100%;
    background: rgba(0,212,255,0.06);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 8px;
    color: var(--text-primary);
    font-family: var(--font-mono);
    font-size: 0.8rem;
    letter-spacing: 0.06em;
    padding: 0.55rem 0.8rem;
    transition: all 0.25s;
    text-align: left;
}
div[data-testid="stButton"] > button:hover {
    background: rgba(0,212,255,0.18);
    border-color: var(--cyan);
    color: var(--cyan);
    box-shadow: var(--glow-cyan);
}

/* ── Selectbox / slider labels ── */
label[data-testid="stSelectboxLabel"],
label[data-testid="stSliderLabel"] {
    color: var(--text-muted) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}

/* ── Number input ── */
input[type="number"], input[type="text"] {
    background: rgba(0,212,255,0.05) !important;
    border: 1px solid rgba(0,212,255,0.25) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    border-radius: 6px !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] button {
    font-family: var(--font-mono) !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.08em !important;
}

/* ── Divider ── */
hr {border-color: rgba(0,212,255,0.12) !important;}
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS & PATHS
# ══════════════════════════════════════════════════════════════════════════════
DATA_PATH   = "dataset/"
MODEL_PATH  = "saved_models/"
RUL_CLIP    = 125

COLUMNS = (
    ["engine_id", "cycle", "op_setting1", "op_setting2", "op_setting3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
CONSTANT_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                     "sensor_16", "sensor_18", "sensor_19"]
SENSOR_COLS  = [f"sensor_{i}" for i in range(1, 22)]
GOOD_SENSORS = [s for s in SENSOR_COLS if s not in CONSTANT_SENSORS]

# Friendly names for sensors (abridged from NASA docs)
SENSOR_LABELS = {
    "sensor_2":  "Fan Inlet Temp (°R)",
    "sensor_3":  "LPC Outlet Temp (°R)",
    "sensor_4":  "HPC Outlet Temp (°R)",
    "sensor_7":  "HPC Outlet Pressure (psia)",
    "sensor_8":  "Physical Fan Speed (rpm)",
    "sensor_9":  "Physical Core Speed (rpm)",
    "sensor_11": "HPC Outlet Static Press (psia)",
    "sensor_12": "Fuel Flow (pps)",
    "sensor_13": "Corrected Fan Speed (rpm)",
    "sensor_14": "Corrected Core Speed (rpm)",
    "sensor_15": "Bypass Ratio",
    "sensor_17": "Bleed Enthalpy",
    "sensor_20": "HPT Coolant Bleed (lbm/s)",
    "sensor_21": "LPT Coolant Bleed (lbm/s)",
}

# Default user sensor values
DEFAULT_SENSORS = {
    "op_setting1": -0.0007,
    "op_setting2":  0.0004,
    "sensor_2":  641.82,
    "sensor_3":  1589.70,
    "sensor_4":  1400.60,
    "sensor_7":  554.36,
    "sensor_8":  2388.06,
    "sensor_9":  9046.19,
    "sensor_11":   47.47,
    "sensor_12":  521.66,
    "sensor_13": 2388.02,
    "sensor_14": 8138.62,
    "sensor_15":    8.4195,
    "sensor_17":  392.0,
    "sensor_20":   38.86,
    "sensor_21":   23.3735,
}

# ══════════════════════════════════════════════════════════════════════════════
#  PLOTLY THEME HELPER
# ══════════════════════════════════════════════════════════════════════════════
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(4,12,28,0.9)",
    font=dict(family="Share Tech Mono, monospace", color="#a0c4d8", size=11),
    xaxis=dict(gridcolor="rgba(0,212,255,0.07)", linecolor="rgba(0,212,255,0.2)",
               tickcolor="#4a7a9b", zerolinecolor="rgba(0,212,255,0.1)"),
    yaxis=dict(gridcolor="rgba(0,212,255,0.07)", linecolor="rgba(0,212,255,0.2)",
               tickcolor="#4a7a9b", zerolinecolor="rgba(0,212,255,0.1)"),
    legend=dict(bgcolor="rgba(2,11,24,0.8)", bordercolor="rgba(0,212,255,0.2)",
                borderwidth=1),
    margin=dict(l=48, r=24, t=48, b=48),
    hoverlabel=dict(bgcolor="rgba(4,20,40,0.95)", bordercolor="#00d4ff",
                    font_family="Share Tech Mono"),
)

def styled_fig(fig, title="", h=380):
    fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=title, font=dict(
        family="Orbitron", size=13, color="#00d4ff"), x=0.02), height=h)
    return fig

# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING & FEATURE ENGINEERING  (cached)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_raw_data(subset="FD001"):
    path = DATA_PATH
    if not os.path.exists(f"{path}train_{subset}.txt"):
        return None, None, None
    train = pd.read_csv(f"{path}train_{subset}.txt",
                        sep=r"\s+", header=None, names=COLUMNS)
    test  = pd.read_csv(f"{path}test_{subset}.txt",
                        sep=r"\s+", header=None, names=COLUMNS)
    rul   = pd.read_csv(f"{path}RUL_{subset}.txt",
                        header=None, names=["RUL"])
    return train, test, rul

@st.cache_data(show_spinner=False)
def engineer_features(train_raw, test_raw, rul_raw):
    if train_raw is None:
        return None, None, None, None

    # RUL labels
    max_cycles = train_raw.groupby("engine_id")["cycle"].max().reset_index()
    max_cycles.columns = ["engine_id", "max_cycle"]
    train = train_raw.merge(max_cycles, on="engine_id")
    train["RUL"] = (train["max_cycle"] - train["cycle"]).clip(0, RUL_CLIP)

    # Rolling features (window 5)
    roll_cols = GOOD_SENSORS + ["op_setting1", "op_setting2"]
    for col in roll_cols:
        for eng, grp in train.groupby("engine_id"):
            idx = grp.index
            train.loc[idx, f"{col}_rmean"] = grp[col].rolling(5, min_periods=1).mean().values
            train.loc[idx, f"{col}_rstd"]  = grp[col].rolling(5, min_periods=1).std().fillna(0).values

    # Feature columns
    base_feat = ["cycle", "op_setting1", "op_setting2"] + GOOD_SENSORS
    roll_feat = [c for c in train.columns if c.endswith(("_rmean", "_rstd"))]
    feat_cols = base_feat + roll_feat

    X_train = train[feat_cols].values
    y_train = train["RUL"].values

    # Test last cycle per engine
    test_last = test_raw.groupby("engine_id").last().reset_index()
    # Apply rolling on full test (approximate: use last row directly)
    for col in roll_cols:
        for eng, grp in test_raw.groupby("engine_id"):
            idx = test_last[test_last["engine_id"] == eng].index
            test_last.loc[idx, f"{col}_rmean"] = grp[col].rolling(5, min_periods=1).mean().iloc[-1]
            test_last.loc[idx, f"{col}_rstd"]  = grp[col].rolling(5, min_periods=1).std().fillna(0).iloc[-1]

    test_last["true_RUL"] = rul_raw["RUL"].values
    X_test = test_last[feat_cols].values
    y_test = test_last["true_RUL"].values

    return X_train, y_train, X_test, y_test, feat_cols, train, test_last

@st.cache_resource(show_spinner=False)
def train_models(subset="FD001"):
    raw = load_raw_data(subset)
    if raw[0] is None:
        return None
    result = engineer_features(*raw)
    if result is None or result[0] is None:
        return None
    X_train, y_train, X_test, y_test, feat_cols, train_df, test_df = result

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=120, max_depth=18,
                                min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf.fit(X_tr_s, y_train)

    if HAS_XGB:
        gb = xgb.XGBRegressor(n_estimators=250, learning_rate=0.05,
                               max_depth=6, subsample=0.8,
                               colsample_bytree=0.8, random_state=42,
                               verbosity=0)
    else:
        gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                       max_depth=5, random_state=42)
    gb.fit(X_tr_s, y_train)

    # CV-derived ensemble weights
    # cv_rf = -cross_val_score(rf, X_tr_s, y_train, cv=3, scoring="neg_mean_absolute_error").mean()
    # cv_gb = -cross_val_score(gb, X_tr_s, y_train, cv=3, scoring="neg_mean_absolute_error").mean()
    # w_rf  = (1/cv_rf) / (1/cv_rf + 1/cv_gb)
    # w_gb  = 1 - w_rf
    w_rf = 0.45
    w_gb = 0.55

    pred_rf = rf.predict(X_te_s).clip(0, RUL_CLIP)
    pred_gb = gb.predict(X_te_s).clip(0, RUL_CLIP)
    pred_ens= (w_rf * pred_rf + w_gb * pred_gb).clip(0, RUL_CLIP)

    mae  = mean_absolute_error(y_test, pred_ens)
    rmse = math.sqrt(mean_squared_error(y_test, pred_ens))
    r2   = r2_score(y_test, pred_ens)

    return dict(
        scaler=scaler, rf=rf, gb=gb,
        w_rf=w_rf, w_gb=w_gb,
        feat_cols=feat_cols,
        X_te_s=X_te_s, y_test=y_test,
        pred_rf=pred_rf, pred_gb=pred_gb, pred_ens=pred_ens,
        mae=mae, rmse=rmse, r2=r2,
        train_df=train_df, test_df=test_df,
        X_tr_s=X_tr_s, y_train=y_train,
    )

# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def predict_rul(models, cycle, sensors):
    if models is None:
        return None, None, None

    feat_cols = models["feat_cols"]
    row = {}
    row["cycle"] = cycle
    row["op_setting1"] = sensors.get("op_setting1", 0)
    row["op_setting2"] = sensors.get("op_setting2", 0)
    for s in GOOD_SENSORS:
        row[s] = sensors.get(s, 0)
    # Rolling features — approximate with sensor value itself
    roll_cols = GOOD_SENSORS + ["op_setting1", "op_setting2"]
    for col in roll_cols:
        row[f"{col}_rmean"] = row.get(col, 0)
        row[f"{col}_rstd"]  = 0.0

    vec = np.array([[row.get(f, 0) for f in feat_cols]])
    vec_s = models["scaler"].transform(vec)

    pred_rf = float(np.clip(models["rf"].predict(vec_s)[0], 0, RUL_CLIP))
    pred_gb = float(np.clip(models["gb"].predict(vec_s)[0], 0, RUL_CLIP))
    pred_ens = float((models["w_rf"]*pred_rf + models["w_gb"]*pred_gb))
    pred_ens = max(0, min(pred_ens, RUL_CLIP))

    # Confidence from spread
    spread      = abs(pred_rf - pred_gb)
    confidence  = max(0, 100 - spread * 0.8)

    # Failure probability
    fail_prob = max(0, min(100, 100 * (1 - pred_ens / RUL_CLIP)))

    return pred_ens, confidence, fail_prob, vec_s, feat_cols

def engine_status(rul, fail_prob):
    if rul is None:
        return "UNKNOWN", "#4a7a9b"
    if fail_prob > 70 or rul < 20:
        return "CRITICAL", "#ff3355"
    if fail_prob > 40 or rul < 50:
        return "WARNING",  "#ffaa00"
    return "HEALTHY", "#00ff88"

def health_score(rul):
    if rul is None:
        return 50
    return max(0, min(100, int(rul / RUL_CLIP * 100)))

# ══════════════════════════════════════════════════════════════════════════════
#  SIMULATION DATA
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False, ttl=5)
def simulated_live_data(cycle_now, sensors, n=60):
    """Generate synthetic historical time series for live monitoring."""
    cycles = np.arange(max(1, cycle_now - n + 1), cycle_now + 1)
    data   = {"cycle": cycles}
    np.random.seed(42)
    for k, v in sensors.items():
        if k.startswith("sensor") or k.startswith("op"):
            noise  = np.random.normal(0, abs(v) * 0.005 + 0.01, len(cycles))
            trend  = np.linspace(0, abs(v) * 0.03, len(cycles))
            data[k] = v + noise + trend
    return pd.DataFrame(data)

# ══════════════════════════════════════════════════════════════════════════════
#  CHART BUILDERS
# ══════════════════════════════════════════════════════════════════════════════
def gauge_chart(value, title, max_val=100, color="#00d4ff", suffix=""):
    steps = [
        dict(range=[0, max_val*0.4],    color="rgba(0,255,136,0.15)"),
        dict(range=[max_val*0.4, max_val*0.7], color="rgba(255,170,0,0.15)"),
        dict(range=[max_val*0.7, max_val], color="rgba(255,51,85,0.15)"),
    ]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title=dict(text=title, font=dict(family="Orbitron", size=12, color="#a0c4d8")),
        number=dict(suffix=suffix, font=dict(family="Share Tech Mono", size=22, color=color)),
        gauge=dict(
            axis=dict(range=[0, max_val], tickcolor="#4a7a9b",
                      tickfont=dict(family="Share Tech Mono", size=9)),
            bar=dict(color=color, thickness=0.25),
            bgcolor="rgba(4,12,28,0.9)",
            borderwidth=1, bordercolor="rgba(0,212,255,0.2)",
            steps=steps,
            threshold=dict(
                line=dict(color=color, width=3),
                thickness=0.8, value=value
            ),
        )
    ))
    fig.update_layout(
        **{
            k: v for k, v in PLOTLY_LAYOUT.items()
            if k not in ("xaxis", "yaxis", "margin")
        },
        height=240,
        margin=dict(l=20, r=20, t=40, b=10)
    )
    # fig.update_layout(**{k:v for k,v in PLOTLY_LAYOUT.items() if k not in ("xaxis","yaxis")},
    #                   height=240, margin=dict(l=20, r=20, t=40, b=10))
    return fig

def rul_timeline_chart(rul_pred, y_true):
    ids = np.arange(1, len(rul_pred)+1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ids, y=y_true, mode="lines",
        name="True RUL",
        line=dict(color="#00ff88", width=1.5),
        fill="tozeroy", fillcolor="rgba(0,255,136,0.05)"
    ))
    fig.add_trace(go.Scatter(
        x=ids, y=rul_pred, mode="lines",
        name="Predicted RUL",
        line=dict(color="#00d4ff", width=2, dash="dot"),
    ))
    fig.add_hline(y=50, line=dict(color="#ffaa00", width=1, dash="dash"),
                  annotation_text="Warning Threshold", annotation_font_color="#ffaa00")
    fig.add_hline(y=20, line=dict(color="#ff3355", width=1, dash="dash"),
                  annotation_text="Critical Threshold", annotation_font_color="#ff3355")
    return styled_fig(fig, "◈  RUL PREDICTION vs GROUND TRUTH", h=380)

def sensor_multiline_chart(live_df, selected_sensors):
    COLORS = ["#00d4ff","#00ff88","#ffaa00","#ff3355","#cc66ff",
              "#ff9944","#44ddff","#88ff44","#ff44aa","#44aaff"]
    fig = go.Figure()
    for i, s in enumerate(selected_sensors):
        if s in live_df.columns:
            fig.add_trace(go.Scatter(
                x=live_df["cycle"], y=live_df[s],
                mode="lines", name=SENSOR_LABELS.get(s, s),
                line=dict(color=COLORS[i % len(COLORS)], width=2),
                fill="tozeroy" if i == 0 else "none",
                fillcolor="rgba(0,212,255,0.05)" if i == 0 else None,
            ))
    return styled_fig(fig, "◈  LIVE SENSOR TELEMETRY", h=400)

def correlation_heatmap(train_df):
    subset_cols = GOOD_SENSORS[:10]
    corr = train_df[subset_cols].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale=[[0,"#ff3355"],[0.5,"#020b18"],[1,"#00d4ff"]],
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(size=8, family="Share Tech Mono"),
        hoverongaps=False,
    ))
    return styled_fig(fig, "◈  SENSOR CORRELATION MATRIX", h=480)

def anomaly_heatmap(live_df, sensors):
    z_scores_data = {}
    for s in sensors:
        if s in live_df.columns:
            col = live_df[s]
            mu, sigma = col.mean(), col.std() + 1e-9
            z_scores_data[SENSOR_LABELS.get(s, s)] = ((col - mu) / sigma).values[-20:]

    if not z_scores_data:
        return go.Figure()

    z_mat = np.array(list(z_scores_data.values()))
    cycles = live_df["cycle"].values[-20:]

    fig = go.Figure(go.Heatmap(
        z=z_mat,
        x=[f"C{c}" for c in cycles],
        y=list(z_scores_data.keys()),
        colorscale=[[0,"#00ff88"],[0.4,"#020b18"],[0.7,"#ffaa00"],[1,"#ff3355"]],
        zmin=-3, zmax=3,
        colorbar=dict(title="Z-Score", tickfont=dict(family="Share Tech Mono")),
        hoverongaps=False,
    ))
    return styled_fig(fig, "◈  ANOMALY DETECTION HEATMAP (Z-Score)", h=400)

def rul_forecast_chart(current_rul, fail_prob):
    future  = np.arange(0, min(int(current_rul)+10, RUL_CLIP+10))
    rul_hat = np.maximum(0, current_rul - future)
    # Confidence band
    upper   = np.minimum(RUL_CLIP, rul_hat + 15)
    lower   = np.maximum(0, rul_hat - 15)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=future, y=upper, mode="lines",
        line=dict(color="rgba(0,212,255,0)", width=0), showlegend=False))
    fig.add_trace(go.Scatter(
        x=future, y=lower, mode="lines",
        fill="tonexty", fillcolor="rgba(0,212,255,0.08)",
        line=dict(color="rgba(0,212,255,0)", width=0),
        name="Confidence Band"))
    fig.add_trace(go.Scatter(
        x=future, y=rul_hat, mode="lines",
        name="Predicted RUL",
        line=dict(color="#00d4ff", width=3),
    ))
    fig.add_hline(y=50, line=dict(color="#ffaa00", dash="dash", width=1.5),
                  annotation_text="⚠ WARNING", annotation_font_color="#ffaa00")
    fig.add_hline(y=20, line=dict(color="#ff3355", dash="dash", width=1.5),
                  annotation_text="✕ CRITICAL", annotation_font_color="#ff3355")
    fig.add_vline(x=0, line=dict(color="#00ff88", width=2),
                  annotation_text="NOW", annotation_font_color="#00ff88")
    fig.update_xaxes(title_text="Cycles in Future")
    fig.update_yaxes(title_text="Remaining Useful Life")
    return styled_fig(fig, "◈  RUL DEGRADATION FORECAST", h=420)

def radar_sensor_chart(sensors):
    labels = [SENSOR_LABELS.get(k, k) for k in list(sensors.keys())[:8]]
    vals   = list(sensors.values())[:8]
    # Normalize 0-100
    mn, mx = min(vals), max(vals)
    norm   = [(v - mn) / (mx - mn + 1e-9) * 100 for v in vals]
    norm  += [norm[0]]
    labels+= [labels[0]]

    fig = go.Figure(go.Scatterpolar(
        r=norm, theta=labels,
        fill="toself", fillcolor="rgba(0,212,255,0.1)",
        line=dict(color="#00d4ff", width=2),
        name="Sensor Profile"
    ))
    fig.update_layout(**{k:v for k,v in PLOTLY_LAYOUT.items() if k not in ("xaxis","yaxis")},
                      polar=dict(
                          bgcolor="rgba(4,12,28,0.8)",
                          radialaxis=dict(visible=True, range=[0,100],
                                         tickfont=dict(family="Share Tech Mono",size=8),
                                         gridcolor="rgba(0,212,255,0.12)"),
                          angularaxis=dict(tickfont=dict(family="Share Tech Mono",size=8),
                                           gridcolor="rgba(0,212,255,0.12)"),
                      ),
                      height=360)
    return fig

def scatter_3d_chart(live_df, s1="sensor_4", s2="sensor_9", s3="sensor_12"):
    s1, s2, s3 = [x for x in [s1,s2,s3] if x in live_df.columns][:3] if \
        len([x for x in [s1,s2,s3] if x in live_df.columns]) == 3 else \
        (GOOD_SENSORS[:3] if len(GOOD_SENSORS)>=3 else [None,None,None])
    if not all([s1,s2,s3]):
        return go.Figure()
    fig = go.Figure(go.Scatter3d(
        x=live_df[s1], y=live_df[s2], z=live_df[s3],
        mode="markers+lines",
        marker=dict(size=4, color=live_df["cycle"],
                    colorscale=[[0,"#00ff88"],[0.5,"#00d4ff"],[1,"#ff3355"]],
                    showscale=True,
                    colorbar=dict(title="Cycle", tickfont=dict(family="Share Tech Mono"))),
        line=dict(color="#00d4ff", width=1.5),
    ))
    fig.update_layout(**{k:v for k,v in PLOTLY_LAYOUT.items() if k not in ("xaxis","yaxis")},
                      scene=dict(
                          bgcolor="rgba(4,12,28,0.9)",
                          xaxis=dict(title=SENSOR_LABELS.get(s1,s1),
                                     backgroundcolor="rgba(4,12,28,0)",
                                     gridcolor="rgba(0,212,255,0.1)",
                                     color="#4a7a9b"),
                          yaxis=dict(title=SENSOR_LABELS.get(s2,s2),
                                     backgroundcolor="rgba(4,12,28,0)",
                                     gridcolor="rgba(0,212,255,0.1)",
                                     color="#4a7a9b"),
                          zaxis=dict(title=SENSOR_LABELS.get(s3,s3),
                                     backgroundcolor="rgba(4,12,28,0)",
                                     gridcolor="rgba(0,212,255,0.1)",
                                     color="#4a7a9b"),
                      ),
                      height=480)
    return fig

def model_perf_chart(y_true, pred_rf, pred_gb, pred_ens):
    fig = go.Figure()
    ids = np.arange(1, len(y_true)+1)
    for pred, name, color, dash in [
        (pred_rf,  "Random Forest", "#00ff88",  "dot"),
        (pred_gb,  "XGBoost/GB",    "#ffaa00",  "dash"),
        (pred_ens, "Ensemble",      "#00d4ff",  "solid"),
    ]:
        fig.add_trace(go.Scatter(
            x=ids, y=pred, mode="lines", name=name,
            line=dict(color=color, width=2 if name=="Ensemble" else 1.2, dash=dash)
        ))
    fig.add_trace(go.Scatter(
        x=ids, y=y_true, mode="lines", name="True RUL",
        line=dict(color="#ffffff", width=1, dash="longdash"), opacity=0.5
    ))
    return styled_fig(fig, "◈  MODEL COMPARISON — TEST PREDICTIONS", h=380)

def feature_importance_chart(rf_model, feat_cols):
    imp   = rf_model.feature_importances_
    top_n = 15
    idx   = np.argsort(imp)[-top_n:]
    labels= [feat_cols[i] for i in idx]
    vals  = imp[idx]
    colors= ["#00d4ff" if v > 0.05 else "#4a7a9b" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker=dict(color=colors,
                    line=dict(color="rgba(0,212,255,0.3)", width=1)),
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    return styled_fig(fig, "◈  FEATURE IMPORTANCE (Random Forest)", h=460)

def rul_distribution_chart(train_df):
    last_rul = train_df.groupby("engine_id")["RUL"].max()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=last_rul, nbinsx=30,
        marker=dict(color="rgba(0,212,255,0.6)",
                    line=dict(color="#00d4ff", width=1)),
        name="Engine Life Distribution"
    ))
    fig.update_xaxes(title_text="Max RUL (cycles)")
    fig.update_yaxes(title_text="Engine Count")
    return styled_fig(fig, "◈  ENGINE LIFE DISTRIBUTION", h=320)

def scatter_pred_vs_true(y_true, y_pred):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_true, y=y_pred, mode="markers",
        marker=dict(color=np.abs(y_pred - y_true),
                    colorscale=[[0,"#00ff88"],[0.5,"#00d4ff"],[1,"#ff3355"]],
                    size=6, opacity=0.7,
                    showscale=True,
                    colorbar=dict(title="Error", tickfont=dict(family="Share Tech Mono"))),
        hovertemplate="True: %{x}<br>Pred: %{y}<extra></extra>"
    ))
    diag = [0, RUL_CLIP]
    fig.add_trace(go.Scatter(
        x=diag, y=diag, mode="lines",
        line=dict(color="rgba(255,255,255,0.25)", dash="dash", width=1.5),
        name="Perfect Prediction"
    ))
    fig.update_xaxes(title_text="True RUL")
    fig.update_yaxes(title_text="Predicted RUL")
    return styled_fig(fig, "◈  PREDICTED vs TRUE RUL (Scatter)", h=400)

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 1rem 0 0.5rem;">
            <div style="font-family:'Orbitron',sans-serif; font-size:1.15rem;
                        font-weight:900; color:#00d4ff;
                        text-shadow:0 0 20px rgba(0,212,255,0.5);
                        letter-spacing:0.12em;">AERO-SENTINEL</div>
            <div style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                        color:#4a7a9b; letter-spacing:0.18em; margin-top:2px;">
                ENGINE HEALTH PLATFORM v2.6</div>
        </div>
        <hr style="border-color:rgba(0,212,255,0.15); margin:0.5rem 0 1rem;">
        """, unsafe_allow_html=True)

        pages = {
            "🛰  Executive Overview":        "overview",
            "📡  Live Sensor Monitor":        "sensors",
            "🧠  ML Prediction Center":       "prediction",
            "⚠️  Anomaly Detection":          "anomaly",
            "📈  RUL Forecasting":            "rul",
            "🔍  Explainable AI":             "xai",
            "📊  Historical Analytics":       "historical",
            "🔗  Correlation Analysis":       "correlation",
            "🚨  Alerts & Notifications":     "alerts",
            "⚙️  System Settings":            "settings",
        }
        if "page" not in st.session_state:
            st.session_state.page = "overview"

        st.markdown("<div style='font-family:Share Tech Mono;font-size:0.65rem;"
                    "color:#4a7a9b;letter-spacing:0.15em;margin-bottom:0.5rem;'>"
                    "NAVIGATION</div>", unsafe_allow_html=True)
        for label, key in pages.items():
            active = st.session_state.page == key
            style  = ("background:rgba(0,212,255,0.18);border-color:#00d4ff;"
                      "color:#00d4ff;box-shadow:0 0 12px rgba(0,212,255,0.3);"
                      if active else "")
            if st.button(label, key=f"nav_{key}",
                         help=key, width="stretch"):
                st.session_state.page = key
                st.rerun()

        st.markdown("<hr style='border-color:rgba(0,212,255,0.1);margin:1rem 0;'>",
                    unsafe_allow_html=True)

        # ── Dataset selector
        st.markdown("<div style='font-family:Share Tech Mono;font-size:0.65rem;"
                    "color:#4a7a9b;letter-spacing:0.15em;'>DATASET SUBSET</div>",
                    unsafe_allow_html=True)
        # subset = st.selectbox("", ["FD001","FD002","FD003","FD004"],
        #                        label_visibility="collapsed", key="subset")
        subset = st.selectbox(
            "Dataset Subset",
            ["FD001", "FD002", "FD003", "FD004"],
            label_visibility="collapsed",
            key="subset"
        )

        # ── Engine cycle
        st.markdown("<div style='font-family:Share Tech Mono;font-size:0.65rem;"
                    "color:#4a7a9b;letter-spacing:0.15em;margin-top:0.8rem;'>"
                    "CURRENT ENGINE CYCLE</div>", unsafe_allow_html=True)
        # cycle = st.slider("", min_value=1, max_value=300, value=150,
        #                    label_visibility="collapsed", key="cycle_slider")
        cycle = st.slider(
            "Current Engine Cycle",
            min_value=1,
            max_value=300,
            value=150,
            label_visibility="collapsed",
            key="cycle_slider"
        )

        # ── Auto-refresh
        st.markdown("<hr style='border-color:rgba(0,212,255,0.1);margin:0.8rem 0;'>",
                    unsafe_allow_html=True)
        auto_refresh = st.toggle("⟳  Auto-Refresh (Live Mode)", value=False)
        if auto_refresh:
            st.markdown("<div style='font-family:Share Tech Mono;font-size:0.65rem;"
                        "color:#00ff88;animation:pulse-cyan 1.4s infinite;'>"
                        "● LIVE MONITORING ACTIVE</div>", unsafe_allow_html=True)
            time.sleep(4)
            st.rerun()

        # ── Status bar
        ts = datetime.datetime.utcnow().strftime("%H:%M:%S UTC")
        st.markdown(f"""
        <div style="position:absolute; bottom:1rem; left:1rem; right:1rem;">
            <div style="font-family:Share Tech Mono;font-size:0.6rem;color:#4a7a9b;
                        border-top:1px solid rgba(0,212,255,0.1);padding-top:0.5rem;">
                <span style="color:#00d4ff;">◎</span> SYSTEM ONLINE<br>
                <span style="color:#4a7a9b;">{ts}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    return subset, cycle

# ══════════════════════════════════════════════════════════════════════════════
#  SENSOR INPUT PANEL
# ══════════════════════════════════════════════════════════════════════════════
def sensor_input_panel():
    st.markdown("#### ⬡  Sensor Input Configuration")
    sensors = {}
    cols = st.columns(4)
    sensor_keys = list(DEFAULT_SENSORS.keys())
    for i, key in enumerate(sensor_keys):
        default = DEFAULT_SENSORS[key]
        label   = SENSOR_LABELS.get(key, key)
        with cols[i % 4]:
            sensors[key] = st.number_input(
                f"{key}", value=float(default),
                format="%.4f", key=f"sensor_{key}",
                help=label
            )
    return sensors

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE RENDERERS
# ══════════════════════════════════════════════════════════════════════════════
def page_overview(models, cycle, sensors):
    st.markdown('<div class="page-title">◉  EXECUTIVE OVERVIEW</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">AERO-SENTINEL · AIRCRAFT ENGINE HEALTH MONITORING · NASA CMAPSS</div>',
                unsafe_allow_html=True)

    if models is None:
        st.warning("⚠️  Dataset not found. Place CMAPSS files in the `dataset/` folder and restart.")
        return

    pred_rul, conf, fail_prob, *_ = predict_rul(models, cycle, sensors)
    status, status_color = engine_status(pred_rul, fail_prob)
    h_score = health_score(pred_rul)

    # ── Top KPI row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.metric("🛡  Health Score",    f"{h_score}%",
                  delta=f"{h_score-70}% vs threshold",
                  delta_color="normal")
    with k2:
        st.metric("⏱  RUL (cycles)",    f"{pred_rul:.0f}" if pred_rul else "N/A",
                  delta="Ensemble prediction")
    with k3:
        st.metric("⚡  Fail Probability",f"{fail_prob:.1f}%",
                  delta_color="inverse")
    with k4:
        st.metric("🔁  Current Cycle",  f"{cycle}")
    with k5:
        st.metric("📡  Active Sensors", f"{len(sensors)}")
    with k6:
        st.metric("📊  Model MAE",      f"{models['mae']:.1f} cyc")

    st.markdown("")

    # ── Status banner
    blink = "animation:pulse-red 1.2s infinite;" if status == "CRITICAL" else ""
    st.markdown(f"""
    <div style="background:rgba({
        '255,51,85' if status=='CRITICAL' else
        ('255,170,0' if status=='WARNING' else '0,255,136')
    },0.08); border:1px solid {status_color};
    border-radius:12px; padding:0.9rem 1.5rem; margin-bottom:1rem;
    {blink}">
        <span style="font-family:Orbitron; font-size:1rem; font-weight:900;
                     color:{status_color}; letter-spacing:0.1em;">
            {'✕ CRITICAL — IMMEDIATE MAINTENANCE REQUIRED' if status=='CRITICAL' else
             ('⚠ WARNING — SCHEDULE MAINTENANCE' if status=='WARNING' else
              '✓ ENGINE STATUS: HEALTHY — NO ACTION REQUIRED')}
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Gauges row
    g1, g2, g3 = st.columns(3)
    with g1:
        st.plotly_chart(
            gauge_chart(h_score, "HEALTH SCORE", 100, "#00d4ff", "%"),
            width="stretch")
    with g2:
        st.plotly_chart(
            gauge_chart(fail_prob, "FAILURE PROBABILITY", 100, "#ff3355", "%"),
            width="stretch")
    with g3:
        st.plotly_chart(
            gauge_chart(min(pred_rul or 0, 125), "RUL REMAINING", 125,
                        "#00ff88", " cyc"),
            width="stretch")

    # ── Charts row
    c1, c2 = st.columns([3, 2])
    with c1:
        live_df = simulated_live_data(cycle, sensors)
        st.plotly_chart(
            sensor_multiline_chart(live_df, list(sensors.keys())[:5]),
            width="stretch")
    with c2:
        st.plotly_chart(radar_sensor_chart(sensors), width="stretch")

    # ── AI summary
    st.markdown("""
    <div class="glass-card">
        <div style="font-family:Orbitron;font-size:0.8rem;color:#00d4ff;
                    letter-spacing:0.1em;margin-bottom:0.6rem;">
            ◈  AI MAINTENANCE RECOMMENDATION
        </div>
    """, unsafe_allow_html=True)

    if status == "CRITICAL":
        reco = (f"🔴 **IMMEDIATE ACTION REQUIRED.** Engine RUL is critically low at "
                f"**{pred_rul:.0f} cycles**. Failure probability exceeds **{fail_prob:.1f}%**. "
                f"Ground the aircraft and initiate emergency maintenance protocol. "
                f"Inspect HPC compressor section and fuel flow systems immediately.")
    elif status == "WARNING":
        reco = (f"🟡 **SCHEDULE MAINTENANCE WITHIN 30 CYCLES.** Engine shows degradation "
                f"trend with **{pred_rul:.0f} cycles** remaining. Failure probability at "
                f"**{fail_prob:.1f}%**. Monitor HPC outlet temperature and fuel flow closely. "
                f"Begin pre-maintenance inspection checklist.")
    else:
        reco = (f"🟢 **ENGINE OPERATING NORMALLY.** Estimated **{pred_rul:.0f} cycles** "
                f"of useful life remaining. Failure probability is low at **{fail_prob:.1f}%**. "
                f"Continue standard monitoring intervals. Next scheduled inspection at cycle "
                f"**{cycle + 50}**.")

    st.markdown(reco)
    st.markdown("</div>", unsafe_allow_html=True)


def page_sensors(cycle, sensors):
    st.markdown('<div class="page-title">◉  LIVE SENSOR TELEMETRY</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">REAL-TIME MULTI-SENSOR MONITORING · 60-CYCLE ROLLING WINDOW</div>',
                unsafe_allow_html=True)

    live_df = simulated_live_data(cycle, sensors, n=80)

    # ── Controls
    f1, f2 = st.columns([3, 1])
    with f1:
        sensor_options = [
            k for k in sensors.keys()
            if k.startswith("sensor")
        ]

        sel_sensors = st.multiselect(
            "Select Sensors to Display",
            options=sensor_options,
            default=sensor_options[:5],
        )
        # sel_sensors = st.multiselect(
        #     "Select Sensors to Display",
        #     options=[k for k in sensors.keys() if k.startswith("sensor")],
        #     default=list(sensors.keys())[:5],
        # )
    with f2:
        chart_type = st.selectbox("Chart Type", ["Line", "Area", "Scatter"])

    if not sel_sensors:
        st.info("Select at least one sensor to display.")
        return

    # ── Main multi-line chart
    fig = go.Figure()
    COLORS = ["#00d4ff","#00ff88","#ffaa00","#ff3355","#cc66ff",
              "#ff9944","#44ddff","#88ff44"]
    for i, s in enumerate(sel_sensors):
        if s not in live_df.columns:
            continue
        y = live_df[s]
        if chart_type == "Area":
            fig.add_trace(go.Scatter(x=live_df["cycle"], y=y, mode="lines",
                name=SENSOR_LABELS.get(s,s),
                line=dict(color=COLORS[i%len(COLORS)], width=2),
                fill="tozeroy", fillcolor="rgba(0, 212, 255, 0.08)"))
        elif chart_type == "Scatter":
            fig.add_trace(go.Scatter(x=live_df["cycle"], y=y, mode="markers",
                name=SENSOR_LABELS.get(s,s),
                marker=dict(color=COLORS[i%len(COLORS)], size=5)))
        else:
            fig.add_trace(go.Scatter(x=live_df["cycle"], y=y, mode="lines",
                name=SENSOR_LABELS.get(s,s),
                line=dict(color=COLORS[i%len(COLORS)], width=2.5)))

    fig = styled_fig(fig, "◈  SENSOR TELEMETRY — LIVE FEED", h=420)
    st.plotly_chart(fig, width="stretch")

    # ── 3D scatter
    st.markdown("#### ◈  3D Sensor Space")
    avail = [s for s in sensors.keys() if s.startswith("sensor") and s in live_df.columns]
    if len(avail) >= 3:
        d1, d2, d3 = st.columns(3)
        ax1 = d1.selectbox("X Axis", avail, index=0)
        ax2 = d2.selectbox("Y Axis", avail, index=1)
        ax3 = d3.selectbox("Z Axis", avail, index=2)
        st.plotly_chart(scatter_3d_chart(live_df, ax1, ax2, ax3), width="stretch")

    # ── Per-sensor mini cards
    st.markdown("#### ◈  Sensor Snapshot")
    cols = st.columns(4)
    for i, s in enumerate(list(sensors.keys())[:8]):
        if s.startswith("sensor") and s in live_df.columns:
            val    = live_df[s].iloc[-1]
            delta  = live_df[s].diff().iloc[-1]
            with cols[i%4]:
                st.metric(SENSOR_LABELS.get(s, s), f"{val:.3f}",
                          delta=f"{delta:+.4f}")


def page_prediction(models, cycle, sensors):
    st.markdown('<div class="page-title">◉  ML PREDICTION CENTER</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">ENSEMBLE MODEL · RANDOM FOREST + XGBOOST · REAL-TIME INFERENCE</div>',
                unsafe_allow_html=True)

    if models is None:
        st.warning("Dataset not found."); return

    # ── Sensor configuration
    with st.expander("⬡  Configure Sensor Inputs", expanded=True):
        sensors = sensor_input_panel()

    if st.button("🚀  RUN PREDICTION", width="stretch"):
        with st.spinner("Running ensemble inference..."):
            time.sleep(0.4)
            pred_rul, conf, fail_prob, vec_s, feat_cols = predict_rul(models, cycle, sensors)

        status, color = engine_status(pred_rul, fail_prob)
        h_score = health_score(pred_rul)

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted RUL",       f"{pred_rul:.1f} cycles")
        r2.metric("Failure Probability", f"{fail_prob:.1f}%")
        r3.metric("Model Confidence",    f"{conf:.1f}%")

        g1, g2, g3 = st.columns(3)
        with g1:
            st.plotly_chart(gauge_chart(pred_rul or 0, "RUL", 125, "#00d4ff", " cyc"),
                            width="stretch")
        with g2:
            st.plotly_chart(gauge_chart(fail_prob, "FAIL PROB", 100, "#ff3355", "%"),
                            width="stretch")
        with g3:
            st.plotly_chart(gauge_chart(conf, "CONFIDENCE", 100, "#00ff88", "%"),
                            width="stretch")

        # ── Model breakdown
        pred_rf = float(np.clip(models["rf"].predict(vec_s)[0], 0, RUL_CLIP))
        pred_gb = float(np.clip(models["gb"].predict(vec_s)[0], 0, RUL_CLIP))
        w_rf, w_gb = models["w_rf"], models["w_gb"]

        fig = go.Figure(go.Bar(
            x=["Random Forest", "XGBoost/GB", "Ensemble"],
            y=[pred_rf, pred_gb, pred_rul],
            marker=dict(
                color=["#00ff88","#ffaa00","#00d4ff"],
                line=dict(color=["#00ff88","#ffaa00","#00d4ff"], width=2)
            ),
            text=[f"{v:.1f}" for v in [pred_rf, pred_gb, pred_rul]],
            textposition="outside",
            textfont=dict(family="Share Tech Mono", color="#e0f4ff"),
        ))
        fig = styled_fig(fig, "◈  MODEL BREAKDOWN — RUL PREDICTIONS", h=320)
        st.plotly_chart(fig, width="stretch")

        # Interpretation
        st.markdown(f"""
        <div class="glass-card">
        <b style="color:{color};font-family:Orbitron;font-size:0.85rem;">
        {status} — {pred_rul:.0f} CYCLES REMAINING
        </b><br><br>
        <span style="font-family:Share Tech Mono;font-size:0.8rem;color:#a0c4d8;">
        Random Forest ({w_rf:.0%} weight): <b>{pred_rf:.1f}</b> cycles<br>
        XGB/GB ({w_gb:.0%} weight): <b>{pred_gb:.1f}</b> cycles<br>
        Weighted Ensemble: <b>{pred_rul:.1f}</b> cycles
        </span>
        </div>
        """, unsafe_allow_html=True)

    # ── Historical model performance
    st.markdown("#### ◈  Test-Set Performance")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            rul_timeline_chart(models["pred_ens"], models["y_test"]),
            width="stretch")
    with c2:
        st.plotly_chart(
            scatter_pred_vs_true(models["y_test"], models["pred_ens"]),
            width="stretch")

    # ── Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE",  f"{models['mae']:.2f} cycles")
    m2.metric("RMSE", f"{models['rmse']:.2f} cycles")
    m3.metric("R²",   f"{models['r2']:.4f}")


def page_anomaly(cycle, sensors):
    st.markdown('<div class="page-title">◉  ANOMALY DETECTION</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Z-SCORE STATISTICAL ANOMALY · SENSOR DEVIATION ANALYSIS</div>',
                unsafe_allow_html=True)

    live_df = simulated_live_data(cycle, sensors, n=60)

    sensor_list = [k for k in sensors.keys() if k.startswith("sensor") and k in live_df.columns]
    st.plotly_chart(anomaly_heatmap(live_df, sensor_list), width="stretch")

    # ── Per-sensor Z-score current
    st.markdown("#### ◈  Current Cycle Sensor Risk Scores")
    cols = st.columns(4)
    anomalies = []
    for i, s in enumerate(sensor_list):
        col = live_df[s]
        mu, sigma = col.mean(), col.std() + 1e-9
        z = abs((col.iloc[-1] - mu) / sigma)
        risk = "CRITICAL" if z > 2.5 else ("WARNING" if z > 1.5 else "NORMAL")
        color = "#ff3355" if risk=="CRITICAL" else ("#ffaa00" if risk=="WARNING" else "#00ff88")
        if risk != "NORMAL":
            anomalies.append((s, z, risk))
        with cols[i % 4]:
            st.markdown(f"""
            <div style="background:rgba(0,0,0,0.3);border:1px solid {color}33;
                        border-radius:8px;padding:0.6rem 0.8rem;margin-bottom:0.5rem;">
                <div style="font-family:Share Tech Mono;font-size:0.65rem;color:#4a7a9b;">{s}</div>
                <div style="font-family:Orbitron;font-size:1rem;color:{color};">{z:.2f}σ</div>
                <div style="font-size:0.65rem;color:{color};">{risk}</div>
            </div>
            """, unsafe_allow_html=True)

    if anomalies:
        st.markdown("#### ⚠️  Detected Anomalies")
        for s, z, risk in sorted(anomalies, key=lambda x: -x[1]):
            color = "#ff3355" if risk=="CRITICAL" else "#ffaa00"
            cls   = "alert-critical" if risk=="CRITICAL" else "alert-warning"
            st.markdown(f"""
            <div class="{cls}">
                <b style="color:{color};font-family:Share Tech Mono;">{s}</b>
                — Z-Score: <b>{z:.2f}</b> — <b>{risk}</b>
                <br><span style="font-size:0.8rem;color:#a0c4d8;">
                    Sensor deviation exceeds {"2.5σ critical threshold" if risk=="CRITICAL"
                    else "1.5σ warning threshold"}. Inspect sensor and engine subsystem.
                </span>
            </div>
            """, unsafe_allow_html=True)


def page_rul(models, cycle, sensors):
    st.markdown('<div class="page-title">◉  RUL FORECASTING</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">REMAINING USEFUL LIFE · DEGRADATION CURVE · PREDICTIVE TIMELINE</div>',
                unsafe_allow_html=True)

    if models is None:
        st.warning("Dataset not found."); return

    pred_rul, conf, fail_prob, *_ = predict_rul(models, cycle, sensors)
    status, color = engine_status(pred_rul, fail_prob)

    st.plotly_chart(rul_forecast_chart(pred_rul or 0, fail_prob), width="stretch")

    # ── Degradation simulation
    st.markdown("#### ◈  Engine Degradation Simulation")
    cycles_range = np.arange(1, 301)
    rul_sim = np.maximum(0, RUL_CLIP - np.interp(cycles_range, [1, 300], [0, 130]))
    fail_sim = np.minimum(100, np.interp(cycles_range, [1, 300], [0, 100]))

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=cycles_range, y=rul_sim, mode="lines",
        name="Simulated RUL", line=dict(color="#00d4ff", width=2.5),
        fill="tozeroy", fillcolor="rgba(0,212,255,0.06)"
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=cycles_range, y=fail_sim, mode="lines",
        name="Failure Probability (%)", line=dict(color="#ff3355", width=2, dash="dot"),
    ), secondary_y=True)
    fig.add_vline(x=cycle, line=dict(color="#00ff88", width=2, dash="dash"),
                  annotation_text=f"NOW (C{cycle})", annotation_font_color="#00ff88")
    fig.update_layout(**PLOTLY_LAYOUT,
                      title=dict(text="◈  FULL ENGINE DEGRADATION CURVE",
                                 font=dict(family="Orbitron",size=13,color="#00d4ff"),x=0.02),
                      height=400)
    fig.update_yaxes(title_text="RUL (cycles)", secondary_y=False,
                     gridcolor="rgba(0,212,255,0.07)")
    fig.update_yaxes(title_text="Failure Probability (%)", secondary_y=True,
                     gridcolor="rgba(255,51,85,0.05)")
    st.plotly_chart(fig, width="stretch")

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Current RUL",       f"{pred_rul:.0f} cycles")
    k2.metric("Fail Probability",  f"{fail_prob:.1f}%")
    eta_cycles = max(0, int(pred_rul or 0))
    k3.metric("Est. Failure Cycle",f"{cycle + eta_cycles}")
    k4.metric("Engine Status",     status)


def page_xai(models, cycle, sensors):
    st.markdown('<div class="page-title">◉  EXPLAINABLE AI (SHAP)</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">FEATURE IMPORTANCE · SHAP VALUES · MODEL INTERPRETABILITY</div>',
                unsafe_allow_html=True)

    if models is None:
        st.warning("Dataset not found."); return

    # ── Feature importance (always available)
    st.plotly_chart(feature_importance_chart(models["rf"], models["feat_cols"]),
                    width="stretch")

    # ── SHAP (if available)
    if HAS_SHAP:
        st.markdown("#### ◈  SHAP Feature Attribution")
        with st.spinner("Computing SHAP values..."):
            try:
                explainer  = shap.TreeExplainer(models["rf"])
                shap_vals  = explainer.shap_values(models["X_te_s"][:50])
                mean_shap  = np.abs(shap_vals).mean(axis=0)
                top_n = 12
                idx   = np.argsort(mean_shap)[-top_n:]
                labels= [models["feat_cols"][i] for i in idx]
                vals  = mean_shap[idx]

                fig = go.Figure(go.Bar(
                    x=vals, y=labels, orientation="h",
                    marker=dict(color=["#00d4ff" if v > vals.mean() else "#4a7a9b" for v in vals],
                                line=dict(color="#00d4ff", width=0.5)),
                ))
                fig = styled_fig(fig, "◈  SHAP MEAN ABSOLUTE VALUES (Test Set)", h=420)
                st.plotly_chart(fig, width="stretch")

                # Waterfall for single prediction
                pred_rul, conf, fail_prob, vec_s, feat_cols = predict_rul(models, cycle, sensors)
                sv_single = explainer.shap_values(vec_s)[0]
                top_idx   = np.argsort(np.abs(sv_single))[-10:]
                wf_labels = [feat_cols[i] for i in top_idx]
                wf_vals   = sv_single[top_idx]

                fig2 = go.Figure(go.Waterfall(
                    x=wf_labels,
                    y=wf_vals,
                    measure=["relative"] * len(wf_vals),
                    connector=dict(line=dict(color="rgba(0,212,255,0.3)", width=1.5)),
                    increasing=dict(marker=dict(color="#00ff88")),
                    decreasing=dict(marker=dict(color="#ff3355")),
                    totals=dict(marker=dict(color="#00d4ff")),
                ))
                fig2 = styled_fig(fig2, "◈  SHAP WATERFALL — CURRENT PREDICTION", h=380)
                st.plotly_chart(fig2, width="stretch")
            except Exception as e:
                st.info(f"SHAP computation note: {e}")
    else:
        st.info("Install SHAP for full explainability: `pip install shap`")
        st.markdown("Feature importance from Random Forest is shown above as an alternative.")

    # ── Model comparison bars
    st.markdown("#### ◈  Model Performance Comparison")
    fig = go.Figure(go.Bar(
        x=["MAE", "RMSE"],
        y=[models["mae"], models["rmse"]],
        marker=dict(color=["#00d4ff","#00ff88"],
                    line=dict(color=["#00d4ff","#00ff88"], width=2)),
        text=[f"{models['mae']:.2f}", f"{models['rmse']:.2f}"],
        textposition="outside", textfont=dict(family="Share Tech Mono")
    ))
    fig = styled_fig(fig, "◈  ENSEMBLE ERROR METRICS", h=280)
    st.plotly_chart(fig, width="stretch")


def page_historical(models):
    st.markdown('<div class="page-title">◉  HISTORICAL ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">TRAINING DATA ANALYSIS · ENGINE FLEET INSIGHTS</div>',
                unsafe_allow_html=True)

    if models is None:
        st.warning("Dataset not found."); return

    train_df = models["train_df"]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(rul_distribution_chart(train_df), width="stretch")
    with c2:
        # Engine lifecycle scatter
        last_cycles = train_df.groupby("engine_id")["cycle"].max().reset_index()
        fig = go.Figure(go.Scatter(
            x=last_cycles["engine_id"], y=last_cycles["cycle"],
            mode="markers",
            marker=dict(
                color=last_cycles["cycle"],
                colorscale=[[0,"#00ff88"],[0.5,"#ffaa00"],[1,"#ff3355"]],
                size=8, showscale=True,
                colorbar=dict(title="Cycles",tickfont=dict(family="Share Tech Mono"))
            ),
            hovertemplate="Engine %{x}: %{y} cycles<extra></extra>"
        ))
        st.plotly_chart(styled_fig(fig, "◈  ENGINE FLEET LIFECYCLE", h=320),
                        width="stretch")

    # ── Sensor trends over training
    st.markdown("#### ◈  Average Sensor Degradation Trend")
    avg_trend = train_df.groupby("cycle")[GOOD_SENSORS[:6]].mean().reset_index()
    fig = go.Figure()
    COLORS = ["#00d4ff","#00ff88","#ffaa00","#ff3355","#cc66ff","#ff9944"]
    for i, s in enumerate(GOOD_SENSORS[:6]):
        norm = (avg_trend[s] - avg_trend[s].min()) / (avg_trend[s].max() - avg_trend[s].min() + 1e-9)
        fig.add_trace(go.Scatter(
            x=avg_trend["cycle"], y=norm,
            mode="lines", name=SENSOR_LABELS.get(s,s),
            line=dict(color=COLORS[i], width=2)
        ))
    st.plotly_chart(styled_fig(fig, "◈  NORMALISED SENSOR DEGRADATION (Fleet Average)", h=400),
                    width="stretch")

    # Model comparison
    st.plotly_chart(model_perf_chart(models["y_test"], models["pred_rf"],
                                     models["pred_gb"], models["pred_ens"]),
                    width="stretch")


def page_correlation(models):
    st.markdown('<div class="page-title">◉  CORRELATION ANALYSIS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">SENSOR RELATIONSHIP MATRIX · FEATURE DEPENDENCIES</div>',
                unsafe_allow_html=True)

    if models is None:
        st.warning("Dataset not found."); return

    train_df = models["train_df"]
    st.plotly_chart(correlation_heatmap(train_df), width="stretch")

    # ── RUL vs key sensors
    st.markdown("#### ◈  RUL vs Sensor Scatter")
    cols_sel = st.columns(2)
    avail = GOOD_SENSORS[:8]
    with cols_sel[0]:
        s_x = st.selectbox("X Sensor", avail, index=0)
    with cols_sel[1]:
        s_y = st.selectbox("Y Sensor", avail, index=1)

    sample = train_df.sample(min(2000, len(train_df)), random_state=42)
    fig = go.Figure(go.Scatter(
        x=sample[s_x], y=sample[s_y],
        mode="markers",
        marker=dict(
            color=sample["RUL"],
            colorscale=[[0,"#ff3355"],[0.5,"#ffaa00"],[1,"#00ff88"]],
            size=4, opacity=0.6, showscale=True,
            colorbar=dict(title="RUL", tickfont=dict(family="Share Tech Mono"))
        ),
        hovertemplate=f"{s_x}: %{{x}}<br>{s_y}: %{{y}}<br>RUL: %{{marker.color}}<extra></extra>"
    ))
    fig.update_xaxes(title_text=SENSOR_LABELS.get(s_x, s_x))
    fig.update_yaxes(title_text=SENSOR_LABELS.get(s_y, s_y))
    st.plotly_chart(styled_fig(fig, f"◈  {s_x} vs {s_y} (coloured by RUL)", h=420),
                    width="stretch")


def page_alerts(models, cycle, sensors):
    st.markdown('<div class="page-title">◉  ALERTS & NOTIFICATIONS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">SMART ALERT SYSTEM · REAL-TIME WARNINGS · NOTIFICATION CENTER</div>',
                unsafe_allow_html=True)

    if models:
        pred_rul, conf, fail_prob, *_ = predict_rul(models, cycle, sensors)
        status, color = engine_status(pred_rul, fail_prob)
    else:
        pred_rul, fail_prob, status = None, 0, "UNKNOWN"

    # ── Active alerts
    alerts = []
    live_df = simulated_live_data(cycle, sensors, n=60)
    for s in GOOD_SENSORS:
        if s not in live_df.columns: continue
        col = live_df[s]
        mu, sigma = col.mean(), col.std() + 1e-9
        z = abs((col.iloc[-1] - mu) / sigma)
        if z > 2.5:
            alerts.append(dict(sensor=s, z=z, level="CRITICAL",
                               msg=f"Sensor {s} deviating {z:.1f}σ from mean. Check immediately."))
        elif z > 1.5:
            alerts.append(dict(sensor=s, z=z, level="WARNING",
                               msg=f"Sensor {s} showing {z:.1f}σ deviation. Monitor closely."))

    if pred_rul and pred_rul < 20:
        alerts.insert(0, dict(sensor="ENSEMBLE MODEL", z=99, level="CRITICAL",
                               msg=f"Engine RUL critically low: {pred_rul:.0f} cycles. Initiate emergency maintenance."))
    elif pred_rul and pred_rul < 50:
        alerts.insert(0, dict(sensor="ENSEMBLE MODEL", z=50, level="WARNING",
                               msg=f"Engine RUL approaching threshold: {pred_rul:.0f} cycles. Schedule maintenance."))

    # Alert summary metrics
    critical_n = sum(1 for a in alerts if a["level"]=="CRITICAL")
    warning_n  = sum(1 for a in alerts if a["level"]=="WARNING")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🔴 Critical Alerts", critical_n)
    m2.metric("🟡 Warning Alerts",  warning_n)
    m3.metric("🟢 System Status",   status)
    m4.metric("📋 Total Alerts",    len(alerts))

    if not alerts:
        st.markdown("""
        <div class="alert-ok">
            <b style="color:#00ff88;font-family:Orbitron;">✓ ALL SYSTEMS NOMINAL</b><br>
            <span style="font-family:Share Tech Mono;font-size:0.8rem;">
                No active alerts. Engine operating within normal parameters.
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("#### ⚡  Active Alerts")
        for a in sorted(alerts, key=lambda x: -x["z"]):
            cls   = "alert-critical" if a["level"]=="CRITICAL" else "alert-warning"
            color = "#ff3355"        if a["level"]=="CRITICAL" else "#ffaa00"
            st.markdown(f"""
            <div class="{cls}">
                <b style="color:{color};font-family:Share Tech Mono;">
                    [{a['level']}] {a['sensor']}
                </b>
                <br><span style="font-size:0.82rem;">{a['msg']}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── Alert history simulation
    st.markdown("#### ◈  Alert History (Last 24h Simulation)")
    now = datetime.datetime.utcnow()
    history = []
    for i in range(12):
        t = now - datetime.timedelta(hours=random.uniform(0.5, 23))
        lvl = random.choice(["CRITICAL","WARNING","INFO","INFO"])
        sensor = random.choice(GOOD_SENSORS)
        history.append(dict(
            time=t.strftime("%H:%M UTC"),
            level=lvl, sensor=sensor,
            message=f"Sensor {sensor} anomaly detected" if lvl!="INFO"
                    else f"Routine check passed for {sensor}"
        ))
    history.sort(key=lambda x: x["time"], reverse=True)

    for h in history[:8]:
        col = "#ff3355" if h["level"]=="CRITICAL" else ("#ffaa00" if h["level"]=="WARNING" else "#00ff88")
        st.markdown(f"""
        <div style="display:flex;gap:1rem;align-items:center;padding:0.5rem 0;
                    border-bottom:1px solid rgba(0,212,255,0.08);">
            <span style="font-family:Share Tech Mono;font-size:0.7rem;color:#4a7a9b;min-width:70px;">
                {h['time']}</span>
            <span style="background:{col}22;border:1px solid {col}44;border-radius:4px;
                         padding:1px 8px;font-size:0.65rem;font-family:Share Tech Mono;
                         color:{col};min-width:60px;text-align:center;">{h['level']}</span>
            <span style="font-size:0.8rem;color:#a0c4d8;">{h['message']}</span>
        </div>
        """, unsafe_allow_html=True)


def page_settings(models):
    st.markdown('<div class="page-title">◉  SYSTEM SETTINGS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">CONFIGURATION · MODEL INFO · DATASET STATUS</div>',
                unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["⚙️  Configuration", "🔬  Model Info", "📁  Data Status"])

    with tab1:
        st.markdown("#### Dashboard Configuration")
        c1, c2 = st.columns(2)
        with c1:
            st.slider("Warning RUL Threshold",  10, 100, 50, key="warn_thresh")
            st.slider("Critical RUL Threshold", 5,  50,  20, key="crit_thresh")
            st.slider("Z-Score Warning Level",  1.0, 3.0, 1.5, step=0.1, key="z_warn")
        with c2:
            st.slider("Z-Score Critical Level", 1.5, 4.0, 2.5, step=0.1, key="z_crit")
            st.slider("Live Data Window (cycles)", 20, 100, 60, key="live_window")
            st.selectbox("RUL Clip Value", [100, 125, 150], index=1, key="rul_clip_setting")

        st.markdown("#### Notification Settings")
        st.toggle("Enable Critical Alerts", value=True)
        st.toggle("Enable Warning Alerts",  value=True)
        st.toggle("Enable Email Alerts",    value=False)

    with tab2:
        if models:
            st.markdown("#### Ensemble Model Architecture")
            info = {
                "Random Forest": f"120 trees, max_depth=18, w={models['w_rf']:.3f}",
                "XGBoost/GB":    f"250 estimators, lr=0.05, max_depth=6, w={models['w_gb']:.3f}",
                "Ensemble MAE":  f"{models['mae']:.2f} cycles",
                "Ensemble RMSE": f"{models['rmse']:.2f} cycles",
                "R² Score":      f"{models['r2']:.4f}",
                "Features":      f"{len(models['feat_cols'])} (base + rolling)",
                "SHAP Support":  "Yes" if HAS_SHAP else "No (install shap)",
                "XGBoost":       "Active" if HAS_XGB else "Not installed",
            }
            for k, v in info.items():
                st.markdown(f"""
                <div style="display:flex;justify-content:space-between;padding:0.4rem 0;
                            border-bottom:1px solid rgba(0,212,255,0.08);">
                    <span style="font-family:Share Tech Mono;color:#4a7a9b;font-size:0.8rem;">{k}</span>
                    <span style="font-family:Share Tech Mono;color:#00d4ff;font-size:0.8rem;">{v}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Load dataset to view model info.")

    with tab3:
        st.markdown("#### Dataset File Status")
        files = (
            [f"train_FD00{i}.txt" for i in range(1,5)] +
            [f"test_FD00{i}.txt"  for i in range(1,5)] +
            [f"RUL_FD00{i}.txt"   for i in range(1,5)]
        )
        for f in files:
            exists = os.path.exists(os.path.join(DATA_PATH, f))
            icon   = "✅" if exists else "❌"
            color  = "#00ff88" if exists else "#ff3355"
            st.markdown(f"""
            <div style="font-family:Share Tech Mono;font-size:0.75rem;color:{color};
                        padding:0.25rem 0;">{icon}  {f}</div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    subset, cycle = sidebar()

    # ── Load models (cached — runs once)
    with st.spinner("🔄  Loading data & training ensemble model..."):
        models = train_models(subset)

    # ── Default sensors from session state
    if "sensors_state" not in st.session_state:
        st.session_state.sensors_state = DEFAULT_SENSORS.copy()
    sensors = st.session_state.sensors_state

    # ── Route to page
    page = st.session_state.get("page", "overview")

    if page == "overview":
        page_overview(models, cycle, sensors)
    elif page == "sensors":
        page_sensors(cycle, sensors)
    elif page == "prediction":
        page_prediction(models, cycle, sensors)
    elif page == "anomaly":
        page_anomaly(cycle, sensors)
    elif page == "rul":
        page_rul(models, cycle, sensors)
    elif page == "xai":
        page_xai(models, cycle, sensors)
    elif page == "historical":
        page_historical(models)
    elif page == "correlation":
        page_correlation(models)
    elif page == "alerts":
        page_alerts(models, cycle, sensors)
    elif page == "settings":
        page_settings(models)

    # ── Footer
    st.markdown("""
    <hr style="border-color:rgba(0,212,255,0.1);margin-top:2rem;">
    <div style="text-align:center;font-family:Share Tech Mono;font-size:0.6rem;
                color:#4a7a9b;padding-bottom:1rem;">
        AERO-SENTINEL ● NASA CMAPSS ● Predictive Maintenance Platform
        ● Random Forest + XGBoost Ensemble ● Built with Streamlit + Plotly
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()