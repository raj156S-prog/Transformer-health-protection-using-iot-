import os
import sqlite3
from datetime import datetime, timezone

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "transformer_telemetry.csv")
MODEL_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "transformer_health_model.joblib")
DB_PATH = os.path.join(ROOT, "telemetry.db")
FEATURES = ["temperature_c", "voltage_v", "current_a", "oil_level_pct", "vibration_g"]

st.set_page_config(page_title="Transformer Health Prediction", page_icon="⚡", layout="wide")

def make_demo_dataset():
    import random
    random.seed(42)
    rows = []
    for _ in range(3000):
        temp = random.uniform(35, 105)
        voltage = random.uniform(185, 260)
        current = random.uniform(0.5, 15)
        oil = random.uniform(10, 100)
        vibration = random.uniform(0.02, 2.5)
        score = int(temp > 85) + int(voltage < 200 or voltage > 250) + int(current > 10) + int(oil < 30) + int(vibration > 1.5)
        label = "CRITICAL" if score >= 3 else ("WARNING" if score >= 1 else "HEALTHY")
        rows.append([round(temp, 2), round(voltage, 2), round(current, 2), round(oil, 2), round(vibration, 3), label])
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    pd.DataFrame(rows, columns=FEATURES + ["health_status"]).to_csv(DATA_PATH, index=False)

def load_or_train_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH), "Loaded saved model."
    if not os.path.exists(DATA_PATH):
        make_demo_dataset()
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES], df["health_status"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    score = accuracy_score(y_test, clf.predict(X_test))
    joblib.dump(clf, MODEL_PATH)
    return clf, f"Model trained automatically from the included SYNTHETIC demo dataset. Hold-out accuracy on synthetic data: {score:.3f}."

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
            temperature_c REAL, voltage_v REAL, current_a REAL,
            oil_level_pct REAL, vibration_g REAL, health_status TEXT,
            model_confidence REAL, alerts TEXT
        )""")

def get_alerts(row):
    alerts = []
    if row["temperature_c"] >= 85: alerts.append("High temperature (illustrative threshold)")
    if row["voltage_v"] < 200 or row["voltage_v"] > 250: alerts.append("Voltage outside demo range")
    if row["current_a"] > 10: alerts.append("High current (illustrative threshold)")
    if row["oil_level_pct"] < 30: alerts.append("Low oil level (illustrative threshold)")
    if row["vibration_g"] > 1.5: alerts.append("High vibration (illustrative threshold)")
    return alerts

def save_reading(row, status, confidence, alerts):
    stamp = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""INSERT INTO telemetry
        (timestamp, temperature_c, voltage_v, current_a, oil_level_pct,
         vibration_g, health_status, model_confidence, alerts)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (stamp, row["temperature_c"], row["voltage_v"], row["current_a"],
         row["oil_level_pct"], row["vibration_g"], status, confidence,
         "; ".join(alerts) if alerts else "No threshold alerts"))
    return stamp

@st.cache_resource
def get_model():
    return load_or_train_model()

init_db()
try:
    model, model_message = get_model()
except Exception as exc:
    st.error(f"Could not load/train the ML model: {exc}")
    st.info("Check that requirements.txt and data/transformer_telemetry.csv are included in your GitHub repository.")
    st.stop()

st.title("⚡ Transformer Health Prediction Using IoT Telemetry")
st.caption("Student project prototype | Shivam Kumar Verma | Roll No. 2300320210051")
st.info(model_message)

with st.sidebar:
    st.header("Telemetry input")
    temperature = st.number_input("Temperature (°C)", min_value=-20.0, max_value=180.0, value=55.0, step=1.0)
    voltage = st.number_input("Voltage (V)", min_value=0.0, max_value=500.0, value=230.0, step=1.0)
    current = st.number_input("Current (A)", min_value=0.0, max_value=1000.0, value=4.0, step=0.5)
    oil = st.number_input("Oil level (%)", min_value=0.0, max_value=100.0, value=90.0, step=1.0)
    vibration = st.number_input("Vibration (g)", min_value=0.0, max_value=20.0, value=0.2, step=0.05)
    predict_button = st.button("Analyze transformer health", type="primary", use_container_width=True)
    demo_button = st.button("Generate demo reading", use_container_width=True)

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if predict_button or demo_button:
    if demo_button:
        import random
        row = {
            "temperature_c": round(random.uniform(40, 96), 1),
            "voltage_v": round(random.uniform(195, 255), 1),
            "current_a": round(random.uniform(1, 13), 2),
            "oil_level_pct": round(random.uniform(18, 100), 1),
            "vibration_g": round(random.uniform(0.05, 2.0), 2),
        }
    else:
        row = {
            "temperature_c": temperature,
            "voltage_v": voltage,
            "current_a": current,
            "oil_level_pct": oil,
            "vibration_g": vibration,
        }
    sample = pd.DataFrame([[row[k] for k in FEATURES]], columns=FEATURES)
    status = str(model.predict(sample)[0])
    confidence = float(max(model.predict_proba(sample)[0]))
    alerts = get_alerts(row)
    timestamp = save_reading(row, status, confidence, alerts)
    st.session_state.last_result = {
        "row": row, "status": status, "confidence": confidence,
        "alerts": alerts, "timestamp": timestamp
    }

result = st.session_state.last_result
if result:
    st.subheader("Latest health assessment")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted condition", result["status"])
    c2.metric("Model confidence", f"{result['confidence']*100:.1f}%")
    c3.metric("Temperature", f"{result['row']['temperature_c']:.1f} °C")
    st.caption("Model confidence is not a calibrated probability of transformer failure.")
    vals = result["row"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Voltage", f"{vals['voltage_v']:.1f} V")
    m2.metric("Current", f"{vals['current_a']:.2f} A")
    m3.metric("Oil level", f"{vals['oil_level_pct']:.1f}%")
    m4.metric("Vibration", f"{vals['vibration_g']:.2f} g")
    if result["alerts"]:
        st.warning("Alerts: " + " | ".join(result["alerts"]))
    else:
        st.success("No illustrative threshold alerts.")
    st.caption("Recorded at: " + result["timestamp"])
else:
    st.subheader("Enter telemetry")
    st.write("Use the sidebar to enter readings, then select **Analyze transformer health**.")

st.divider()
st.subheader("Recent telemetry history")
with sqlite3.connect(DB_PATH) as con:
    history = pd.read_sql_query("SELECT * FROM telemetry ORDER BY id DESC LIMIT 30", con)
if history.empty:
    st.write("No readings saved yet.")
else:
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button("Download telemetry history CSV", history.to_csv(index=False), "transformer_telemetry_history.csv", "text/csv")

with st.expander("About this student prototype and safety"):
    st.write("""
    - The included training data is synthetic demonstration data generated from illustrative rules. It is not measured transformer data.
    - Accuracy calculated on this synthetic data is not evidence of real-world predictive performance.
    - Threshold alerts are illustrative and are not universal transformer operating limits.
    - This app is not a certified protection relay or diagnostic system.
    - Never connect ESP32 GPIO or hobby sensors directly to mains or transformer terminals. Use appropriately rated galvanically isolated measurement equipment and qualified supervision.
    """)
