from flask import Flask, render_template, request, jsonify
import sqlite3, os, joblib
import pandas as pd
from datetime import datetime, timezone

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "telemetry.db")
MODEL_PATH = os.path.join(APP_DIR, "models", "transformer_health_model.joblib")
FEATURES = ["temperature_c", "voltage_v", "current_a", "oil_level_pct", "vibration_g"]

app = Flask(__name__)
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
            temperature_c REAL, voltage_v REAL, current_a REAL,
            oil_level_pct REAL, vibration_g REAL,
            health_status TEXT, risk_score REAL
        )""")
init_db()

def assess(payload):
    row = {k: float(payload[k]) for k in FEATURES}
    if model is not None:
        prediction = str(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
        # Probability is a model confidence indicator, not a calibrated failure probability.
        probs = model.predict_proba(pd.DataFrame([row], columns=FEATURES))[0]
        confidence = float(max(probs))
        risk = round((1-confidence)*100, 1)
    else:
        prediction, risk = "UNKNOWN", 0.0
    # Transparent rule-based safety flags supplement the ML output.
    flags = []
    if row["temperature_c"] >= 85: flags.append("High temperature")
    if row["voltage_v"] < 200 or row["voltage_v"] > 250: flags.append("Voltage outside demo range")
    if row["current_a"] > 10: flags.append("High current")
    if row["oil_level_pct"] < 30: flags.append("Low oil level")
    if row["vibration_g"] > 1.5: flags.append("High vibration")
    return row, prediction, risk, flags

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/telemetry", methods=["POST"])
def receive():
    payload = request.get_json(silent=True) or {}
    missing = [k for k in FEATURES if k not in payload]
    if missing:
        return jsonify({"error": "Missing fields", "missing": missing}), 400
    try:
        row, status, risk, flags = assess(payload)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid numeric telemetry: {exc}"}), 400
    stamp = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""INSERT INTO telemetry
        (timestamp, temperature_c, voltage_v, current_a, oil_level_pct, vibration_g, health_status, risk_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (stamp, row["temperature_c"], row["voltage_v"], row["current_a"],
         row["oil_level_pct"], row["vibration_g"], status, risk))
    return jsonify({"timestamp": stamp, "readings": row, "health_status": status,
                    "risk_score": risk, "alerts": flags})

@app.route("/api/latest")
def latest():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        item = con.execute("SELECT * FROM telemetry ORDER BY id DESC LIMIT 1").fetchone()
    return jsonify(dict(item) if item else {})

@app.route("/api/history")
def history():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM telemetry ORDER BY id DESC LIMIT 50").fetchall()
    return jsonify([dict(r) for r in rows][::-1])

@app.route("/api/demo", methods=["POST"])
def demo():
    # Demo values only; do not treat them as measurements from a real transformer.
    import random
    payload = {
        "temperature_c": round(random.uniform(40, 96), 1),
        "voltage_v": round(random.uniform(195, 255), 1),
        "current_a": round(random.uniform(1, 13), 2),
        "oil_level_pct": round(random.uniform(18, 100), 1),
        "vibration_g": round(random.uniform(0.05, 2.0), 2)
    }
    row, status, risk, flags = assess(payload)
    stamp = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""INSERT INTO telemetry
        (timestamp, temperature_c, voltage_v, current_a, oil_level_pct, vibration_g, health_status, risk_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (stamp, row["temperature_c"], row["voltage_v"], row["current_a"],
         row["oil_level_pct"], row["vibration_g"], status, risk))
    return jsonify({"timestamp": stamp, "readings": row, "health_status": status,
                    "risk_score": risk, "alerts": flags, "demo": True})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
