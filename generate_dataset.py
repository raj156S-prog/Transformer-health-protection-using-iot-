"""Generate a clearly labelled synthetic dataset for software demonstration.
Replace with validated field/lab data before making engineering claims."""
import os, random
import pandas as pd

random.seed(42)
rows = []
for _ in range(3000):
    temp = random.uniform(35, 105)
    voltage = random.uniform(185, 260)
    current = random.uniform(0.5, 15)
    oil = random.uniform(10, 100)
    vibration = random.uniform(0.02, 2.5)
    score = 0
    score += temp > 85
    score += voltage < 200 or voltage > 250
    score += current > 10
    score += oil < 30
    score += vibration > 1.5
    status = "CRITICAL" if score >= 3 else ("WARNING" if score >= 1 else "HEALTHY")
    rows.append([round(temp,2), round(voltage,2), round(current,2),
                 round(oil,2), round(vibration,3), status])
out = os.path.join(os.path.dirname(__file__), "data", "transformer_telemetry.csv")
pd.DataFrame(rows, columns=["temperature_c","voltage_v","current_a",
    "oil_level_pct","vibration_g","health_status"]).to_csv(out, index=False)
print("Created synthetic demo dataset:", out)
