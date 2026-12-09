import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "transformer_telemetry.csv")
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["temperature_c", "voltage_v", "current_a", "oil_level_pct", "vibration_g"]
df = pd.read_csv(DATA)
X, y = df[FEATURES], df["health_status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Hold-out accuracy on SYNTHETIC demonstration data:", round(accuracy_score(y_test, pred), 4))
print(classification_report(y_test, pred, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_test, pred, labels=model.classes_))
joblib.dump(model, os.path.join(MODEL_DIR, "transformer_health_model.joblib"))
print("Saved model to models/transformer_health_model.joblib")
