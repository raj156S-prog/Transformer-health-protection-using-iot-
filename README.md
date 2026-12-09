# Transformer Health Prediction Using IoT Telemetry

**Student:** Shivam Kumar Verma  
**Roll No.:** 2300320210051

A student prototype demonstrating transformer-condition monitoring using telemetry, a Random Forest classifier, Flask APIs, SQLite history and a browser dashboard.

## Features
- Receives temperature, voltage, current, oil-level and vibration readings.
- Classifies sample conditions as HEALTHY, WARNING or CRITICAL.
- Stores telemetry in SQLite.
- Displays latest readings and recent history.
- Includes an ESP32 firmware template and synthetic demo dataset.

## Important scope and safety
The included CSV is **synthetic demonstration data**, not measured transformer data. Its labels are generated from illustrative thresholds. Model performance on it is not evidence of real-world predictive accuracy. Do not use this prototype for protection, switching, isolation, or maintenance decisions on energized equipment. Never connect an ESP32 or hobby sensor directly to mains or a distribution transformer. Use a supervised, properly rated and galvanically isolated measurement interface, or demonstrate using a safe low-voltage isolated trainer. A qualified electrical engineer must approve any real installation.

## Setup (Windows / VS Code)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
python app.py
```
Open http://127.0.0.1:5000

## Test the API
```bash
curl -X POST http://127.0.0.1:5000/api/telemetry ^
-H "Content-Type: application/json" ^
-d "{\"temperature_c\":55,\"voltage_v\":230,\"current_a\":4,\"oil_level_pct\":90,\"vibration_g\":0.2}"
```
Use the **Generate demo reading** button in the dashboard to create a synthetic reading.

## ESP32
Open `firmware/esp32_telemetry_template.ino` in Arduino IDE. Install the OneWire and DallasTemperature libraries. Set Wi-Fi credentials and the computer's LAN IP. The sketch is a template: voltage/current/oil/vibration channels require suitable calibrated sensors and safe isolated interfaces. ADC conversion constants are placeholders and must be calibrated.

## API endpoints
- `POST /api/telemetry`
- `GET /api/latest`
- `GET /api/history`
- `POST /api/demo`

## Suggested GitHub repository files
Commit the complete project folder. Do not commit `.venv/`, `__pycache__/`, `telemetry.db`, or personal Wi-Fi credentials.
