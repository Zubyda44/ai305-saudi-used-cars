"""Flask API for the AI305 Saudi used cars project (Task 4).

Routes
------
GET  /health           -> {"status": "ok"}
POST /predict_price    -> predicted price in SAR (best regression model, Task 2)
POST /predict_options  -> predicted Options class + probability of each class
                          (best classification model, Task 3)

The saved models are complete scikit-learn pipelines: they contain the
imputation, scaling and one-hot encoding, so the API only has to pass the
raw feature values as a one-row DataFrame.
"""
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

# ---------------------------------------------------------------------------
# Logging: write to standard output, so the messages appear in `docker logs`
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("car-api")

# ---------------------------------------------------------------------------
# Load the models and their description files ONCE, when the app starts
# ---------------------------------------------------------------------------
# app/app.py -> the project folder is one level up; models/ is next to app/
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

price_model = joblib.load(MODEL_DIR / "best_regressor.joblib")
options_model = joblib.load(MODEL_DIR / "best_classifier_options.joblib")

with open(MODEL_DIR / "regressor_info.json", encoding="utf-8") as f:
    regressor_info = json.load(f)
with open(MODEL_DIR / "classifier_info.json", encoding="utf-8") as f:
    options_info = json.load(f)["Options"]

MAX_MILEAGE = regressor_info["row_rules"]["max_mileage"]   # 1,000,000 km

# Feature lists in the order the models were trained with: [(name, type), ...]
PRICE_FEATURES = [(f["name"], f["type"]) for f in regressor_info["features"]]
OPTIONS_FEATURES = [(f["name"], f["type"]) for f in options_info["features"]]

# Numeric fields that may be null (sent as JSON null = missing value).
# Engine_Size is often missing in the data; for the classifier, a price that
# is not given ("negotiable") must be sent as null, never as 0.
PRICE_NULLABLE = {"Engine_Size"}
OPTIONS_NULLABLE = {"Engine_Size", "Price"}

log.info("Models loaded: price model = %s, options model = %s",
         regressor_info["model"], options_info["model"])

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
class InputError(Exception):
    """Raised when the request body is not valid (-> HTTP 400)."""


def validate(payload, features, nullable, categories):
    """Check the JSON body and return (one-row DataFrame, list of warnings).

    Rules:
    - the body must be a JSON object containing every feature
    - numeric features must be numbers (null only where allowed)
    - categorical features must be non-empty strings
    - Mileage must be between 0 and 1,000,000 km (same rule as in training)
    Unknown categories are accepted (the model puts them in its
    "infrequent" group), but a warning is returned.
    """
    if not isinstance(payload, dict):
        raise InputError("The request body must be a JSON object.")

    missing = [name for name, _ in features if name not in payload]
    if missing:
        raise InputError(f"Missing field(s): {', '.join(missing)}")

    row, warnings = {}, []
    for name, kind in features:
        value = payload[name]

        if kind == "numeric":
            if value is None:
                if name not in nullable:
                    raise InputError(f"Field '{name}' must not be null.")
            # bool is a subclass of int in Python, so exclude it explicitly
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InputError(f"Field '{name}' must be a number, got {type(value).__name__}.")
            elif value < 0:
                raise InputError(f"Field '{name}' must not be negative.")
        else:  # categorical
            if not isinstance(value, str) or not value.strip():
                raise InputError(f"Field '{name}' must be a non-empty string.")
            value = value.strip()
            if value not in categories.get(name, []):
                warnings.append(f"'{value}' was not seen in training for '{name}'; "
                                "it is treated as a rare category.")
        row[name] = value

    if row["Mileage"] > MAX_MILEAGE:
        raise InputError(f"Field 'Mileage' must be at most {MAX_MILEAGE:,} km.")

    extra = sorted(set(payload) - {name for name, _ in features})
    if extra:
        warnings.append(f"Ignored unknown field(s): {', '.join(extra)}")

    # One-row DataFrame with the columns in training order. Numeric columns
    # are converted to float, so a null (None) becomes NaN, which the
    # model's imputer fills in.
    X = pd.DataFrame([row], columns=[name for name, _ in features])
    numeric_columns = [name for name, kind in features if kind == "numeric"]
    X[numeric_columns] = X[numeric_columns].astype(float)
    return X, warnings


@app.after_request
def allow_browser_demo(response):
    """CORS headers, so the live-demo form in our presentation (an HTML file
    opened directly in the browser) is allowed to call the API and read the
    answer. The API is public and read-only, so allowing any origin is fine."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.errorhandler(InputError)
def handle_input_error(error):
    log.warning("400 Bad Request on %s: %s", request.path, error)
    return jsonify({"error": str(error)}), 400


def read_json():
    """Parse the request body as JSON (400 if it is not valid JSON)."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise InputError("The request body must be valid JSON "
                         "(and use Content-Type: application/json).")
    log.info("Request %s: %s", request.path, payload)
    return payload


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict_price")
def predict_price():
    X, warnings = validate(read_json(), PRICE_FEATURES, PRICE_NULLABLE,
                           regressor_info["categories"])
    price = float(price_model.predict(X)[0])
    result = {"predicted_price_sar": round(price, 0)}
    if warnings:
        result["warnings"] = warnings
    log.info("Prediction /predict_price: %.0f SAR", price)
    return jsonify(result)


@app.post("/predict_options")
def predict_options():
    payload = read_json()
    if isinstance(payload, dict) and payload.get("Price") == 0:
        raise InputError("Price 0 means 'no price given'; send \"Price\": null instead.")
    X, warnings = validate(payload, OPTIONS_FEATURES, OPTIONS_NULLABLE,
                           options_info["categories"])

    predicted = options_model.predict(X)[0]
    probabilities = options_model.predict_proba(X)[0]
    result = {
        "predicted_options": predicted,
        "probabilities": {cls: round(float(p), 3)
                          for cls, p in zip(options_model.classes_, probabilities)},
    }
    if warnings:
        result["warnings"] = warnings
    log.info("Prediction /predict_options: %s %s", predicted, result["probabilities"])
    return jsonify(result)


if __name__ == "__main__":
    # Local testing only (python app/app.py). In Docker, gunicorn runs the app.
    app.run(host="0.0.0.0", port=5000)
