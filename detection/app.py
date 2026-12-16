"""
Small web app for the detection ensemble.

Run from the repo root:  python -m detection.app
Then open http://localhost:5001
"""
import traceback

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from .exoplanet_ensemble import HERE, METRICS_DIR
from .model import DetectionModel

app = Flask(__name__, static_folder=str(HERE / "static"))
MODEL = None


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    if "features" not in data:
        return jsonify({"error": "Missing 'features' in request body."}), 400
    try:
        p = float(MODEL.score(data["features"])[0])
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    return jsonify({
        "prediction": "Planet" if p >= 0.5 else "Non-Planet",
        "confidence": round(max(p, 1 - p), 4),
        "prob_planet": round(p, 4),
        "prob_non_planet": round(1 - p, 4),
        "model": "Stacking Ensemble",
    })


@app.route("/api/metrics")
def metrics():
    """Scores saved by the benchmark, read from metrics/."""
    table = pd.read_csv(METRICS_DIR / "kepler_cv_metrics.csv", index_col="model")
    cm = pd.read_csv(METRICS_DIR / "kepler_confusion_matrix.csv", index_col=0)
    return jsonify({
        "model_metrics": table.to_dict("index"),
        "feature_importance": MODEL.importance,
        "confusion_matrix": cm.values.tolist(),
    })


@app.route("/api/health")
def health():
    return jsonify({"status": "ready", "features": MODEL.features})


if __name__ == "__main__":
    MODEL = DetectionModel.load("kepler")
    print("Open http://localhost:5001")
    app.run(host="127.0.0.1", port=5001)
