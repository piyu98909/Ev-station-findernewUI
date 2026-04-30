from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load models & data
knn = joblib.load("knn_model.pkl")
df = joblib.load("ev_data.pkl")
charging_model = joblib.load("charging_time_model.pkl")

@app.route("/")
def home():
    return "EVFinder API is running!"

@app.route("/nearest_station")
def nearest_station():
    lat = float(request.args.get("lat"))
    lon = float(request.args.get("lon"))

    user = np.radians([[lat, lon]])
    distances, indices = knn.kneighbors(user, n_neighbors=5)

    results = df.iloc[indices[0]].copy()
    results["distance_km"] = distances[0] * 6371

    return jsonify(
        results[[
            "name", "city", "latitude", "longitude", "distance_km"
        ]].to_dict(orient="records")
    )

@app.route("/predict_charging_time", methods=["POST"])
def predict_charging_time():
    data = request.json

    input_data = [[
        data["battery_capacity"],
        data["current_battery"],
        data["target_battery"],
        data["charger_power"]
    ]]

    time_minutes = charging_model.predict(input_data)[0]

    return jsonify({
        "estimated_charging_time_min": round(time_minutes, 1)
    })

if __name__ == "__main__":
    app.run(debug=True)