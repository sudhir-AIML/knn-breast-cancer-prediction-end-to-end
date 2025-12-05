import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

# Initialize FastAPI app
app = FastAPI(
    title="Breast Cancer Prediction API",
    description="API to serve the KNN model for Breast Cancer Diagnosis",
    version="1.0.0",
)

# Load Model Artifacts
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "knn_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
TARGET_CLASSES_PATH = os.path.join(MODELS_DIR, "target_classes.pkl")
FEATURE_COLUMNS_PATH = os.path.join(MODELS_DIR, "feature_columns.pkl")

model = None
scaler = None
target_classes = None
feature_columns = None


@app.on_event("startup")
def load_artifacts():
    global model, scaler, target_classes, feature_columns
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            print(f"Loaded model from {MODEL_PATH}")
        else:
            print(f"Warning: {MODEL_PATH} not found.")

        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
            print(f"Loaded scaler from {SCALER_PATH}")

        if os.path.exists(TARGET_CLASSES_PATH):
            target_classes = joblib.load(TARGET_CLASSES_PATH)
        else:
            target_classes = ["Benign", "Malignant"]

        if os.path.exists(FEATURE_COLUMNS_PATH):
            feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

    except Exception as e:
        print(f"Error loading artifacts: {e}")


# Define Input Schema (Assuming same schema as before)
class BreastCancerData(BaseModel):
    radius_mean: float
    texture_mean: float
    perimeter_mean: float
    area_mean: float
    smoothness_mean: float
    compactness_mean: float
    concavity_mean: float
    concave_points_mean: float
    symmetry_mean: float
    fractal_dimension_mean: float
    radius_se: float
    texture_se: float
    perimeter_se: float
    area_se: float
    smoothness_se: float
    compactness_se: float
    concavity_se: float
    concave_points_se: float
    symmetry_se: float
    fractal_dimension_se: float
    radius_worst: float
    texture_worst: float
    perimeter_worst: float
    area_worst: float
    smoothness_worst: float
    compactness_worst: float
    concavity_worst: float
    concave_points_worst: float
    symmetry_worst: float
    fractal_dimension_worst: float


@app.get("/")
def home():
    return {"message": "Breast Cancer Prediction API is running."}


@app.post("/predict")
def predict(data: BreastCancerData):
    if not model or not scaler:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        input_data = [
            data.radius_mean,
            data.texture_mean,
            data.perimeter_mean,
            data.area_mean,
            data.smoothness_mean,
            data.compactness_mean,
            data.concavity_mean,
            data.concave_points_mean,
            data.symmetry_mean,
            data.fractal_dimension_mean,
            data.radius_se,
            data.texture_se,
            data.perimeter_se,
            data.area_se,
            data.smoothness_se,
            data.compactness_se,
            data.concavity_se,
            data.concave_points_se,
            data.symmetry_se,
            data.fractal_dimension_se,
            data.radius_worst,
            data.texture_worst,
            data.perimeter_worst,
            data.area_worst,
            data.smoothness_worst,
            data.compactness_worst,
            data.concavity_worst,
            data.concave_points_worst,
            data.symmetry_worst,
            data.fractal_dimension_worst,
        ]

        input_array = np.array(input_data).reshape(1, -1)
        scaled_input = scaler.transform(input_array)
        prediction = model.predict(scaled_input)

        result_class = prediction[0]
        result_label = "Unknown"

        if isinstance(target_classes, (list, np.ndarray)):
            if result_class < len(target_classes):
                raw_label = target_classes[result_class]
                # Normalize label
                if raw_label in ["B", "Benign", 0]:
                    result_label = "Benign"
                elif raw_label in ["M", "Malignant", 1]:
                    result_label = "Malignant"
                else:
                    result_label = str(raw_label)
        else:
            result_label = str(result_class)

        return {"prediction": int(result_class), "label": result_label}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
