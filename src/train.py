import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os

# Paths (Relative to src/ directory execution or project root? Assuming run from project root ideally, 
# but let's make it robust using __file__)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "KNNAlgorithmDataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Ensure models directory exists
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Data Loading
try:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
        
    df = pd.read_csv(DATA_PATH)
    print("Data loaded successfully.")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

# 2. Preprocessing
try:
    df.drop(["id", "Unnamed: 32"], axis=1, inplace=True, errors="ignore")
    
    # Save the columns order for inference
    feature_columns = [col for col in df.columns if col != 'diagnosis']
    joblib.dump(feature_columns, os.path.join(MODELS_DIR, 'feature_columns.pkl'))
    
    le = LabelEncoder()
    df["diagnosis"] = le.fit_transform(df["diagnosis"])
    joblib.dump(le.classes_, os.path.join(MODELS_DIR, 'target_classes.pkl'))

    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    # Save the scaler
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
    
    print("Preprocessing completed.")
except Exception as e:
    print(f"Error in preprocessing: {e}")
    exit()

# 3. Model Training
try:
    param_grid = {
        "n_neighbors": [3, 5, 7, 9],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    }
    
    grid_search = GridSearchCV(
        KNeighborsClassifier(), param_grid, cv=3, scoring="accuracy"
    )
    grid_search.fit(X_train_scaled, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best Params: {grid_search.best_params_}")
    print(f"Best Score: {grid_search.best_score_}")
    
    # Save the best model
    joblib.dump(best_model, os.path.join(MODELS_DIR, 'knn_model.pkl'))
    print(f"Model and artifacts saved to {MODELS_DIR}")

except Exception as e:
    print(f"Error in model training: {e}")
    exit()
