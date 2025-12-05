# KNN Breast Cancer Diagnosis Project

This project implements a Machine Learning solution for Breast Cancer diagnosis using K-Nearest Neighbors (KNN). It includes a FastAPI backend and a Streamlit frontend.

## Project Structure
- `data/`: Contains the dataset (`KNNAlgorithmDataset.csv`).
- `models/`: Stores trained model artifacts (`knn_model.pkl`, `scaler.pkl`, etc.).
- `notebooks/`: Jupyter notebooks for EDA and experimentation.
- `src/`: Source code for training, backend, and frontend.

## Requirements
- Python 3.8+
- Dependencies listed in `requirements.txt`

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Model
Train the model to generate artifacts in the `models/` directory.
```bash
python src/train.py
```

### 2. Start the Backend API
Run the FastAPI server.
```bash
uvicorn src.backend:app --reload
```
API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Start the Frontend UI
Run the Streamlit application.
```bash
streamlit run src/frontend.py
```
Access the app at [http://localhost:8501](http://localhost:8501)
