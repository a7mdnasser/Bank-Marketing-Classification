from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_final_model.joblib"

THRESHOLD = 0.20

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    return model

def predict(model, customer_data):
    probabilities = model.predict_proba(customer_data)[:, 1]

    predictions = (probabilities >= THRESHOLD).astype(int)

    results = pd.DataFrame({
        "Subscription Probability": probabilities,
        "Prediction": predictions
    })

    results["Prediction"] = results["Prediction"].map({
        0: "no",
        1: "yes"
    })

    return results
