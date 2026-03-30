import joblib
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "predict_flag_invoice.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

def load_model(model_path: str = MODEL_PATH):
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model

def predict_invoice_flag(input_data):
    model = load_model()
    scaler = joblib.load(SCALER_PATH)

    input_df = pd.DataFrame(input_data)[FEATURES]
    input_scaled = scaler.transform(input_df)

    input_df['Predicted_Flag'] = model.predict(input_scaled)
    return input_df

if __name__ == "__main__":

    sample_data = {
        "invoice_quantity":    [100,  50,  200, 10],
        "invoice_dollars":     [18500, 9000, 3000, 200],
        "Freight":             [150,  80,  200,  20],
        "total_item_quantity": [95,   48,  210,   9],
        "total_item_dollars":  [18000, 9100, 2800, 195]
    }

    prediction = predict_invoice_flag(sample_data)
    print(prediction)