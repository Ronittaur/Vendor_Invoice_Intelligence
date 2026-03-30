import joblib
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "predict_freight_model.pkl")


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained freight cost prediction model.
    """
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model


def predict_freight_cost(input_data):
    """
    Predict freight cost for new vendor invoices.
    
    Parameters
    ----------
    input_data : dict
    
    Returns
    -------
    pd.DataFrame with predicted freight cost
    """    
    model = load_model()
    # The model was trained only on "Dollars" feature. Filter input accordingly.
    input_df = pd.DataFrame(input_data)[["Dollars"]]
    input_df['Predicted_Freight'] = model.predict(input_df).round()
    return input_df

if __name__ == "__main__":
    
    # Example inference run (matching app.py input format)
    sample_data = {
        "Quantity": [1200, 500],
        "Dollars": [18500, 9000]
    }
    prediction = predict_freight_cost(sample_data)
    print(prediction)