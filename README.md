# Vendor Invoice Intelligence System

An AI-powered system designed to streamline and automate vendor invoice management. This project includes machine learning models for predicting freight costs and flagging anomalous or problematic invoices.

## Project Structure

- **`app.py`**: Main application script (likely the web interface/API).
- **`Freight_cost_prediction/`**: Code for preprocessing data, training, and evaluating the freight cost prediction model.
- **`Invoice_flagging/`**: Code for preprocessing data, training, and evaluating the invoice flagging model.
- **`inference/`**: Scripts (`predict_freight.py`, `predict_invoice_flag.py`) used to run predictions using the trained models.
- **`models/`**: Saved machine learning models (`.pkl` files) and scalers.
- **`Notebooks/`**: Jupyter notebooks containing exploratory data analysis (EDA) and initial model development.

## Features

- **Freight Cost Prediction**: Uses historical data to accurately estimate freight costs for invoices.
- **Invoice Flagging**: Automatically identifies and flags invoices that require manual review based on anomalies or specific criteria.

## Setup and Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Ronittaur/Vendor_Invoice_Intelligence.git
   cd "Vendor_Invoice_Intelligence"
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure you have your `requirements.txt` file configured with the necessary libraries like scikit-learn, pandas, joblib, etc.)*

3. Run the application:
   ```bash
   python app.py
   ```

## Usage

You can run predictions using the inference scripts. For example:
```bash
python inference/predict_freight.py
```
