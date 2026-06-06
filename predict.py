import yaml
import pickle
import numpy as np
import tensorflow as tf
from src.utils import calculate_reconstruction_error

def predict_fraud(data_point):
    # Load Config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Load Scaler
    with open(config['training']['scaler_save_path'], 'rb') as f:
        scaler = pickle.load(f)

    # Load Model
    model = tf.keras.models.load_model(config['training']['model_save_path'])

    # Load Threshold
    with open("models/threshold.txt", "r") as f:
        threshold = float(f.read())

    # Preprocess input
    data_scaled = scaler.transform(data_point)

    # Get reconstruction error
    error = calculate_reconstruction_error(model, data_scaled)

    is_fraud = error > threshold
    return is_fraud, error

if __name__ == "__main__":
    # Example usage with dummy data (replace with real transaction)
    # The input should be a numpy array matching the features of creditcard.csv
    dummy_transaction = np.random.randn(1, 30) # 30 features
    fraud_status, score = predict_fraud(dummy_transaction)
    print(f"Fraud detected: {fraud_status[0]} | Score: {score[0]:.4f}")
