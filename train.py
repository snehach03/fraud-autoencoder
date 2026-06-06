import yaml
import pickle
import numpy as np
from src.data_loader import load_and_preprocess_data
from src.model import build_autoencoder
from src.utils import calculate_reconstruction_error, evaluate_model

def main():
    # Load Config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    print("Loading data...")
    X_train, X_test_normal, X_test_fraud, scaler = load_and_preprocess_data(config['training']['data_path'])

    print("Building model...")
    autoencoder = build_autoencoder(X_train.shape[1], config['model']['encoder_layers'])

    print("Training model...")
    autoencoder.fit(
        X_train, X_train,
        epochs=config['model']['epochs'],
        batch_size=config['model']['batch_size'],
        validation_split=config['model']['validation_split'],
        verbose=1
    )

    # Calculate threshold
    train_error = calculate_reconstruction_error(autoencoder, X_train)
    threshold = np.percentile(train_error, config['training']['threshold_percentile'])
    print(f"Fraud Detection Threshold: {threshold:.4f}")

    # Evaluate
    metrics, cm = evaluate_model(autoencoder, X_test_normal, X_test_fraud, threshold)
    print("\nEvaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("\nConfusion Matrix:\n", cm)

    # Save Model and Scaler
    autoencoder.save(config['training']['model_save_path'])
    with open(config['training']['scaler_save_path'], 'wb') as f:
        pickle.dump(scaler, f)

    # Save threshold for prediction
    with open("models/threshold.txt", "w") as f:
        f.write(str(threshold))

    print("\nModel and Scaler saved successfully!")

if __name__ == "__main__":
    main()
