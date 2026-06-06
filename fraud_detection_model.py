import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
import pickle

def get_data(path):
    print(f"Reading {path}...")
    df = pd.read_csv(path)

    # Split into normal and fraud classes
    df_normal = df[df['Class'] == 0]
    df_fraud = df[df['Class'] == 1]

    X_normal = df_normal.drop(['Class'], axis=1)
    X_fraud = df_fraud.drop(['Class'], axis=1)

    # Scale the data - important for NN convergence
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)
    X_fraud_scaled = scaler.transform(X_fraud)

    # We only train on normal data, then test on both
    X_train, X_test_normal = train_test_split(X_normal_scaled, test_size=0.2, random_state=42)

    return X_train, X_test_normal, X_fraud_scaled, scaler

def build_model(input_dim):
    # Encoder part
    input_layer = layers.Input(shape=(input_dim,))
    x = layers.Dense(16, activation='relu')(input_layer)
    x = layers.Dense(8, activation='relu')(x)
    bottleneck = layers.Dense(4, activation='relu')(x)

    # Decoder part (mirroring the encoder)
    x = layers.Dense(8, activation='relu')(bottleneck)
    x = layers.Dense(16, activation='relu')(x)

    # No activation here because we're reconstructing scaled values (which can be negative)
    output_layer = layers.Dense(input_dim, activation=None)(x)

    model = keras.Model(inputs=input_layer, outputs=output_layer)
    model.compile(optimizer='adam', loss='mse')
    return model

def get_mse(model, data):
    # Calculate mean squared error for each sample
    reconstructions = model.predict(data, verbose=0)
    return np.mean(np.power(data - reconstructions, 2), axis=1)

def run_evaluation(model, X_test_normal, X_test_fraud, threshold):
    # Get errors for both classes
    err_normal = get_mse(model, X_test_normal)
    err_fraud = get_mse(model, X_test_fraud)

    # Plotting Distribution
    plt.figure(figsize=(10, 6))
    plt.hist(err_normal, bins=50, alpha=0.5, label='Normal', color='blue')
    plt.hist(err_fraud, bins=50, alpha=0.5, label='Fraud', color='red')
    plt.axvline(threshold, color='k', linestyle='--', label='Threshold')
    plt.title('Reconstruction Error Distribution')
    plt.xlabel('Error')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig('images/error_distribution.png')
    plt.close()

    X_combined = np.vstack([X_test_normal, X_test_fraud])
    y_combined = np.concatenate([np.zeros(len(X_test_normal)), np.ones(len(X_test_fraud))])

    # Predict fraud based on the threshold
    full_errors = get_mse(model, X_combined)
    preds = (full_errors > threshold).astype(int)

    # Plot Confusion Matrix
    cm = confusion_matrix(y_combined, preds)
    plt.figure(figsize=(6, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig('images/confusion_matrix.png')
    plt.close()

    print("\n--- Metrics ---")
    print(f"Precision: {precision_score(y_combined, preds):.4f}")
    print(f"Recall: {recall_score(y_combined, preds):.4f}")
    print(f"F1 Score: {f1_score(y_combined, preds):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_combined, full_errors):.4f}")
    print("\nConfusion Matrix:\n", cm)

def main():
    # Config
    data_path = 'data/creditcard.csv'
    model_save = 'models/fraud_autoencoder.h5'
    scaler_save = 'models/scaler.pkl'
    thresh_save = 'models/threshold.txt'

    try:
        # Prep data
        X_train, X_test_normal, X_test_fraud, scaler = get_data(data_path)

        # Model setup and training
        print("Training model...")
        model = build_model(X_train.shape[1])

        # Stop early if val_loss doesn't improve to avoid overfitting
        callback = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        model.fit(
            X_train, X_train,
            epochs=50,
            batch_size=32,
            validation_split=0.1,
            verbose=1,
            callbacks=[callback]
        )

        # Set threshold to the 95th percentile of normal training errors
        train_errors = get_mse(model, X_train)
        threshold = np.percentile(train_errors, 95)
        print(f"\nSet fraud threshold to: {threshold:.4f}")

        # Evaluate and save
        run_evaluation(model, X_test_normal, X_test_fraud, threshold)

        model.save(model_save)
        with open(scaler_save, 'wb') as f:
            pickle.dump(scaler, f)
        with open(thresh_save, 'w') as f:
            f.write(str(threshold))

        print("\nDone. Model and artifacts saved in models/ folder.")

    except FileNotFoundError:
        print(f"Missing data file at {data_path}. Please check your folders.")
    except Exception as e:
        print(f"Something went wrong: {e}")

if __name__ == "__main__":
    main()
