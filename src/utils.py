import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score

def calculate_reconstruction_error(model, data):
    reconstructions = model.predict(data)
    mse = np.mean(np.power(data - reconstructions, 2), axis=1)
    return mse

def evaluate_model(model, X_test_normal, X_test_fraud, threshold):
    """
    Evaluates the model using a reconstruction error threshold.
    """
    error_normal = calculate_reconstruction_error(model, X_test_normal)
    error_fraud = calculate_reconstruction_error(model, X_test_fraud)

    X_combined = np.vstack([X_test_normal, X_test_fraud])
    y_combined = np.concatenate([np.zeros(len(X_test_normal)), np.ones(len(X_test_fraud))])

    errors_combined = calculate_reconstruction_error(model, X_combined)
    predictions = (errors_combined > threshold).astype(int)

    metrics = {
        "precision": precision_score(y_combined, predictions),
        "recall": recall_score(y_combined, predictions),
        "f1": f1_score(y_combined, predictions),
        "roc_auc": roc_auc_score(y_combined, errors_combined)
    }

    return metrics, confusion_matrix(y_combined, predictions)
