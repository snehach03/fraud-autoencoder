import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(filepath):
    """
    Loads credit card data and prepares training/testing sets for an autoencoder.
    Returns training data (normal only), and test sets (split by class).
    """
    df = pd.read_csv(filepath)

    # Separate Normal and Fraudulent transactions
    df_normal = df[df['Class'] == 0]
    df_fraud = df[df['Class'] == 1]

    X_normal = df_normal.drop(['Class'], axis=1)
    X_fraud = df_fraud.drop(['Class'], axis=1)

    # Scaling
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)
    X_fraud_scaled = scaler.transform(X_fraud)

    # Split normal data into training and testing
    X_train, X_test_normal = train_test_split(X_normal_scaled, test_size=0.2, random_state=42)

    return X_train, X_test_normal, X_fraud_scaled, scaler
