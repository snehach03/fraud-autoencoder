# Fraud Detection using TensorFlow Autoencoders

This project implements an unsupervised anomaly detection system to detect fraudulent credit card transactions using a Deep Learning Autoencoder.

## 📌 Overview

Fraudulent transactions are rare (imbalanced data). Traditional classification often fails because the model doesn't see enough fraud cases. This project uses an **Autoencoder**, which learns the "normal" pattern of transactions. When a transaction deviates significantly from this pattern (high reconstruction error), it is flagged as fraud.

## 🚀 Features

- **Unsupervised Learning**: No need for labeled fraud data during training.
- **Deep Autoencoder Architecture**: Encoder-Decoder structure to capture latent representations.
- **Anomaly Scoring**: Uses Mean Squared Error (MSE) as a fraud score.
- **Modular Design**: Separates data loading, model architecture, and execution scripts for production readiness.
- **Comprehensive Evaluation**: Includes Precision-Recall, F1-Score, ROC-AUC, and Confusion Matrix.

## 🛠️ Setup and Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/fraud-autoencoder.git
cd fraud-autoencoder
```

### 2. Install Dependencies
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

### 3. Get the Dataset
The project uses the **Credit Card Fraud Detection** dataset from Kaggle.
1. Download the dataset from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud).
2. Place the `creditcard.csv` file inside the `data/` directory of this project.
   ```bash
   mkdir -p data
   mv ~/Downloads/creditcard.csv data/
   ```

## 🏃 How to Run

### Option A: Research/Exploration (Notebook)
Start Jupyter Notebook and open `fraud_autoencoder.ipynb` for a step-by-step guide.

### Option B: Production Pipeline (Scripts)
1. **Train the model**:
   ```bash
   python train.py
   ```
   This will load the data, train the Autoencoder, evaluate it, and save the model, scaler, and threshold to the `models/` directory.

2. **Run Inference**:
   ```bash
   python predict.py
   ```
   This demonstrates how to load the saved model and predict if a new transaction is fraudulent.

## 📐 Model Architecture

The Autoencoder consists of two main parts:
- **Encoder**: Compresses the input features into a smaller, lower-dimensional latent space.
- **Decoder**: Reconstructs the original input features from the latent representation.

**Architecture Detail:**
- Input Layer $\rightarrow$ Dense(16, ReLU) $\rightarrow$ Dense(8, ReLU) $\rightarrow$ Dense(4, ReLU) [Bottleneck] $\rightarrow$ Dense(8, ReLU) $\rightarrow$ Dense(16, ReLU) $\rightarrow$ Dense(InputDim, Linear)

## 📊 Evaluation Strategy

The model is trained **only on normal transactions**. 
- **Threshold**: We set a threshold based on the $95^{th}$ percentile of reconstruction errors on the training set.
- **Detection**: If $\text{MSE}(\text{Input}, \text{Reconstructed}) > \text{Threshold} \implies \text{Fraud}$.

## 📜 License
MIT License. See `LICENSE` for details.
