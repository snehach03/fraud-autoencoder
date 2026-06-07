# fraud_detection_final.py

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import warnings, os
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ── 1. LOAD ──────────────────────────────────────────────
df = pd.read_csv('data/creditcard.csv')   # ← change path
X  = df.drop('Class', axis=1).values
y  = df['Class'].values

# ── 2. SCALE ─────────────────────────────────────────────
scaler = RobustScaler()
X_sc   = scaler.fit_transform(X)

# ── 3. STRATIFIED 70/15/15 SPLIT ─────────────────────────
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X_sc, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)

# ── 4. SMOTE-STYLE AUGMENTATION (train only, no leakage) ─
np.random.seed(42)
X_fraud  = X_tr[y_tr == 1]
X_normal = X_tr[y_tr == 0]

N_SYNTH = 600
synthetic = []
for _ in range(N_SYNTH):
    i, j  = np.random.choice(len(X_fraud), 2, replace=True)
    alpha = np.random.uniform(0.2, 0.8)
    s     = alpha * X_fraud[i] + (1 - alpha) * X_fraud[j]
    s    += np.random.normal(0, 0.15, s.shape)   # noise prevents memorisation
    synthetic.append(s)

X_bal = np.vstack([X_normal, np.array(synthetic)])
y_bal = np.concatenate([np.zeros(len(X_normal)), np.ones(N_SYNTH)])
shuf  = np.random.permutation(len(X_bal))
X_bal, y_bal = X_bal[shuf], y_bal[shuf]

# ── 5. BUILD REGULARISED DNN ──────────────────────────────
inp = layers.Input(shape=(X_sc.shape[1],))

x = layers.Dense(128, kernel_regularizer=regularizers.l2(2e-4))(inp)
x = layers.BatchNormalization()(x)
x = layers.Activation('relu')(x)
x = layers.Dropout(0.45)(x)          # heavier dropout near input

x = layers.Dense(64, kernel_regularizer=regularizers.l2(2e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Activation('relu')(x)
x = layers.Dropout(0.40)(x)

x = layers.Dense(32, kernel_regularizer=regularizers.l2(2e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Activation('relu')(x)
x = layers.Dropout(0.35)(x)

x   = layers.Dense(16, activation='relu')(x)
out = layers.Dense(1,  activation='sigmoid')(x)

model = keras.Model(inp, out)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ── 6. TRAIN ─────────────────────────────────────────────
history = model.fit(
    X_bal, y_bal,
    epochs=150,
    batch_size=64,
    validation_data=(X_val, y_val),   # real val data, no leakage
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=20, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=8, min_lr=1e-7)
    ]
)

# ── 7. THRESHOLD TUNING on val set ───────────────────────
val_probs = model.predict(X_val, verbose=0).flatten()
best_t, best_f1 = 0.5, 0.0

for t in np.linspace(0.05, 0.95, 2000):
    p  = (val_probs > t).astype(int)
    if p.sum() == 0:
        continue
    pr = precision_score(y_val, p, zero_division=0)
    f1 = f1_score(y_val, p, zero_division=0)
    if pr >= 0.75 and f1 > best_f1:
        best_f1, best_t = f1, t

# ── 8. EVALUATE on held-out test set ─────────────────────
te_probs = model.predict(X_te, verbose=0).flatten()
te_preds  = (te_probs > best_t).astype(int)

print(f"\nAccuracy  : {accuracy_score(y_te, te_preds)*100:.2f}%")
print(f"Precision : {precision_score(y_te, te_preds, zero_division=0)*100:.2f}%")
print(f"Recall    : {recall_score(y_te, te_preds, zero_division=0)*100:.2f}%")
print(f"F1        : {f1_score(y_te, te_preds, zero_division=0)*100:.2f}%")
print(f"ROC AUC   : {roc_auc_score(y_te, te_probs):.4f}")
print(confusion_matrix(y_te, te_preds))
print(classification_report(y_te, te_preds, target_names=['Normal','Fraud']))
