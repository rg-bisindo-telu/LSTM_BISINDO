# train.py

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import pickle

from utils import load_landmark_dataset
from config import EPOCHS, BATCH_SIZE, LEARNING_RATE, MODEL_PATH

# Load dataset
print("[INFO] Loading dataset...")
X, y, le = load_landmark_dataset()
print(f"[INFO] Dataset shape: {X.shape}, Labels shape: {y.shape}")

# Cek distribusi label
label_indices = np.argmax(y, axis=1)
unique, counts = np.unique(label_indices, return_counts=True)
print("[INFO] Distribusi label (jumlah sample per kelas):")
for u, c in zip(unique, counts):
    print(f"  Label {u} → {c} samples")

# Stratified split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=label_indices, random_state=42
)

# Build LSTM model
print("[INFO] Building model...")
model = Sequential([
    LSTM(64, return_sequences=True, activation='relu', input_shape=(X.shape[1], X.shape[2])),
    Dropout(0.3),
    BatchNormalization(),

    LSTM(128, return_sequences=False, activation='relu'),
    Dropout(0.3),
    BatchNormalization(),

    Dense(64, activation='relu'),
    Dense(y.shape[1], activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

# Callbacks
callbacks = [
    EarlyStopping(patience=10, restore_best_weights=True),
    ModelCheckpoint(MODEL_PATH, save_best_only=True)
]

# Train the model
print("[INFO] Starting training...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks
)

# Save label encoder
with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("[INFO] Training complete. Model and encoder saved.")

# Simpan X_val dan y_val
np.save('models/X_val.npy', X_val)
np.save('models/y_val.npy', y_val)
