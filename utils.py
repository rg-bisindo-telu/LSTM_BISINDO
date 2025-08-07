# utils.py

import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from config import DATA_PATH, SEQUENCE_LENGTH

def load_landmark_dataset():
    sequences, labels = [], []
    for label in os.listdir(DATA_PATH):
        label_path = os.path.join(DATA_PATH, label)
        if not os.path.isdir(label_path):
            continue

        for seq in os.listdir(label_path):
            seq_path = os.path.join(label_path, seq)
            if not os.path.isdir(seq_path):
                continue

            sequence_data = []
            for frame_num in range(SEQUENCE_LENGTH):
                frame_path = os.path.join(seq_path, f"{frame_num}.npy")
                if os.path.exists(frame_path):
                    frame = np.load(frame_path)
                    sequence_data.append(frame)
            
            if len(sequence_data) == SEQUENCE_LENGTH:
                sequences.append(sequence_data)
                labels.append(label)

    X = np.array(sequences)
    y = np.array(labels)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_cat = to_categorical(y_encoded)

    return X, y_cat, le
