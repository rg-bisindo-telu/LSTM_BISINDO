import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, mean_squared_error, roc_auc_score, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load model dan encoder
model = load_model('models/model.keras')
with open('models/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Load X_val dan y_val
X_val = np.load('models/X_val.npy')
y_val = np.load('models/y_val.npy')

# Prediksi
y_pred = model.predict(X_val)
y_pred_labels = np.argmax(y_pred, axis=1)
y_true_labels = np.argmax(y_val, axis=1)

# 1. **Akurasi (Accuracy)**
accuracy = np.mean(y_pred_labels == y_true_labels)
print(f"Akurasi: {accuracy:.4f}")

# 2. **Loss**
loss = model.evaluate(X_val, y_val, verbose=0)
print(f"Loss: {loss[0]:.4f}")  

# 3. **Precision, Recall, dan F1-Score**
precision, recall, f1, _ = precision_recall_fscore_support(y_true_labels, y_pred_labels, average='weighted')
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")


cm = confusion_matrix(y_true_labels, y_pred_labels)
print(f"Confusion Matrix:\n{cm}")

plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.tight_layout()
plt.show()

# 5. **Mean Squared Error (MSE) - untuk regresi**
# Jika tugas model adalah regresi, kamu bisa menggunakan MSE seperti berikut:
mse = mean_squared_error(y_true_labels, y_pred_labels)
print(f"MSE: {mse:.4f}")

# 6. **AUC-ROC** (Area Under the Curve - Receiver Operating Characteristic) untuk klasifikasi biner
if len(np.unique(y_true_labels)) == 2:  # Jika masalah klasifikasi biner
    auc = roc_auc_score(y_true_labels, y_pred[:, 1])  # y_pred[:, 1] untuk probabilitas kelas positif
    print(f"AUC-ROC: {auc:.4f}")

# 7. **Top-k Accuracy**
# Top-5 Accuracy digunakan sebagai contoh
top_k_accuracy = top_k_accuracy_score(y_true_labels, y_pred, k=5)
print(f"Top-5 Accuracy: {top_k_accuracy:.4f}")
