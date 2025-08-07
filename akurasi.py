import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder

# 1. Load Model dan Data
model = load_model('models/model.keras')
with open('models/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

X_val = np.load('models/X_val.npy')
y_val = np.load('models/y_val.npy')

# 2. Persiapan Label
# Cek apakah y_val one-hot encoded atau label biasa
if y_val.ndim > 1 and y_val.shape[1] > 1:
    y_true_labels = np.argmax(y_val, axis=1)
else:
    y_true_labels = y_val.flatten()  # Pastikan bentuknya 1D

# 3. Prediksi Model
y_pred = model.predict(X_val)
y_pred_labels = np.argmax(y_pred, axis=1)

# 4. Evaluasi Keseluruhan
print("\n=== EVALUASI MODEL ===")
print(f"Akurasi Global: {np.mean(y_true_labels == y_pred_labels):.2%}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true_labels, y_pred_labels, target_names=le.classes_))

# 5. Akurasi per Kelas
class_stats = defaultdict(lambda: {'correct': 0, 'total': 0})

for true, pred in zip(y_true_labels, y_pred_labels):
    class_stats[true]['total'] += 1
    if true == pred:
        class_stats[true]['correct'] += 1

print("\n=== AKURASI PER KELAS ===")
for class_id in sorted(class_stats.keys()):
    stats = class_stats[class_id]
    accuracy = stats['correct'] / stats['total']
    class_name = le.inverse_transform([class_id])[0]
    print(f"{class_name:<15}: {accuracy:.2%} ({stats['correct']}/{stats['total']})")

# 6. Visualisasi Akurasi per Kelas
plt.figure(figsize=(14, 7))
accuracies = []
class_names = []

for class_id in sorted(class_stats.keys()):
    stats = class_stats[class_id]
    accuracies.append(stats['correct'] / stats['total'])
    class_names.append(le.inverse_transform([class_id])[0])

bars = plt.bar(class_names, accuracies, color='dodgerblue')
plt.title('Akurasi Prediksi per Kata/Kelas', fontsize=14, pad=20)
plt.xlabel('Kelas/Kata', fontsize=12, labelpad=10)
plt.ylabel('Akurasi', fontsize=12, labelpad=10)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(fontsize=10)
plt.ylim(0, 1.15)

# Tambahkan nilai persentase di atas bar
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, acc + 0.02, 
             f'{acc:.1%}', ha='center', va='bottom', fontsize=10)

plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('akurasi_per_kelas.png', dpi=300, bbox_inches='tight')
plt.show()

# 7. Confusion Matrix
cm = confusion_matrix(y_true_labels, y_pred_labels)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix', fontsize=14, pad=20)
plt.xlabel('Prediksi', fontsize=12)
plt.ylabel('Sebenarnya', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()