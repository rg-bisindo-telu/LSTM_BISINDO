from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pickle
import os

# Init Flask
app = Flask(__name__)

# Load model & label encoder
model = tf.keras.models.load_model('models/model.keras')
with open('models/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Konfigurasi
SEQUENCE_LENGTH = 30
sequence = []
threshold = 0.8
latest_prediction = {"gesture": "-", "confidence": 0.0}

# Init MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# Ekstrak fitur (sesuai saat training)
def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility]
                     for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(132)
    face = np.array([[res.x, res.y, res.z]
                     for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(1404)
    lh = np.array([[res.x, res.y, res.z]
                   for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(63)
    rh = np.array([[res.x, res.y, res.z]
                   for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(63)
    return np.concatenate([pose, face, lh, rh])

# Stream kamera + prediksi
def generate():
    global sequence, latest_prediction

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = holistic.process(image_rgb)

            # Draw landmark
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # Ekstraksi keypoint & prediksi
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-SEQUENCE_LENGTH:]

            if len(sequence) == SEQUENCE_LENGTH:
                res = model.predict(np.expand_dims(sequence, axis=0))[0]
                if np.max(res) > threshold:
                    gesture = le.classes_[np.argmax(res)]
                    conf = float(np.max(res))
                    latest_prediction = {"gesture": gesture, "confidence": conf}
                    cv2.putText(image, f'{gesture} ({conf:.2f})', (10, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            # menampilkan frame
            _, buffer = cv2.imencode('.jpg', image)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# ========== ROUTES ==========

@app.route('/')
def index():
    """Menampilkan halaman utama (beranda)."""
    return render_template('index.html')

@app.route('/belajar')
def belajar():
    """Menampilkan halaman belajar kosa kata."""
    return render_template('blive.html')

@app.route('/live')
def live_translation():
    """Menampilkan halaman terjemahan live."""
    return render_template('live.html')

@app.route('/video')
def video():
    """Stream feed dari kamera."""
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/prediction')
def prediction():
    """Menyediakan data prediksi gesture."""
    return jsonify(latest_prediction)

# Run
if __name__ == '__main__':
    app.run(debug=True)
