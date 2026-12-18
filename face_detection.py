import cv2
import numpy as np
import tensorflow as tf
import os

# ===== CONFIG =====
CAMERA_INDEX = 0
FRAME_WIDTH = 480
FRAME_HEIGHT = 360
DETECTION_SKIP = 3
CONF_THRESHOLD = 0.75
# ==================

# Load trained model
model = tf.keras.models.load_model("face_model.h5")

# Load labels
dataset_path = "dataset"
labels = os.listdir(dataset_path)

# Haar for face detection (fast)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

frame_count = 0
name_cache = "Detecting..."

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_count += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        if frame_count % DETECTION_SKIP == 0:

            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (160, 160))
            face = face / 255.0
            face = np.reshape(face, (1,160,160,3))

            prediction = model.predict(face, verbose=0)

            class_id = np.argmax(prediction)
            confidence = np.max(prediction)

            if confidence > CONF_THRESHOLD:
                name_cache = labels[class_id]
            else:
                name_cache = "Unknown"

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name_cache, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0,255,0), 2)

    cv2.imshow("Fast Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
