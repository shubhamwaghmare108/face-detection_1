import cv2
import os
import time
from mtcnn import MTCNN

# CONFIG
ip_address = "10.153.9.188"
max_images = 200
capture_interval = 0.7
min_face_size = 80

person_name = input("Enter person name: ")
dataset_path = "dataset"
save_path = os.path.join(dataset_path, person_name)

if not os.path.exists(save_path):
    os.makedirs(save_path)

detector = MTCNN()
cap = cv2.VideoCapture(0)

count = 0
last_capture_time = 0

print("Move head slowly. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No frame received")
        break

    frame = cv2.resize(frame, (640, 480))
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb_frame)

    if len(faces) == 1:
        x, y, w, h = faces[0]['box']

        if w < min_face_size or h < min_face_size:
            continue

        face = frame[y:y+h, x:x+w]

        current_time = time.time()

        if current_time - last_capture_time > capture_interval:
            face = cv2.resize(face, (160, 160))
            count += 1
            cv2.imwrite(f"{save_path}/{count}.jpg", face)
            print("Saved:", count)
            last_capture_time = current_time

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("MTCNN Dataset Builder", frame)

    if cv2.waitKey(1) & 0xFF == ord("q") or count >= max_images:
        break

cap.release()
cv2.destroyAllWindows()

print(f"{count} images saved.")
