import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

dataset_path = "dataset"
IMG_SIZE = 160

X = []
y = []
labels = {}
label_id = 0

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    labels[label_id] = person

    for image_name in os.listdir(person_path):
        img = cv2.imread(os.path.join(person_path, image_name))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        X.append(img)
        y.append(label_id)

    label_id += 1

X = np.array(X) / 255.0
y = np.array(y)

# Build CNN
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(160,160,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(labels), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X, y, epochs=10, batch_size=16)

model.save("face_model.h5")

print("Model trained and saved.")
