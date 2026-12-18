import os
import cv2
import numpy as np

dataset_path = "dataset"
IMG_SIZE = 160

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        img = cv2.imread(image_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        cv2.imwrite(image_path, (img * 255).astype("uint8"))

print("Dataset cleaned and resized.")
