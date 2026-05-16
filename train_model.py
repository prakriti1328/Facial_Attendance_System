import json

import cv2
import numpy as np

from database import get_students
from face_utils import DATASET_DIR, MODEL_FILE, TRAINER_DIR, get_recognizer


images = []
ids = []

if not DATASET_DIR.exists():
    raise RuntimeError("No dataset folder found. Capture faces first.")

for folder in DATASET_DIR.iterdir():
    if folder.is_dir() and folder.name.isdigit():
        student_id = int(folder.name)

        for image_file in folder.glob("*.jpg"):
            image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)

            if image is not None:
                images.append(image)
                ids.append(student_id)

if len(images) == 0:
    raise RuntimeError("No face images found.")

recognizer = get_recognizer()
recognizer.train(images, np.array(ids))

TRAINER_DIR.mkdir(exist_ok=True)
recognizer.write(str(MODEL_FILE))

labels = {}
for student in get_students():
    labels[student["name"]] = student["id"]

if len(labels) > 0:
    with open("labels.json", "w") as file:
        json.dump(labels, file, indent=2)

print("Training completed.")
print("Total images:", len(images))
print("Model saved at:", MODEL_FILE)
