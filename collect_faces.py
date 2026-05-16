import argparse
import json
import time
from pathlib import Path

import cv2

from face_utils import DATASET_DIR, cut_face, find_face, get_face_detector


LABELS_FILE = Path("labels.json")


def load_labels():
    if LABELS_FILE.exists():
        return json.loads(LABELS_FILE.read_text())
    return {}


def save_labels(labels):
    LABELS_FILE.write_text(json.dumps(labels, indent=2))


def get_student_id(name, labels):
    if name not in labels:
        labels[name] = len(labels) + 1
        save_labels(labels)
    return labels[name]


parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--samples", type=int, default=80)
args = parser.parse_args()

labels = load_labels()
student_id = get_student_id(args.name, labels)

student_folder = DATASET_DIR / str(student_id)
student_folder.mkdir(parents=True, exist_ok=True)

detector = get_face_detector()
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Camera is not opening.")

count = 0

while count < args.samples:
    success, frame = camera.read()
    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_box = find_face(gray, detector)

    if face_box is not None:
        x, y, w, h = face_box
        face = cut_face(gray, face_box)
        count += 1

        cv2.imwrite(str(student_folder / f"{count}.jpg"), face)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"Saved {count}/{args.samples}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        time.sleep(0.12)
    else:
        cv2.putText(frame, "No face found", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Collect Faces - Press q to stop", frame)
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Saved", count, "face images for", args.name)
