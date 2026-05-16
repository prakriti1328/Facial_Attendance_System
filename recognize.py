import argparse
import json
from datetime import date
from pathlib import Path

import cv2

from database import get_student, save_attendance
from face_utils import MODEL_FILE, cut_face, find_face, get_face_detector, get_recognizer


LABELS_FILE = Path("labels.json")


def load_names():
    if not LABELS_FILE.exists():
        return {}

    labels = json.loads(LABELS_FILE.read_text())
    names = {}

    for name, student_id in labels.items():
        names[student_id] = name

    return names


parser = argparse.ArgumentParser()
parser.add_argument("--list-known", action="store_true")
parser.add_argument("--mark-attendance", action="store_true")
parser.add_argument("--threshold", type=float, default=70)
args = parser.parse_args()

known_names = load_names()

if args.list_known:
    print(json.dumps(known_names, indent=2))
    raise SystemExit

if not MODEL_FILE.exists():
    raise RuntimeError("Train the model first.")

recognizer = get_recognizer()
recognizer.read(str(MODEL_FILE))

detector = get_face_detector()
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Camera is not opening.")

while True:
    success, frame = camera.read()
    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_box = find_face(gray, detector)

    if face_box is not None:
        x, y, w, h = face_box
        face = cut_face(gray, face_box)
        student_id, score = recognizer.predict(face)

        if score < args.threshold:
            name = known_names.get(student_id, "Known")
            text = f"{name} ({score:.1f})"
            color = (0, 255, 0)

            if args.mark_attendance:
                student = get_student(student_id)
                if student is not None:
                    saved = save_attendance(student_id, student["class_name"], date.today().isoformat(), score)
                    text = name + (" marked" if saved else " already marked")
        else:
            text = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    else:
        cv2.putText(frame, "No face found", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Recognize Face - Press q to stop", frame)
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
