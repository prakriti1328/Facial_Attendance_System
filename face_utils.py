from pathlib import Path

import cv2
import numpy as np


DATASET_DIR = Path("dataset")
TRAINER_DIR = Path("trainer")
MODEL_FILE = TRAINER_DIR / "face_model.yml"

CASCADE_FILE = Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml"


def get_face_detector():
    detector = cv2.CascadeClassifier(str(CASCADE_FILE))
    if detector.empty():
        raise RuntimeError("Face detector file was not found.")
    return detector


def get_recognizer():
    face_module = getattr(cv2, "face", None)
    if face_module is None:
        raise RuntimeError("Install opencv-contrib-python to use face recognition.")
    return face_module.LBPHFaceRecognizer_create()


def find_face(gray_image, detector):
    faces = detector.detectMultiScale(gray_image, scaleFactor=1.08, minNeighbors=4, minSize=(50, 50))

    if len(faces) == 0:
        return None

    biggest_face = max(faces, key=lambda face: face[2] * face[3])
    return biggest_face


def cut_face(gray_image, face_box):
    x, y, w, h = face_box
    face = gray_image[y : y + h, x : x + w]
    face = cv2.resize(face, (200, 200))
    face = cv2.equalizeHist(face)
    return face


def get_face_from_color_image(color_image):
    detector = get_face_detector()
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    face_box = find_face(gray, detector)

    if face_box is None:
        return None

    return cut_face(gray, face_box)


def image_bytes_to_face(image_bytes):
    data = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        return None

    return get_face_from_color_image(image)


def match_percent(score):
    # LBPH gives a distance score, not a real percentage.
    # Lower score means better match, so this converts it to a simple student-friendly percent.
    percent = 100 - (score / 2)

    if percent < 0:
        percent = 0
    if percent > 100:
        percent = 100

    return percent
