import base64
import json
import shutil
import threading
import webbrowser
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, flash, redirect, render_template, request, session, url_for

from database import (
    account_exists,
    create_student,
    create_tables,
    delete_student,
    get_student,
    get_student_attendance,
    get_students,
    login_student,
    save_attendance,
)
from face_utils import DATASET_DIR, MODEL_FILE, TRAINER_DIR, get_recognizer, image_bytes_to_face, match_percent


app = Flask(__name__)
app.secret_key = "face-attendance-secret-key"
LABELS_FILE = Path("labels.json")


def get_image_bytes(data_url):
    if "," not in data_url:
        return None

    header, data = data_url.split(",", 1)
    return base64.b64decode(data)


def train_model():
    images = []
    ids = []

    if not DATASET_DIR.exists():
        return False

    for folder in DATASET_DIR.iterdir():
        if folder.is_dir() and folder.name.isdigit():
            student_id = int(folder.name)

            for image_file in folder.glob("*.jpg"):
                image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    images.append(image)
                    ids.append(student_id)

    if len(images) == 0:
        return False

    recognizer = get_recognizer()
    recognizer.train(images, np.array(ids))

    TRAINER_DIR.mkdir(exist_ok=True)
    recognizer.write(str(MODEL_FILE))

    labels = {}
    for student in get_students():
        labels[student["name"]] = student["id"]
    LABELS_FILE.write_text(json.dumps(labels, indent=2), encoding="utf-8")

    return True


def save_student_face(student_id, face):
    folder = DATASET_DIR / str(student_id)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "face.jpg"), face)
    cv2.imwrite(str(folder / "face_flip.jpg"), cv2.flip(face, 1))
    cv2.imwrite(str(folder / "face_bright.jpg"), cv2.convertScaleAbs(face, alpha=1.1, beta=10))
    cv2.imwrite(str(folder / "face_dark.jpg"), cv2.convertScaleAbs(face, alpha=0.9, beta=-10))


def check_face(student_id, data_url):
    image_bytes = get_image_bytes(data_url)
    if image_bytes is None:
        return False, 0

    current_face = image_bytes_to_face(image_bytes)
    if current_face is None:
        return False, 0

    face_folder = DATASET_DIR / str(student_id)
    saved_face_files = list(face_folder.glob("*.jpg"))

    if len(saved_face_files) == 0:
        return False, 0

    saved_faces = []
    saved_ids = []

    for face_file in saved_face_files:
        saved_face = cv2.imread(str(face_file), cv2.IMREAD_GRAYSCALE)
        if saved_face is not None:
            saved_faces.append(saved_face)
            saved_ids.append(int(student_id))

    if len(saved_faces) == 0:
        return False, 0

    recognizer = get_recognizer()
    recognizer.train(saved_faces, np.array(saved_ids))
    predicted_id, score = recognizer.predict(current_face)
    percent = match_percent(score)

    return int(predicted_id) == int(student_id) and percent >= 30, percent


def compare_face_with_student(student_id, current_face):
    face_folder = DATASET_DIR / str(student_id)
    saved_face_files = list(face_folder.glob("*.jpg"))

    if len(saved_face_files) == 0:
        return 0

    saved_faces = []
    saved_ids = []

    for face_file in saved_face_files:
        saved_face = cv2.imread(str(face_file), cv2.IMREAD_GRAYSCALE)
        if saved_face is not None:
            saved_faces.append(saved_face)
            saved_ids.append(int(student_id))

    if len(saved_faces) == 0:
        return 0

    recognizer = get_recognizer()
    recognizer.train(saved_faces, np.array(saved_ids))
    predicted_id, score = recognizer.predict(current_face)

    if int(predicted_id) != int(student_id):
        return 0

    return match_percent(score)


def find_registered_face(data_url, skip_student_id=None):
    image_bytes = get_image_bytes(data_url)
    if image_bytes is None:
        return None, 0

    current_face = image_bytes_to_face(image_bytes)
    if current_face is None:
        return None, 0

    best_student = None
    best_percent = 0

    for student in get_students():
        if skip_student_id is not None and int(student["id"]) == int(skip_student_id):
            continue

        percent = compare_face_with_student(student["id"], current_face)
        if percent > best_percent:
            best_percent = percent
            best_student = student

    return best_student, best_percent


def open_browser():
    webbrowser.open("http://127.0.0.1:5000")


def current_student():
    student_id = session.get("student_id")
    if student_id is None:
        return None
    return get_student(student_id)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "POST":
        name = request.form.get("name", "")
        phone = request.form.get("phone", "")
        email = request.form.get("email", "")
        class_name = request.form.get("class_name", "")

        if account_exists(phone, email):
            flash("Account already created. Please login.")
            return redirect(url_for("login"))

        try:
            student_id = create_student(name, phone, email, class_name)
        except Exception as error:
            flash(str(error))
            return redirect(url_for("signin"))

        session["student_id"] = student_id
        flash("Account created. Now capture your face once.")
        return redirect(url_for("capture_face"))

    return render_template("signin.html")


@app.route("/capture-face", methods=["GET", "POST"])
def capture_face():
    student = current_student()
    if student is None:
        flash("Please sign in first.")
        return redirect(url_for("signin"))

    if request.method == "POST":
        photo = request.form.get("photo", "")
        image_bytes = get_image_bytes(photo)
        face = image_bytes_to_face(image_bytes) if image_bytes else None

        if face is None:
            flash("Face not detected. Please try again with clear lighting.")
            return redirect(url_for("capture_face"))

        existing_student, percent = find_registered_face(photo, skip_student_id=student["id"])
        if existing_student is not None and percent >= 30:
            delete_student(student["id"])
            shutil.rmtree(DATASET_DIR / str(student["id"]), ignore_errors=True)
            session.clear()
            flash(f"This face is already registered. Please login with the existing account. Match: {percent:.1f}%.")
            return redirect(url_for("login"))

        save_student_face(student["id"], face)
        train_model()

        flash("Face saved. You can now mark attendance.")
        return redirect(url_for("dashboard"))

    return render_template("capture_face.html", student=student)


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        phone_or_email = request.form.get("phone_or_email", "")
        photo = request.form.get("photo", "")

        student = login_student(phone_or_email)
        if student is None:
            existing_student, percent = find_registered_face(photo)
            if existing_student is not None and percent >= 30:
                flash(f"This face is already registered. Please login with the registered phone/email. Match: {percent:.1f}%.")
                return redirect(url_for("login"))

            flash("No account found. Please sign in first.")
            return redirect(url_for("signin"))

        face_folder = DATASET_DIR / str(student["id"])
        if not face_folder.exists() or len(list(face_folder.glob("*.jpg"))) == 0:
            flash("This account has no saved face. Please sign in again or contact admin.")
            return redirect(url_for("signin"))

        ok, percent = check_face(student["id"], photo)
        if not ok:
            flash(f"Face authentication failed. Match was {percent:.1f}%. Minimum needed is 30%.")
            return redirect(url_for("login"))

        session["student_id"] = student["id"]
        flash("Login successful.")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/dashboard")
def dashboard():
    student = current_student()
    if student is None:
        flash("Please login first.")
        return redirect(url_for("login"))

    face_folder = DATASET_DIR / str(student["id"])
    if not face_folder.exists() or len(list(face_folder.glob("*.jpg"))) == 0:
        flash("Please capture your face first.")
        return redirect(url_for("capture_face"))

    rows = get_student_attendance(student["id"])
    return render_template("dashboard.html", student=student, rows=rows, today=date.today().isoformat())


@app.route("/mark-attendance", methods=["POST"])
def mark_attendance():
    student = current_student()
    if student is None:
        flash("Please login first.")
        return redirect(url_for("login"))

    subject = request.form.get("subject", "").strip()
    photo = request.form.get("photo", "")

    if subject == "":
        flash("Please enter a subject.")
        return redirect(url_for("dashboard"))

    ok, percent = check_face(student["id"], photo)
    if not ok:
        flash(f"Face did not match the account. Match was {percent:.1f}%.")
        return redirect(url_for("dashboard"))

    today = date.today().isoformat()
    saved = save_attendance(student["id"], subject, today, 100 - percent)

    if saved:
        flash(f"Attendance marked for {subject}. Face match: {percent:.1f}%.")
    else:
        flash(f"ALERT_TWICE: Attendance already marked for {subject} today.")

    return redirect(url_for("dashboard"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


if __name__ == "__main__":
    create_tables()
    threading.Timer(1.2, open_browser).start()
    app.run(debug=False, use_reloader=False)
