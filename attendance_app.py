import json
import winsound
from datetime import date
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

from database import (
    create_student,
    create_tables,
    get_attendance,
    get_student,
    get_students,
    has_face_data,
    login_student,
    save_attendance,
)
from face_utils import DATASET_DIR, MODEL_FILE, TRAINER_DIR, cut_face, find_face, get_face_detector, get_recognizer


LABELS_FILE = Path("labels.json")


class AttendanceApp:
    def __init__(self):
        create_tables()
        self.student_id = None

        self.root = tk.Tk()
        self.root.title("Face Attendance System")
        self.root.geometry("900x590")

        self.name = tk.StringVar()
        self.phone = tk.StringVar()
        self.email = tk.StringVar()
        self.class_name = tk.StringVar(value="Python")
        self.login_value = tk.StringVar()
        self.status = tk.StringVar(value="Sign up once, or login if your account already exists.")

        self.make_window()
        self.load_tables()

    def make_window(self):
        main = ttk.Frame(self.root, padding=15)
        main.pack(fill="both", expand=True)

        tabs = ttk.Notebook(main)
        tabs.pack(fill="x")

        signup_tab = ttk.Frame(tabs, padding=10)
        login_tab = ttk.Frame(tabs, padding=10)
        tabs.add(signup_tab, text="Sign Up")
        tabs.add(login_tab, text="Login")

        ttk.Label(signup_tab, text="Name").grid(row=0, column=0, sticky="w")
        ttk.Label(signup_tab, text="Phone (+countrycode + 10 digits)").grid(row=0, column=1, sticky="w")
        ttk.Label(signup_tab, text="Email").grid(row=0, column=2, sticky="w")
        ttk.Label(signup_tab, text="Class").grid(row=0, column=3, sticky="w")

        ttk.Entry(signup_tab, textvariable=self.name, width=20).grid(row=1, column=0, padx=3)
        ttk.Entry(signup_tab, textvariable=self.phone, width=24).grid(row=1, column=1, padx=3)
        ttk.Entry(signup_tab, textvariable=self.email, width=25).grid(row=1, column=2, padx=3)
        ttk.Entry(signup_tab, textvariable=self.class_name, width=18).grid(row=1, column=3, padx=3)

        ttk.Button(signup_tab, text="Create Account and Capture Face", command=self.signup).grid(
            row=2, column=0, columnspan=4, sticky="ew", pady=8
        )

        ttk.Label(login_tab, text="Phone or Email").grid(row=0, column=0, sticky="w")
        ttk.Entry(login_tab, textvariable=self.login_value, width=35).grid(row=1, column=0, padx=3)
        ttk.Button(login_tab, text="Login", command=self.login).grid(row=1, column=1, padx=8)

        ttk.Button(main, text="Mark Attendance", command=self.mark_attendance).pack(fill="x", pady=10)

        bottom = ttk.Frame(main)
        bottom.pack(fill="both", expand=True)

        left = ttk.LabelFrame(bottom, text="Registered Students", padding=8)
        left.pack(side="left", fill="both", expand=True, padx=(0, 5))

        self.student_table = ttk.Treeview(left, columns=("id", "name", "phone", "email", "class"), show="headings")
        self.student_table.pack(fill="both", expand=True)
        self.student_table.bind("<<TreeviewSelect>>", self.select_student)

        for col in ("id", "name", "phone", "email", "class"):
            self.student_table.heading(col, text=col.title())
            self.student_table.column(col, width=105)

        right = ttk.LabelFrame(bottom, text="Attendance Records", padding=8)
        right.pack(side="right", fill="both", expand=True, padx=(5, 0))

        self.attendance_table = ttk.Treeview(right, columns=("date", "time", "name", "class", "score"), show="headings")
        self.attendance_table.pack(fill="both", expand=True)

        for col in ("date", "time", "name", "class", "score"):
            self.attendance_table.heading(col, text=col.title())
            self.attendance_table.column(col, width=95)

        ttk.Button(main, text="Refresh", command=self.load_tables).pack(side="left", pady=8)
        ttk.Label(main, textvariable=self.status).pack(side="left", padx=10)

    def signup(self):
        try:
            self.student_id = create_student(
                self.name.get(),
                self.phone.get(),
                self.email.get(),
                self.class_name.get(),
            )
        except Exception as error:
            messagebox.showerror("Sign Up Error", str(error))
            return

        self.status.set("Account created. Face capture will start now.")
        self.load_tables()
        self.capture_face_once()
        self.train_model()

    def login(self):
        student = login_student(self.login_value.get())

        if student is None:
            messagebox.showerror("Login Failed", "No account found. Please sign up first.")
            return

        self.student_id = student["id"]
        self.name.set(student["name"])
        self.phone.set(student["phone"])
        self.email.set(student["email"])
        self.class_name.set(student["class_name"])
        self.status.set("Logged in as " + student["name"])

    def select_student(self, event=None):
        selected = self.student_table.selection()
        if selected == ():
            return

        values = self.student_table.item(selected[0], "values")
        self.student_id = int(values[0])
        self.name.set(values[1])
        self.phone.set(values[2])
        self.email.set(values[3])
        self.class_name.set(values[4])
        self.status.set("Selected " + values[1])

    def load_tables(self):
        self.student_table.delete(*self.student_table.get_children())
        for student in get_students():
            self.student_table.insert(
                "",
                "end",
                values=(student["id"], student["name"], student["phone"], student["email"], student["class_name"]),
            )

        self.attendance_table.delete(*self.attendance_table.get_children())
        for row in get_attendance():
            self.attendance_table.insert(
                "",
                "end",
                values=(row["date"], row["time"], row["name"], row["class_name"], f"{row['confidence']:.1f}"),
            )

    def capture_face_once(self):
        if self.student_id is None:
            messagebox.showerror("Error", "Please sign up first.")
            return

        if has_face_data(self.student_id):
            messagebox.showinfo("Face Already Saved", "Face is already captured for this student.")
            return

        student = get_student(self.student_id)
        folder = DATASET_DIR / str(self.student_id)
        folder.mkdir(parents=True, exist_ok=True)

        detector = get_face_detector()
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            messagebox.showerror("Error", "Camera is not opening.")
            return

        count = 0
        frame_count = 0

        while count < 60:
            success, frame = camera.read()
            if not success:
                break

            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_box = find_face(gray, detector)

            if face_box is not None:
                x, y, w, h = face_box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                if frame_count % 3 == 0:
                    face = cut_face(gray, face_box)
                    count += 1
                    cv2.imwrite(str(folder / f"{count}.jpg"), face)

                text = f"{student['name']} face capture: {count}/60"
                cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Keep your face in front of camera", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("One Time Face Capture - Press q to stop", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break

        camera.release()
        cv2.destroyAllWindows()

        if count < 20:
            messagebox.showwarning("Low Samples", "Face samples are very low. Please sign up again after deleting this account data.")
        else:
            messagebox.showinfo("Face Saved", "Face captured successfully.")

    def train_model(self):
        images = []
        ids = []

        if not DATASET_DIR.exists():
            return

        for folder in DATASET_DIR.iterdir():
            if folder.is_dir() and folder.name.isdigit():
                student_id = int(folder.name)

                for image_file in folder.glob("*.jpg"):
                    image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
                    if image is not None:
                        images.append(image)
                        ids.append(student_id)

        if len(images) == 0:
            return

        recognizer = get_recognizer()
        recognizer.train(images, np.array(ids))

        TRAINER_DIR.mkdir(exist_ok=True)
        recognizer.write(str(MODEL_FILE))

        labels = {}
        for student in get_students():
            labels[student["name"]] = student["id"]

        LABELS_FILE.write_text(json.dumps(labels, indent=2), encoding="utf-8")
        self.status.set("Face saved and model trained.")

    def mark_attendance(self):
        if not MODEL_FILE.exists():
            messagebox.showerror("Error", "No trained face data found. Please sign up first.")
            return

        recognizer = get_recognizer()
        recognizer.read(str(MODEL_FILE))

        detector = get_face_detector()
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            messagebox.showerror("Error", "Camera is not opening.")
            return

        marked_in_this_window = set()
        warned_in_this_window = set()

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
                student = get_student(student_id)

                if student is not None and score < 70:
                    today = date.today().isoformat()
                    saved = save_attendance(student_id, student["class_name"], today, score)

                    if saved:
                        marked_in_this_window.add(student_id)
                        text = student["name"] + " attendance marked"
                        color = (0, 255, 0)
                    elif student_id in marked_in_this_window:
                        text = student["name"] + " marked in this session"
                        color = (0, 255, 0)
                    else:
                        if student_id not in warned_in_this_window:
                            warned_in_this_window.add(student_id)
                            winsound.Beep(1200, 700)
                            messagebox.showwarning("Already Marked", student["name"] + " has already marked attendance today.")
                        text = "Already marked today"
                        color = (0, 0, 255)
                else:
                    text = "Unknown face"
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                cv2.putText(frame, "No face found", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Attendance - Automatic Date - Press q to stop", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break

        camera.release()
        cv2.destroyAllWindows()
        self.load_tables()
        self.status.set("Attendance window closed.")

    def run(self):
        self.root.mainloop()


app = AttendanceApp()
app.run()
