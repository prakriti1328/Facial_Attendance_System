import re
import sqlite3


DB_NAME = "attendance.db"


def connect_db():
    con = sqlite3.connect(DB_NAME)
    con.row_factory = sqlite3.Row
    return con


def create_tables():
    con = connect_db()
    cur = con.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT NOT NULL,
            email TEXT NOT NULL,
            class_name TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            attendance_date TEXT NOT NULL,
            marked_at TEXT DEFAULT CURRENT_TIMESTAMP,
            confidence REAL NOT NULL,
            UNIQUE(student_id, class_name, attendance_date)
        )
        """
    )

    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_email ON students(email)")
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_phone ON students(phone)")

    con.commit()
    con.close()


def check_phone(phone):
    # Example: +919876543210 means +91 and 10 digit phone number.
    return re.fullmatch(r"\+\d{1,3}\d{10}", phone) is not None


def create_student(name, phone, email, class_name):
    create_tables()

    name = name.strip()
    phone = phone.strip()
    email = email.strip().lower()
    class_name = class_name.strip()

    if name == "" or phone == "" or email == "" or class_name == "":
        raise ValueError("Please fill all fields.")

    if not check_phone(phone):
        raise ValueError("Phone must include country code and 10 digits. Example: +919876543210")

    con = connect_db()
    cur = con.cursor()

    old_student = cur.execute(
        "SELECT * FROM students WHERE phone = ? OR email = ?",
        (phone, email),
    ).fetchone()

    if old_student:
        con.close()
        raise ValueError("Account already exists. Please login instead.")

    cur.execute(
        "INSERT INTO students (name, phone, email, class_name) VALUES (?, ?, ?, ?)",
        (name, phone, email, class_name),
    )
    student_id = cur.lastrowid

    con.commit()
    con.close()
    return student_id


def account_exists(phone, email):
    create_tables()

    phone = phone.strip()
    email = email.strip().lower()

    con = connect_db()
    student = con.execute(
        "SELECT * FROM students WHERE phone = ? OR email = ?",
        (phone, email),
    ).fetchone()
    con.close()
    return student


def login_student(phone_or_email):
    create_tables()

    phone_or_email = phone_or_email.strip().lower()

    con = connect_db()
    student = con.execute(
        "SELECT * FROM students WHERE phone = ? OR email = ?",
        (phone_or_email, phone_or_email),
    ).fetchone()
    con.close()
    return student


def get_student(student_id):
    create_tables()
    con = connect_db()
    student = con.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    con.close()
    return student


def get_students():
    create_tables()
    con = connect_db()
    students = con.execute("SELECT * FROM students ORDER BY name").fetchall()
    con.close()
    return students


def delete_student(student_id):
    create_tables()
    con = connect_db()
    cur = con.cursor()
    cur.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
    cur.execute("DELETE FROM students WHERE id = ?", (student_id,))
    con.commit()
    con.close()


def has_face_data(student_id):
    from pathlib import Path

    folder = Path("dataset") / str(student_id)
    return folder.exists() and len(list(folder.glob("*.jpg"))) > 0


def save_attendance(student_id, class_name, today, confidence):
    create_tables()
    con = connect_db()
    cur = con.cursor()

    cur.execute(
        """
        INSERT OR IGNORE INTO attendance (student_id, class_name, attendance_date, confidence)
        VALUES (?, ?, ?, ?)
        """,
        (student_id, class_name, today, confidence),
    )

    saved = cur.rowcount > 0
    con.commit()
    con.close()
    return saved


def get_student_attendance(student_id):
    create_tables()
    con = connect_db()
    rows = con.execute(
        """
        SELECT attendance.attendance_date AS date,
               attendance.marked_at AS time,
               attendance.class_name,
               attendance.confidence,
               students.name
        FROM attendance
        JOIN students ON students.id = attendance.student_id
        WHERE students.id = ?
        ORDER BY attendance.marked_at DESC
        """,
        (student_id,),
    ).fetchall()
    con.close()
    return rows


def get_attendance():
    create_tables()
    con = connect_db()
    rows = con.execute(
        """
        SELECT attendance.attendance_date AS date,
               attendance.marked_at AS time,
               attendance.class_name,
               attendance.confidence,
               students.name,
               students.phone,
               students.email
        FROM attendance
        JOIN students ON students.id = attendance.student_id
        ORDER BY attendance.marked_at DESC
        """
    ).fetchall()
    con.close()
    return rows


# This keeps old files working if they still call save_student.
def save_student(name, phone, email, class_name):
    return create_student(name, phone, email, class_name)
