# Face Attendance Web App

This version runs in the browser instead of a Python desktop window.

## Setup

```cmd
cd "C:\Users\admin\Documents\Codex\2026-05-17\i-want-todevelop-a-facial-recognition"
python -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## Run

```cmd
python web_app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Flow

1. `Sign In` is for a new student only.
2. If the phone/email already exists, the app sends the student to `Login`.
3. Phone number must include country code and 10 digits.
4. Example: `+919876543210`
5. After sign in, the app opens a separate face capture page.
6. Face is saved once for that student.
7. If a student tries to create another account with a different phone/email but the same face, the app blocks it and tells them the face is already registered.
8. `Login` checks phone/email and authenticates the current face.
9. If someone enters an unknown phone/email but the face is already registered, the app tells them to login with the registered account.
10. After login, the dashboard opens with the subject option.
11. Date is automatic from the system date.
12. If the same student marks the same subject twice on the same date, the app shows an alert.

## Files

- `web_app.py` - Flask web app
- `templates/` - HTML pages
- `static/` - CSS and camera JavaScript
- `database.py` - SQLite functions
- `face_utils.py` - OpenCV helper functions
- `attendance.db` - database
- `dataset/` - saved student face images
- `trainer/face_model.yml` - trained face model
