# Face Recognition Attendance System (Flask + OpenCV + ONNXRuntime)

Production-style attendance system with:

- Face recognition using **InsightFace ArcFace embeddings** (ONNXRuntime backend)
- Flask web app with role-based auth (**admin** vs **staff**)
- Multi-camera support from UI
- Liveness heuristic (motion + blink-like eye-band variance)
- Rotating file logs and custom error pages
- Unit tests for DB and matching logic

## Tech Stack

- Python 3.14 (recommended; code is 3.11+ compatible)
- Flask + Flask-Login + Flask-SQLAlchemy
- OpenCV
- ONNXRuntime
- InsightFace (ArcFace embeddings)
- SQLite

## Project Structure

```
app/
  __init__.py
  auth.py
  config.py
  db_ops.py
  extensions.py
  models.py
  routes.py
  services.py
templates/
  base.html
  login.html
  dashboard.html
  enroll.html
  errors/{403,404,500}.html
tests/
  test_db_ops.py
  test_matching.py
run.py
init_admin.py
requirements.txt
```

## Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

> If `python3.14` is unavailable on your machine, use your installed Python 3.11+ binary.

## Initialize Users

```bash
python init_admin.py
```

Default users:

- `admin / admin123`
- `staff / staff123`

Change these immediately in production.

## Run

```bash
python run.py
```

Open: http://127.0.0.1:5000

## How It Works

1. Admin logs in and enrolls a user face from selected camera.
2. App stores normalized ArcFace embedding in DB.
3. Live dashboard stream selects camera index and runs recognition per frame.
4. Liveness score is computed from:
   - motion in face ROI between frames
   - eye-band texture variance heuristic (blink-like signal)
5. Attendance is recorded only when match passes threshold and liveness is sufficient.

## Configuration

Environment variables:

- `SECRET_KEY`
- `DATABASE_URL` (default SQLite)
- `CAMERA_INDEX`
- `MATCH_THRESHOLD` (default `0.45`)

## Logging

Rotating logs are written to:

- `instance/logs/app.log`

Rotation config:

- max bytes: 1,000,000
- backups: 5

## Security / Production Notes

- Use HTTPS and reverse proxy (nginx/caddy)
- Replace default passwords, enforce stronger auth policy
- Consider CSRF protection and rate limiting
- Use PostgreSQL for production DB
- Add model warm-up and process supervision (gunicorn + systemd)

## Test

```bash
pytest -q
```

## Limitations

- Liveness here is a heuristic, not anti-spoof SOTA.
- InsightFace downloads model assets on first run.
- For high-security deployments, replace liveness with dedicated anti-spoof model.
