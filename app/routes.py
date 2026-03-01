from __future__ import annotations

import logging
import time

import cv2
from flask import (
    Blueprint,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required

from .auth import role_required
from .db_ops import create_face_profile, list_face_profiles, record_attendance
from .models import AttendanceLog
from .services import get_face_engine, get_liveness_engine

main_bp = Blueprint("main", __name__)
logger = logging.getLogger(__name__)


def capture_frame(camera_index: int):
    cap = cv2.VideoCapture(camera_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return frame


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return redirect(url_for("auth.login"))


@main_bp.route("/dashboard")
@login_required
def dashboard():
    logs = AttendanceLog.query.order_by(AttendanceLog.timestamp.desc()).limit(20).all()
    return render_template("dashboard.html", logs=logs)


@main_bp.route("/admin/enroll", methods=["GET", "POST"])
@role_required("admin")
def enroll():
    if request.method == "POST":
        person_name = request.form.get("person_name", "").strip()
        camera_index = int(request.form.get("camera_index", 0))
        frame = capture_frame(camera_index)

        if frame is None:
            flash("Unable to read from selected camera.", "danger")
            return redirect(url_for("main.enroll"))

        try:
            embedding = get_face_engine().extract_embedding(frame)
            create_face_profile(person_name, embedding)
            flash(f"Enrolled {person_name} successfully.", "success")
        except Exception as exc:
            logger.exception("Enrollment failed")
            flash(f"Enrollment failed: {exc}", "danger")

    return render_template("enroll.html")


@main_bp.route("/api/cameras")
@login_required
def cameras():
    detected = []
    for idx in range(6):
        cap = cv2.VideoCapture(idx)
        ok, _ = cap.read()
        cap.release()
        if ok:
            detected.append(idx)
    return jsonify({"cameras": detected})


@main_bp.route("/video_feed")
@login_required
def video_feed():
    camera_index = int(request.args.get("camera_index", 0))
    return Response(
        generate_frames(camera_index),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def generate_frames(camera_index: int):
    cap = cv2.VideoCapture(camera_index)
    face_engine = get_face_engine()
    live_engine = get_liveness_engine()
    from flask import current_app

    threshold = current_app.config["MATCH_THRESHOLD"]

    last_marked = {}

    while True:
        success, frame = cap.read()
        if not success:
            break

        boxes = face_engine.detect_faces(frame)
        face_box = boxes[0] if boxes else None
        liveness = live_engine.score(frame, face_box)

        if face_box is not None:
            x, y, w, h = face_box
            face_crop = frame[y : y + h, x : x + w]
            try:
                emb = face_engine.extract_embedding(face_crop)
                result = face_engine.match_embedding(emb, list_face_profiles(), threshold)
                color = (0, 255, 0) if result.person_name and liveness >= 0.18 else (0, 0, 255)
                label = result.person_name or "Unknown"
                text = f"{label} | conf={result.confidence:.2f} live={liveness:.2f}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame, text, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

                if result.person_name and liveness >= 0.18:
                    now = time.time()
                    last = last_marked.get(result.person_name, 0)
                    if now - last > 12:
                        record_attendance(
                            result.person_name,
                            camera_index,
                            liveness_score=liveness,
                            confidence=result.confidence,
                        )
                        last_marked[result.person_name] = now
            except Exception:
                logger.exception("Matching failed for frame")

        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    cap.release()
