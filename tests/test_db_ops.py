import numpy as np

from app.db_ops import create_face_profile, create_user, list_face_profiles, record_attendance
from app.models import AttendanceLog, User


def test_create_user_hashes_password(app_context):
    user = create_user("alice", "secret123", "admin")

    saved = User.query.filter_by(username="alice").first()
    assert saved is not None
    assert saved.id == user.id
    assert saved.role == "admin"
    assert saved.check_password("secret123")


def test_face_profile_and_listing(app_context):
    create_face_profile("Bob", np.array([0.1, 0.2, 0.3], dtype=np.float32))
    create_face_profile("Alice", np.array([0.4, 0.5, 0.6], dtype=np.float32))

    profiles = list_face_profiles()
    names = [p.person_name for p in profiles]
    assert names == ["Alice", "Bob"]


def test_record_attendance_persists(app_context):
    log = record_attendance("Alice", 2, liveness_score=0.34, confidence=0.91)

    saved = AttendanceLog.query.get(log.id)
    assert saved is not None
    assert saved.camera_index == 2
    assert saved.liveness_score == 0.34
