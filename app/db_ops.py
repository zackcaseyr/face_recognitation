from __future__ import annotations

import numpy as np

from .extensions import db
from .models import AttendanceLog, FaceProfile, User


def create_user(username: str, password: str, role: str = "staff") -> User:
    user = User(username=username, role=role)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    return user


def create_face_profile(person_name: str, embedding: np.ndarray) -> FaceProfile:
    profile = FaceProfile(person_name=person_name, embedding=embedding.tolist())
    db.session.add(profile)
    db.session.commit()
    return profile


def record_attendance(
    person_name: str, camera_index: int, liveness_score: float, confidence: float
) -> AttendanceLog:
    log = AttendanceLog(
        person_name=person_name,
        camera_index=camera_index,
        liveness_score=liveness_score,
        confidence=confidence,
    )
    db.session.add(log)
    db.session.commit()
    return log


def list_face_profiles() -> list[FaceProfile]:
    return FaceProfile.query.order_by(FaceProfile.person_name.asc()).all()
