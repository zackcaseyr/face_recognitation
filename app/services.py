from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
from flask import current_app

from .models import FaceProfile

try:
    from insightface.app import FaceAnalysis
except Exception:  # pragma: no cover - import failures covered in app startup logs
    FaceAnalysis = None


@dataclass
class MatchResult:
    person_name: str | None
    confidence: float
    distance: float


class FaceEngine:
    """Face embeddings and matching backed by InsightFace (ONNXRuntime)."""

    def __init__(self):
        self.face_app = None
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def initialize(self) -> None:
        if FaceAnalysis is None:
            raise RuntimeError(
                "insightface is not available. Install dependencies from requirements.txt"
            )
        self.face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))

    def detect_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
        return [tuple(map(int, f)) for f in faces]

    def extract_embedding(self, frame: np.ndarray) -> np.ndarray:
        if self.face_app is None:
            self.initialize()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = self.face_app.get(rgb)
        if not faces:
            raise ValueError("No face found in frame")
        embedding = faces[0].embedding.astype(np.float32)
        return embedding / np.linalg.norm(embedding)

    @staticmethod
    def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        a_norm = a / np.linalg.norm(a)
        b_norm = b / np.linalg.norm(b)
        return float(1 - np.dot(a_norm, b_norm))

    def match_embedding(
        self, embedding: np.ndarray, profiles: Iterable[FaceProfile], threshold: float
    ) -> MatchResult:
        best_name = None
        best_distance = 10.0

        for profile in profiles:
            dist = self.cosine_distance(embedding, np.array(profile.embedding, dtype=np.float32))
            if dist < best_distance:
                best_distance = dist
                best_name = profile.person_name

        confidence = max(0.0, 1.0 - best_distance)
        if best_distance <= threshold:
            return MatchResult(best_name, confidence, best_distance)
        return MatchResult(None, confidence, best_distance)


class LivenessEngine:
    """Simple blink / motion heuristic-based liveness scoring."""

    def __init__(self):
        self.prev_gray: np.ndarray | None = None

    def score(self, frame: np.ndarray, face_box: tuple[int, int, int, int] | None) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if face_box is None:
            self.prev_gray = gray
            return 0.0

        x, y, w, h = face_box
        roi = gray[y : y + h, x : x + w]
        if roi.size == 0:
            return 0.0

        eye_band = roi[: max(1, h // 3), :]
        blink_metric = float(np.std(eye_band) / 64.0)

        motion_metric = 0.0
        if self.prev_gray is not None:
            prev_roi = self.prev_gray[y : y + h, x : x + w]
            if prev_roi.shape == roi.shape and prev_roi.size:
                diff = cv2.absdiff(roi, prev_roi)
                motion_metric = float(np.mean(diff) / 255.0)

        self.prev_gray = gray
        score = min(1.0, (0.35 * blink_metric) + (0.65 * motion_metric * 3.0))
        return score


def get_face_engine() -> FaceEngine:
    return current_app.extensions["face_engine"]


def get_liveness_engine() -> LivenessEngine:
    return current_app.extensions["liveness_engine"]
