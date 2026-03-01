import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'instance' / 'attendance.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = str(BASE_DIR / "instance" / "faces")
    LOG_DIR = str(BASE_DIR / "instance" / "logs")
    CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
    MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.45"))
    ARCFACE_MODEL_PATH = os.getenv(
        "ARCFACE_MODEL_PATH", str(BASE_DIR / "models" / "arcface_r100_v1.onnx")
    )
