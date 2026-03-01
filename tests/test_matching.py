import numpy as np

from app.models import FaceProfile
from app.services import FaceEngine


def make_profile(name: str, emb):
    profile = FaceProfile(person_name=name, embedding=np.array(emb, dtype=np.float32).tolist())
    return profile


def test_cosine_distance_identical_vectors_is_zero():
    a = np.array([1, 2, 3], dtype=np.float32)
    b = np.array([1, 2, 3], dtype=np.float32)

    dist = FaceEngine.cosine_distance(a, b)
    assert dist == 0.0


def test_match_embedding_returns_best_match_within_threshold():
    engine = FaceEngine()
    query = np.array([0.9, 0.1, 0.0], dtype=np.float32)
    profiles = [
        make_profile("alice", [1.0, 0.0, 0.0]),
        make_profile("bob", [0.0, 1.0, 0.0]),
    ]

    result = engine.match_embedding(query, profiles, threshold=0.2)
    assert result.person_name == "alice"
    assert result.distance <= 0.2


def test_match_embedding_unknown_when_over_threshold():
    engine = FaceEngine()
    query = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    profiles = [make_profile("alice", [1.0, 0.0, 0.0])]

    result = engine.match_embedding(query, profiles, threshold=0.1)
    assert result.person_name is None
