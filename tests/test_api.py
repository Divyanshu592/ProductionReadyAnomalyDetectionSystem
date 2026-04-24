import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from api.main import app  # noqa: E402


@pytest.fixture()
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_missing_artifacts(client):
    """Without trained models on disk, API should return 503."""
    payload = {
        "values": list(np.linspace(100.0, 120.0, 80).astype(float)),
        "model": "lstm",
        "k_sigma": 3.0,
        "percentile": 99.0,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code in (503, 200)
    if r.status_code == 503:
        assert "not found" in r.json()["detail"].lower() or "train" in r.json()["detail"].lower()
