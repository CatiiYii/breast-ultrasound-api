import io

from fastapi.testclient import TestClient
from PIL import Image

from app import CLASSES, app

client = TestClient(app)


def _png_bytes():
    buf = io.BytesIO()
    Image.new("L", (200, 160), color=128).save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_valid_class():
    r = client.post("/predict", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in CLASSES
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_predict_rejects_non_image():
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
