"""The local photo endpoint exposes inspection without identifying or storing a pill."""

import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from rxsentinel.api import create_app
from rxsentinel.pipelines.photo import synthetic_demo

RULES = Path(__file__).resolve().parents[1] / "data" / "rules" / "interactions.json"
HEADERS = {"content-type": "image/png", "x-rxsentinel-local-research": "1"}


def client(tmp_path, host="127.0.0.1"):
    return TestClient(create_app(tmp_path / "absent.sqlite", RULES), client=(host, 49152))


def test_synthetic_photo_returns_transient_crop_and_explicit_nonidentification(tmp_path):
    source, _ = synthetic_demo()
    response = client(tmp_path).post("/api/v1/photo-inspections", content=source, headers=HEADERS)
    assert response.status_code == 200
    result = response.json()
    assert result["report"]["status"] == "processed"
    assert result["report"]["medication_identification_available"] is False
    assert result["report"]["artifacts"] == {}
    assert result["crop_preview_data_url"].startswith("data:image/jpeg;base64,")
    crop = Image.open(
        io.BytesIO(base64.b64decode(result["crop_preview_data_url"].split(",", 1)[1]))
    )
    assert max(crop.size) <= 640
    assert not list(tmp_path.iterdir())


def test_photo_rejects_remote_or_unmarked_callers(tmp_path):
    source, _ = synthetic_demo()
    assert (
        client(tmp_path)
        .post("/api/v1/photo-inspections", content=source, headers={"content-type": "image/png"})
        .status_code
        == 403
    )
    assert (
        client(tmp_path, "192.0.2.1")
        .post("/api/v1/photo-inspections", content=source, headers=HEADERS)
        .status_code
        == 403
    )


def test_photo_validates_content_and_size(tmp_path):
    app = client(tmp_path)
    assert (
        app.post(
            "/api/v1/photo-inspections",
            content=b"x",
            headers={**HEADERS, "content-type": "text/plain"},
        ).status_code
        == 415
    )
    assert (
        app.post(
            "/api/v1/photo-inspections", content=b"x" * (8 * 1024 * 1024 + 1), headers=HEADERS
        ).status_code
        == 413
    )
    assert (
        app.post("/api/v1/photo-inspections", content=b"broken", headers=HEADERS).status_code == 422
    )
    assert app.post("/api/v1/photo-inspections", content=b"", headers=HEADERS).status_code == 422
