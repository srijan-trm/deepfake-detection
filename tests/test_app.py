"""Tests for the local Flask deepfake demo app (no external network calls)."""

from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.app.app import create_app
from src.app.pipeline import PipelineContext


@pytest.fixture(scope="module")
def client():
    ctx = PipelineContext.create()
    app = create_app(ctx=ctx)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _poll_until_done(client, job_id: str, timeout_sec: float = 60.0) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        r = client.get(f"/status/{job_id}")
        assert r.status_code == 200
        data = r.get_json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_sec}s")


def test_wrong_file_type(client) -> None:
    resp = client.post(
        "/analyse",
        data={"video": (io.BytesIO(b"not a video"), "notes.txt"), "model_choice": "A"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert b"Unsupported file type" in resp.data

    # Fake .mp4 with non-video bytes
    resp2 = client.post(
        "/analyse",
        data={"video": (io.BytesIO(b"not really mp4 bytes"), "fake.mp4"), "model_choice": "A"},
        content_type="multipart/form-data",
    )
    assert resp2.status_code == 400
    assert b"Invalid or unreadable video file" in resp2.data


def test_oversized_file(client) -> None:
    oversized = io.BytesIO(b"\x00" * (51 * 1024 * 1024))
    resp = client.post(
        "/analyse",
        data={"video": (oversized, "big.mp4"), "model_choice": "A"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 413
    assert b"50 MB" in resp.data


def test_no_face_video(client, tmp_path: Path) -> None:
    vid_path = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (224, 224))
    for _ in range(10):
        writer.write(np.zeros((224, 224, 3), dtype=np.uint8))
    writer.release()

    with vid_path.open("rb") as f:
        resp = client.post(
            "/analyse",
            data={"video": (f, "blank.mp4"), "model_choice": "A"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 302
    job_id = resp.headers["Location"].rsplit("/", 1)[-1]
    status = _poll_until_done(client, job_id)
    assert status["status"] == "error"
    assert status["error_code"] == "no_face"
    assert "No face found" in status["error_message"]


def test_real_test_video(client) -> None:
    real_vid = Path("data/raw/ff_c23/original/673.mp4")
    assert real_vid.is_file(), f"Missing {real_vid}"

    with real_vid.open("rb") as f:
        resp = client.post(
            "/analyse",
            data={"video": (f, "673.mp4"), "model_choice": "A"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 302
    job_id = resp.headers["Location"].rsplit("/", 1)[-1]
    status = _poll_until_done(client, job_id)
    assert status["status"] == "done"
    res = status["result"]
    assert res["verdict"] == "GENUINE"
    assert res["num_frames_scored"] == 8
    assert len(res["top3_gradcam"]) == 3

    home = client.get("/")
    assert home.status_code == 200
    assert b"About these results" in home.data
    assert b"Heatmaps show where the model looked, not evidence of manipulation." in home.data


def test_fake_test_video_with_enhancement_check(client) -> None:
    fake_vid = Path("data/raw/ff_c23/Deepfakes/862_047.mp4")
    assert fake_vid.is_file(), f"Missing {fake_vid}"

    with fake_vid.open("rb") as f:
        resp = client.post(
            "/analyse",
            data={"video": (f, "862_047.mp4"), "model_choice": "A", "enhancement_check": "1"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 302
    job_id = resp.headers["Location"].rsplit("/", 1)[-1]
    status = _poll_until_done(client, job_id)
    assert status["status"] == "done"
    res = status["result"]
    assert res["verdict"] == "FAKE"
    assert res["enhancement_check"] is not None
    assert "score" in res["enhancement_check"]
