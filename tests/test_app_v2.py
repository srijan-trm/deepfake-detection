"""End-to-end pytest suite for the v2 demo web app (app_v2/main.py)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from app_v2.main import create_v2_app
from app_v2.pipeline import V2AppContext


@pytest.fixture(scope="module")
def v2_client():
    ctx = V2AppContext.create()
    app = create_v2_app(ctx=ctx)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_home_and_health(v2_client) -> None:
    r = v2_client.get("/")
    assert r.status_code == 200
    assert b"Explainable Deepfake Detection" in r.data

    h = v2_client.get("/health")
    assert h.status_code == 200
    data = h.get_json()
    assert data["status"] == "ok"
    assert "Model_C_resid" in data["models"]


def test_invalid_inputs_and_no_face(v2_client, tmp_path: Path) -> None:
    r1 = v2_client.post(
        "/analyze",
        data={"video": (io.BytesIO(b"hello"), "notes.txt"), "model_choice": "Model_C_resid"},
        content_type="multipart/form-data",
    )
    assert r1.status_code == 400
    assert r1.get_json()["error_code"] == "invalid_extension"

    r2 = v2_client.post(
        "/analyze",
        data={"video": (io.BytesIO(b"not_mp4"), "bad.mp4"), "model_choice": "Model_C_resid"},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 400
    assert r2.get_json()["error_code"] == "unreadable_video"

    blank = tmp_path / "blank.mp4"
    w = cv2.VideoWriter(str(blank), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (224, 224))
    for _ in range(10):
        w.write(np.zeros((224, 224, 3), dtype=np.uint8))
    w.release()
    with blank.open("rb") as f:
        r3 = v2_client.post(
            "/analyze",
            data={"video": (f, "blank.mp4"), "model_choice": "Model_C_resid"},
            content_type="multipart/form-data",
        )
    assert r3.status_code == 422
    assert r3.get_json()["error_code"] == "no_face"


def test_analyze_real_and_fake_v2_test_videos(v2_client) -> None:
    man = pd.read_csv("data/v2/manifest_v2.csv")
    test_real = man[(man["split"] == "test") & (man["label"] == "REAL")].iloc[0]["path"]
    test_fake = man[(man["split"] == "test") & (man["label"] == "FAKE")].iloc[0]["path"]

    with (Path("data/raw/ff_c23") / test_real).open("rb") as f:
        rr = v2_client.post(
            "/analyze",
            data={"video": (f, Path(test_real).name), "model_choice": "Model_C_resid"},
            content_type="multipart/form-data",
        )
    assert rr.status_code == 200
    dr = rr.get_json()
    assert dr["verdict"] == "GENUINE"
    assert dr["num_crops_scored"] == 8
    assert len(dr["per_crop"]) == 8
    assert "cam_d_b64" in dr["per_crop"][0] and "cam_e_b64" in dr["per_crop"][0] and "cam_fused_b64" in dr["per_crop"][0]

    with (Path("data/raw/ff_c23") / test_fake).open("rb") as f:
        rf = v2_client.post(
            "/analyze",
            data={"video": (f, Path(test_fake).name), "model_choice": "Model_C_resid"},
            content_type="multipart/form-data",
        )
    assert rf.status_code == 200
    df = rf.get_json()
    assert df["verdict"] == "FAKE"
    assert "not forensic proof" in df["disclaimer"]

    # Repeated uploads of the identical video must yield deterministic outputs
    with (Path("data/raw/ff_c23") / test_fake).open("rb") as f:
        rf2 = v2_client.post(
            "/analyze",
            data={"video": (f, Path(test_fake).name), "model_choice": "Model_C_resid"},
            content_type="multipart/form-data",
        )
    assert rf2.status_code == 200
    df2 = rf2.get_json()
    assert df2["p_fake"] == df["p_fake"]
    assert [c["p_fake"] for c in df2["per_crop"]] == [c["p_fake"] for c in df["per_crop"]]
    assert [c["psnr_d_e"] for c in df2["per_crop"]] == [c["psnr_d_e"] for c in df["per_crop"]]
    assert [c["ssim_d_e"] for c in df2["per_crop"]] == [c["ssim_d_e"] for c in df["per_crop"]]
