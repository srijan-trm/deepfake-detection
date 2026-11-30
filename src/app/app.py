"""Local Flask demo app for video deepfake detection (no external network calls).

Run:
  python -m src.app.app
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

import cv2
from flask import Flask, jsonify, redirect, render_template, request, url_for

from src.app.pipeline import PipelineContext, PipelineError, analyse, load_app_config


def _is_valid_video_file(path: Path) -> bool:
    """Verify file can be opened by OpenCV and has at least one decodable frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False
    ok, frame = cap.read()
    cap.release()
    return bool(ok and frame is not None)


def _friendly_error(code: str, fallback: str) -> str:
    messages = {
        "no_face": "No face found. Upload a video where one face is clearly visible for at least a second.",
        "too_short": "Video could not be read or is too short. Upload a valid clip with at least 1 frame.",
        "too_long": "Video exceeds the 60 s limit. Trim the clip to 60 s or less and upload again.",
        "gpu_oom": "GPU memory ran out during screening. Close other GPU programs or try a shorter clip.",
    }
    return messages.get(code, fallback)


def _list_samples(samples_dir: Path, allowed_exts: set[str]) -> list[dict[str, str]]:
    if not samples_dir.is_dir():
        return []
    out = []
    for p in sorted(samples_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in allowed_exts:
            name_lower = p.name.lower()
            if "genuine" in name_lower or "real" in name_lower:
                label = "Genuine sample"
            elif "fake" in name_lower:
                label = "Manipulated sample"
            else:
                label = p.stem
            out.append({"filename": p.name, "label": label})
    return out[:2]


def create_app(ctx: PipelineContext | None = None) -> Flask:
    cfg = load_app_config() if ctx is None else ctx.config
    limits = cfg["limits"]
    allowed_exts = {f".{ext.lower().lstrip('.')}" for ext in limits["allowed_extensions"]}
    max_bytes = int(limits["max_file_mb"]) * 1024 * 1024

    app_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(app_dir / "templates"),
        static_folder=str(app_dir / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = max_bytes

    if ctx is None:
        ctx = PipelineContext.create()

    samples_dir = app_dir / "static" / "samples"
    jobs: dict[str, dict] = {}
    jobs_lock = threading.Lock()

    def _wants_json() -> bool:
        return "application/json" in request.headers.get("Accept", "")

    def _launch_job(tmp_path: Path, model_choice: str, enhancement_check: bool) -> str:
        job_id = uuid.uuid4().hex
        with jobs_lock:
            jobs[job_id] = {"status": "running", "progress": 5, "message": "Preparing 8 frames", "cancelled": False}

        def run_job() -> None:
            def progress_cb(pct: int, msg: str) -> None:
                with jobs_lock:
                    if jobs.get(job_id, {}).get("cancelled"):
                        return
                    jobs[job_id]["progress"] = pct
                    jobs[job_id]["message"] = msg

            try:
                res = analyse(
                    tmp_path,
                    model_choice=model_choice,
                    enhancement_check=enhancement_check,
                    ctx=ctx,
                    progress_cb=progress_cb,
                )
                with jobs_lock:
                    if jobs.get(job_id, {}).get("cancelled"):
                        return
                    jobs[job_id] = {"status": "done", "progress": 100, "message": "Done.", "result": res}
            except PipelineError as exc:
                with jobs_lock:
                    if jobs.get(job_id, {}).get("cancelled"):
                        return
                    jobs[job_id] = {
                        "status": "error",
                        "progress": 100,
                        "message": "Failed.",
                        "error_code": exc.code,
                        "error_message": _friendly_error(exc.code, exc.message),
                    }
            except Exception as exc:
                with jobs_lock:
                    if jobs.get(job_id, {}).get("cancelled"):
                        return
                    jobs[job_id] = {
                        "status": "error",
                        "progress": 100,
                        "message": "Failed.",
                        "error_code": "internal_error",
                        "error_message": f"Unexpected error: {exc}",
                    }
            finally:
                tmp_path.unlink(missing_ok=True)

        threading.Thread(target=run_job, daemon=True).start()
        return job_id

    @app.errorhandler(413)
    def file_too_large(_err):
        msg = f"File exceeds the {limits['max_file_mb']} MB limit. Choose a smaller video."
        if _wants_json():
            return jsonify({"error_code": "oversized", "error_message": msg}), 413
        return msg, 413

    @app.get("/")
    def index():
        samples = _list_samples(samples_dir, allowed_exts)
        return render_template("index.html", samples=samples)

    @app.post("/analyse")
    def start_analysis():
        uploaded = request.files.get("video")
        if uploaded is None or not uploaded.filename:
            msg = "Choose a video file to check."
            return (jsonify({"error_code": "missing_file", "error_message": msg}), 400) if _wants_json() else (msg, 400)

        ext = Path(uploaded.filename).suffix.lower()
        if ext not in allowed_exts:
            msg = f"Unsupported file type '{ext}'. Upload an mp4, mov, webm, or avi video."
            return (jsonify({"error_code": "invalid_file", "error_message": msg}), 400) if _wants_json() else (msg, 400)

        model_choice = request.form.get("model_choice", cfg.get("default_model", "A"))
        if model_choice not in ctx.ensembles:
            msg = f"Invalid model choice: {model_choice}"
            return (jsonify({"error_code": "invalid_model", "error_message": msg}), 400) if _wants_json() else (msg, 400)

        enhancement_check = request.form.get("enhancement_check") in ("1", "true", "on", "yes")

        fd, tmp_name = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        tmp_path = Path(tmp_name)
        uploaded.save(str(tmp_path))

        if not _is_valid_video_file(tmp_path):
            tmp_path.unlink(missing_ok=True)
            msg = "Invalid or unreadable video file. Upload a valid mp4, mov, webm, or avi video."
            return (jsonify({"error_code": "invalid_file", "error_message": msg}), 400) if _wants_json() else (msg, 400)

        job_id = _launch_job(tmp_path, model_choice, enhancement_check)
        if _wants_json():
            return jsonify({"job_id": job_id}), 202
        return redirect(url_for("job_status", job_id=job_id))

    @app.post("/analyse-sample")
    def start_sample_analysis():
        data = request.get_json(silent=True) or {}
        sample_name = Path(str(data.get("sample", ""))).name
        sample_path = samples_dir / sample_name
        if not sample_name or not sample_path.is_file():
            return jsonify({"error_code": "missing_sample", "error_message": "Sample video not found."}), 404

        model_choice = str(data.get("model_choice", cfg.get("default_model", "A")))
        if model_choice not in ctx.ensembles:
            return jsonify({"error_code": "invalid_model", "error_message": "Invalid model choice."}), 400
        enhancement_check = bool(data.get("enhancement_check", False))

        fd, tmp_name = tempfile.mkstemp(suffix=sample_path.suffix.lower())
        os.close(fd)
        tmp_path = Path(tmp_name)
        shutil.copyfile(sample_path, tmp_path)

        job_id = _launch_job(tmp_path, model_choice, enhancement_check)
        return jsonify({"job_id": job_id}), 202

    @app.post("/cancel/<job_id>")
    def cancel_job(job_id: str):
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["cancelled"] = True
        return jsonify({"cancelled": True})

    @app.get("/status/<job_id>")
    def job_status(job_id: str):
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                return jsonify({"status": "error", "error_message": "Job not found."}), 404
            return jsonify(job)

    return app


def main() -> None:
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)


if __name__ == "__main__":
    main()
