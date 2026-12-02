"""v2 Forensic Deepfake Detection Demo Web App (Flask).

Serves the 3-seed v2 ensembles (Model_C_resid default, Model_A_b2, Model_A)
on http://127.0.0.1:5001 so it never conflicts with the v1 demo.

Run:
  python -m app_v2.main
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import cv2
from flask import Flask, jsonify, render_template, request

from app_v2.pipeline import AppV2Error, PROJECT_ROOT, V2AppContext, analyze_video_v2


ALLOWED_EXTS = {".mp4", ".mov", ".webm", ".avi"}
MAX_UPLOAD_MB = 100


def _is_valid_video_file(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False
    ok, frame = cap.read()
    cap.release()
    return bool(ok and frame is not None)


def _format_sample_meta(path: Path) -> dict[str, str]:
    stem = path.stem
    nl = stem.lower()
    if stem.startswith("original_"):
        tag = stem.replace("original_", "Clip ")
        return {"filename": path.name, "label": tag, "kind": "real"}
    if stem.startswith("Deepfakes_"):
        pair = stem.replace("Deepfakes_", "").replace("_", "→")
        return {"filename": path.name, "label": f"Clip {pair}", "kind": "fake"}
    kind = "real" if ("genuine" in nl or "real" in nl) else "fake"
    label = "Genuine Sample" if kind == "real" else ("Deepfake Sample" if "fake" in nl else stem)
    return {"filename": path.name, "label": label, "kind": kind}


def _sample_dirs() -> list[Path]:
    demo_dir = PROJECT_ROOT / "demo" / "clips"
    fallback_dir = PROJECT_ROOT / "src" / "app" / "static" / "samples"
    dirs = []
    if demo_dir.is_dir() and any(p.is_file() and p.suffix.lower() in ALLOWED_EXTS for p in demo_dir.iterdir()):
        dirs.append(demo_dir)
    if fallback_dir.is_dir():
        dirs.append(fallback_dir)
    return dirs


def _list_samples() -> list[dict[str, str]]:
    dirs = _sample_dirs()
    if not dirs:
        return []
    primary = dirs[0]
    out = []
    for p in sorted(primary.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
            out.append(_format_sample_meta(p))
    return out


def create_v2_app(ctx: V2AppContext | None = None) -> Flask:
    app_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(app_dir / "templates"),
        static_folder=str(app_dir / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.jinja_env.auto_reload = True

    if ctx is None:
        ctx = V2AppContext.create()

    @app.errorhandler(413)
    def too_large(_err):
        return jsonify({"error_code": "oversized", "error_message": f"File exceeds {MAX_UPLOAD_MB} MB limit."}), 413

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            samples=_list_samples(),
            thresholds=ctx.eval_config["thresholds"],
            max_mb=MAX_UPLOAD_MB,
        )

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "models": list(ctx.ensembles.keys()), "device": str(ctx.device)})

    @app.post("/analyze")
    def analyze():
        uploaded = request.files.get("video")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error_code": "missing_file", "error_message": "Please choose a video file."}), 400

        ext = Path(uploaded.filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            return jsonify({
                "error_code": "invalid_extension",
                "error_message": f"Unsupported file type '{ext}'. Allowed: mp4, mov, webm, avi.",
            }), 400

        model_choice = request.form.get("model_choice", "Model_C_resid")
        if model_choice not in ctx.ensembles:
            return jsonify({"error_code": "invalid_model", "error_message": f"Unknown model '{model_choice}'."}), 400

        tmp_dir = Path(tempfile.gettempdir())
        tmp_path = tmp_dir / f"v2_upload_{uuid.uuid4().hex}{ext}"
        try:
            uploaded.save(str(tmp_path))
            if not _is_valid_video_file(tmp_path):
                return jsonify({
                    "error_code": "unreadable_video",
                    "error_message": "Video could not be decoded by OpenCV.",
                }), 400
            result = analyze_video_v2(tmp_path, ctx=ctx, model_choice=model_choice, num_crops=8)
            return jsonify(result), 200
        except AppV2Error as exc:
            return jsonify({"error_code": exc.code, "error_message": exc.message}), exc.status_code
        except Exception as exc:
            return jsonify({"error_code": "internal_error", "error_message": str(exc)}), 500
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/analyze-sample")
    def analyze_sample():
        payload = request.get_json(silent=True) or {}
        sample_name = Path(str(payload.get("sample", ""))).name
        sample_path = None
        if sample_name:
            for d in _sample_dirs():
                candidate = d / sample_name
                if candidate.is_file():
                    sample_path = candidate
                    break
        if sample_path is None:
            return jsonify({"error_code": "missing_sample", "error_message": "Sample clip not found."}), 404

        model_choice = str(payload.get("model_choice", "Model_C_resid"))
        if model_choice not in ctx.ensembles:
            return jsonify({"error_code": "invalid_model", "error_message": f"Unknown model '{model_choice}'."}), 400

        tmp_path = Path(tempfile.gettempdir()) / f"v2_sample_{uuid.uuid4().hex}{sample_path.suffix}"
        try:
            shutil.copyfile(sample_path, tmp_path)
            result = analyze_video_v2(tmp_path, ctx=ctx, model_choice=model_choice, num_crops=8)
            return jsonify(result), 200
        except AppV2Error as exc:
            return jsonify({"error_code": exc.code, "error_message": exc.message}), exc.status_code
        except Exception as exc:
            return jsonify({"error_code": "internal_error", "error_message": str(exc)}), 500
        finally:
            tmp_path.unlink(missing_ok=True)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v2 deepfake detection demo server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--reload", action="store_true", help="Enable full Python auto-reloader (HTML templates always auto-reload).")
    args = ap.parse_args()
    os.chdir(PROJECT_ROOT)
    app = create_v2_app()
    app.run(host=args.host, port=args.port, debug=args.reload, use_reloader=args.reload, threaded=True)


if __name__ == "__main__":
    main()
