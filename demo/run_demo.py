#!/usr/bin/env python3
"""Run the v2 demo app (/analyze endpoint) on every video in demo/clips/ and save outputs."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VIDEO_EXTS = {".mp4", ".mov", ".avi"}


def _save_b64_image(b64_str: str | None, dest: Path) -> None:
    if not b64_str:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(base64.b64decode(b64_str))


def _strip_b64_and_save_crops(payload: dict[str, Any], clip_out_dir: Path) -> dict[str, Any]:
    """Save decoded crop & Grad-CAM PNG/JPEG images and return JSON-friendly metadata copy."""
    clean = dict(payload)
    crops_out: list[dict[str, Any]] = []
    crops_dir = clip_out_dir / "crops"
    for item in payload.get("per_crop", []):
        cidx = item["crop_idx"]
        _save_b64_image(item.get("d_b64"), crops_dir / f"crop_{cidx}_d.jpg")
        _save_b64_image(item.get("e_b64"), crops_dir / f"crop_{cidx}_e.jpg")
        _save_b64_image(item.get("cam_d_b64"), crops_dir / f"crop_{cidx}_cam_d.png")
        _save_b64_image(item.get("cam_e_b64"), crops_dir / f"crop_{cidx}_cam_e.png")
        _save_b64_image(item.get("cam_fused_b64"), crops_dir / f"crop_{cidx}_cam_fused.png")
        crops_out.append({k: v for k, v in item.items() if not k.endswith("_b64")})
    clean["per_crop"] = crops_out
    return clean


def _post_multipart_http(url: str, video_path: Path, model_choice: str) -> tuple[int, dict[str, Any]]:
    boundary = f"----AntigravityDemo{uuid.uuid4().hex}"
    parts: list[bytes] = []
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"{model_choice}\r\n"
        ).encode("utf-8")
    )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="video"; filename="{video_path.name}"\r\n'
            f"Content-Type: video/mp4\r\n\r\n"
        ).encode("utf-8")
        + video_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{url.rstrip('/')}/analyze",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"error": "http_error", "message": raw}


def run_demo(
    clips_dir: Path,
    out_dir: Path,
    model_choice: str = "Model_C_resid",
    server_url: str | None = None,
) -> list[dict[str, Any]]:
    """Run app_v2 /analyze on every clip in clips_dir and save outputs under out_dir."""
    if not clips_dir.exists():
        raise FileNotFoundError(f"Clips directory not found: {clips_dir}")

    clips = sorted(p for p in clips_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not clips:
        raise RuntimeError(f"No video clips ({', '.join(sorted(VIDEO_EXTS))}) found in {clips_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    client = None
    if not server_url:
        from app_v2.main import create_v2_app

        app = create_v2_app()
        client = app.test_client()

    summary_rows: list[dict[str, Any]] = []
    for clip in clips:
        if server_url:
            status, payload = _post_multipart_http(server_url, clip, model_choice)
        else:
            assert client is not None
            with clip.open("rb") as fh:
                resp = client.post(
                    "/analyze",
                    data={"video": (fh, clip.name), "model": model_choice},
                    content_type="multipart/form-data",
                )
            status = resp.status_code
            payload = resp.get_json() or {}

        clip_out_dir = out_dir / clip.stem
        clip_out_dir.mkdir(parents=True, exist_ok=True)

        if status != 200:
            err_record = {
                "clip": clip.name,
                "status_code": status,
                "ok": False,
                "error": payload,
            }
            (clip_out_dir / "result.json").write_text(json.dumps(err_record, indent=2), encoding="utf-8")
            summary_rows.append(
                {
                    "clip": clip.name,
                    "ok": False,
                    "status_code": status,
                    "model_choice": model_choice,
                    "verdict": "ERROR",
                    "p_fake": None,
                    "threshold": None,
                    "num_crops_scored": 0,
                    "elapsed_sec": None,
                    "warnings": payload.get("message", str(payload)),
                }
            )
            continue

        clean_payload = _strip_b64_and_save_crops(payload, clip_out_dir)
        (clip_out_dir / "result.json").write_text(json.dumps(clean_payload, indent=2), encoding="utf-8")

        summary_rows.append(
            {
                "clip": clip.name,
                "ok": True,
                "status_code": status,
                "model_choice": clean_payload.get("model_choice"),
                "verdict": clean_payload.get("verdict"),
                "p_fake": clean_payload.get("p_fake"),
                "threshold": clean_payload.get("threshold"),
                "num_crops_scored": clean_payload.get("num_crops_scored"),
                "elapsed_sec": clean_payload.get("elapsed_sec"),
                "warnings": " | ".join(clean_payload.get("warnings", [])),
            }
        )

    (out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    csv_path = out_dir / "summary.csv"
    fieldnames = [
        "clip",
        "ok",
        "status_code",
        "model_choice",
        "verdict",
        "p_fake",
        "threshold",
        "num_crops_scored",
        "elapsed_sec",
        "warnings",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-run app_v2 on demo/clips/ and save outputs.")
    parser.add_argument("--clips-dir", type=Path, default=PROJECT_ROOT / "demo" / "clips")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "demo" / "outputs")
    parser.add_argument("--model", default="Model_C_resid", choices=["Model_C_resid", "Model_A_b2", "Model_A"])
    parser.add_argument("--url", default=None, help="Optional running app_v2 URL, e.g. http://127.0.0.1:5001")
    args = parser.parse_args()

    rows = run_demo(args.clips_dir, args.out_dir, model_choice=args.model, server_url=args.url)
    print(f"\nProcessed {len(rows)} clip(s) from {args.clips_dir} -> saved to {args.out_dir}\n")
    print(f"{'Clip':<28} {'Status':<7} {'Verdict':<9} {'P(fake)':>9} {'Thresh':>8} {'Crops':>6} {'Sec':>6}")
    print("-" * 80)
    for r in rows:
        pf = f"{r['p_fake']:.4f}" if r["p_fake"] is not None else "   N/A"
        th = f"{r['threshold']:.4f}" if r["threshold"] is not None else "  N/A"
        el = f"{r['elapsed_sec']:.2f}" if r["elapsed_sec"] is not None else " N/A"
        st = "OK" if r["ok"] else f"ERR{r['status_code']}"
        print(f"{r['clip']:<28} {st:<7} {str(r['verdict']):<9} {pf:>9} {th:>8} {str(r['num_crops_scored']):>6} {el:>6}")

    if any(not r["ok"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
