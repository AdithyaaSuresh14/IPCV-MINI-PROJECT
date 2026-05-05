from __future__ import annotations

import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from utils.detection import DetectionConfig, detect_and_annotate


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
UPLOAD_DIR = BASE_DIR / "static" / "uploads"


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    @app.after_request
    def add_cors_headers(resp):
        # Allows the frontend to be opened via file:// or a separate server.
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS, GET"
        return resp

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"})

    @app.route("/uploads/<path:filename>", methods=["GET"])
    def uploads(filename: str):
        return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)

    @app.route("/detect", methods=["POST", "OPTIONS"])
    def detect():
        if request.method == "OPTIONS":
            return ("", 204)

        if "image" not in request.files:
            return jsonify({"error": "No image file provided. Use form-data key 'image'."}), 400

        f = request.files["image"]
        if not f or f.filename is None or f.filename.strip() == "":
            return jsonify({"error": "Empty filename."}), 400

        raw = f.read()
        if not raw:
            return jsonify({"error": "Empty file."}), 400

        data = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({"error": "Invalid image format. Upload a JPG/PNG/WebP."}), 400

        try:
            result = detect_and_annotate(
                image,
                model_dir=MODEL_DIR,
                cfg=DetectionConfig(
                    confidence_threshold=float(os.environ.get("CONF_THRESH", "0.25")),
                ),
            )
        except Exception as e:
            return jsonify({"error": f"Detection failed: {e}"}), 500

        out_name = f"processed_{uuid.uuid4().hex}.jpg"
        out_path = UPLOAD_DIR / out_name
        ok = cv2.imwrite(str(out_path), result["annotated_image_bgr"])
        if not ok:
            return jsonify({"error": "Failed to write output image."}), 500

        return jsonify(
            {
                "detected": bool(result["detected"]),
                "simulated": bool(result["simulated"]),
                "confidence": None if result["best_confidence"] is None else float(result["best_confidence"]),
                "image_url": f"/uploads/{out_name}",
            }
        )

    return app


if __name__ == "__main__":
    app = create_app()
    # For local development. In production, run via a WSGI server.
    debug = os.environ.get("FLASK_DEBUG", "0").strip() in ("1", "true", "True", "yes", "YES")
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=debug,
        use_reloader=False,
    )
