from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.request import urlopen

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class DetectionConfig:
    # Preferred class names for true "gun/weapon" models
    target_class_names: tuple[str, ...] = (
        "gun",
        "weapon",
        "pistol",
        "handgun",
        "rifle",
        "firearm",
        "shotgun",
        "revolver",
    )
    # If the loaded model doesn't contain any of the target names above,
    # we "simulate" a gun detector by re-using a known COCO class name.
    # (This keeps the project working end-to-end with YOLOv8 COCO weights.)
    fallback_simulation_class_name: str = "cell phone"
    confidence_threshold: float = 0.25
    # Inference size. Weapon-specific models often benefit from higher imgsz.
    imgsz: int = 960


WEAPON_MODEL_URL = (
    "https://huggingface.co/SyncRobotic/weapon-detection-yolov8n-v2/resolve/main/weights/best.pt"
)


_MODEL: Optional[YOLO] = None
_MODEL_NAMES_LOWER: Optional[dict[int, str]] = None


def _load_model(model_path: Path) -> YOLO:
    # Ultralytics will auto-download standard weights like "yolov8n.pt"
    # if the file is not present locally.
    return YOLO(str(model_path))


def _download_file(url: str, dst: Path, *, timeout_s: int = 60) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with urlopen(url, timeout=timeout_s) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(dst)


def get_model(model_dir: Path) -> YOLO:
    """
    Loads and caches the YOLO model.

    Priority:
    - backend/model/best.pt (or any custom weights you place there)
    - yolov8n.pt (auto-downloaded by Ultralytics)
    """
    global _MODEL, _MODEL_NAMES_LOWER
    if _MODEL is not None:
        return _MODEL

    # Prefer a user-provided model.
    custom = model_dir / "best.pt"
    weights: Path
    if custom.exists():
        weights = custom
    else:
        # Auto-download a weapon-specific model for this project to make
        # "gun detected" work out-of-the-box.
        model_dir.mkdir(parents=True, exist_ok=True)
        auto = model_dir / "weapon_best.pt"
        if not auto.exists():
            _download_file(WEAPON_MODEL_URL, auto)
        weights = auto if auto.exists() else Path("yolov8n.pt")

    _MODEL = _load_model(weights)
    _MODEL_NAMES_LOWER = {int(k): str(v).strip().lower() for k, v in _MODEL.names.items()}
    return _MODEL


def _available_target_names(cfg: DetectionConfig) -> set[str]:
    if _MODEL_NAMES_LOWER is None:
        return set()
    model_names = set(_MODEL_NAMES_LOWER.values())
    return {t for t in cfg.target_class_names if t.lower() in model_names}


def _pick_detection_class_names(cfg: DetectionConfig) -> tuple[set[str], bool]:
    """
    Returns (names_to_detect, is_simulated).
    """
    targets = _available_target_names(cfg)
    if targets:
        return targets, False

    # Fallback simulation class (typically exists in COCO).
    return {cfg.fallback_simulation_class_name.lower()}, True


def _draw_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    y0 = max(0, y - h - baseline - 6)
    x0 = max(0, x)
    cv2.rectangle(img, (x0, y0), (x0 + w + 8, y0 + h + baseline + 6), color, -1)
    cv2.putText(img, text, (x0 + 4, y0 + h + 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def detect_and_annotate(
    image_bgr: np.ndarray,
    *,
    model_dir: Path,
    cfg: DetectionConfig = DetectionConfig(),
) -> dict:
    """
    Runs YOLO on an OpenCV BGR image and returns:
      - detected (bool)
      - simulated (bool)
      - best_confidence (float | None)
      - annotated_image_bgr (np.ndarray)
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("Invalid image data")

    model = get_model(model_dir)
    names_to_detect, simulated = _pick_detection_class_names(cfg)

    # Run inference
    results = model.predict(
        source=image_bgr,
        conf=cfg.confidence_threshold,
        imgsz=cfg.imgsz,
        verbose=False,
    )
    r0 = results[0]

    annotated = image_bgr.copy()
    detected = False
    best_conf: Optional[float] = None

    if r0.boxes is None or len(r0.boxes) == 0:
        _draw_label(
            annotated,
            "No Gun Detected",
            10,
            30,
            color=(0, 160, 0),
        )
        return {
            "detected": False,
            "simulated": simulated,
            "best_confidence": None,
            "annotated_image_bgr": annotated,
        }

    for b in r0.boxes:
        cls_id = int(b.cls[0].item()) if hasattr(b.cls[0], "item") else int(b.cls[0])
        conf = float(b.conf[0].item()) if hasattr(b.conf[0], "item") else float(b.conf[0])
        name = (_MODEL_NAMES_LOWER or {}).get(cls_id, str(cls_id)).lower()

        if name not in names_to_detect:
            continue

        detected = True
        best_conf = conf if best_conf is None else max(best_conf, conf)

        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)

        tag = "Gun Detected" if not simulated else "Gun Detected (Simulated)"
        _draw_label(
            annotated,
            f"{tag} {conf:.2f}",
            x1,
            y1,
            color=(0, 0, 255),
        )

    if not detected:
        _draw_label(
            annotated,
            "No Gun Detected",
            10,
            30,
            color=(0, 160, 0),
        )

    return {
        "detected": detected,
        "simulated": simulated,
        "best_confidence": best_conf,
        "annotated_image_bgr": annotated,
    }
