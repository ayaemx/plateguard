"""Stage 1: find licence plates with YOLOv8."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import Box


class PlateDetector:
    """Thin wrapper around an Ultralytics YOLO model trained for one class: licence_plate.

    Keeping the wrapper thin matters for the security work later: attacks need direct
    access to the underlying torch model (``self.model.model``) and its gradients.
    """

    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO  # imported lazily so tests run without it

        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

    def detect(self, image_bgr: np.ndarray) -> list[Box]:
        """Return plate boxes for one BGR image (as loaded by cv2.imread), highest score first."""
        result = self.model.predict(
            image_bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        h, w = image_bgr.shape[:2]
        boxes = [
            Box(x1, y1, x2, y2, float(score)).clip(w, h)
            for x1, y1, x2, y2, score in result.boxes.data[:, :5].tolist()
        ]
        return sorted(boxes, key=lambda b: b.score, reverse=True)
