"""Detector + reader joined into one call, for images and videos."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .detector import PlateDetector
from .reader import PlateReader
from .types import PlateResult


class PlatePipeline:
    def __init__(self, detector: PlateDetector, reader: PlateReader, pad: float = 0.05) -> None:
        self.detector = detector
        self.reader = reader
        self.pad = pad  # fraction of box size added around each crop before OCR

    def _crop(self, image: np.ndarray, box) -> np.ndarray:
        h, w = image.shape[:2]
        px, py = box.width * self.pad, box.height * self.pad
        x1, y1 = int(max(0, box.x1 - px)), int(max(0, box.y1 - py))
        x2, y2 = int(min(w, box.x2 + px)), int(min(h, box.y2 + py))
        return image[y1:y2, x1:x2]

    def run(self, image_bgr: np.ndarray) -> list[PlateResult]:
        results = []
        for box in self.detector.detect(image_bgr):
            text, score, cands = self.reader.read(self._crop(image_bgr, box))
            results.append(PlateResult(box, text, score, cands))
        return results

    def run_video(self, path: str | Path, every_n: int = 5) -> Iterator[tuple[int, list[PlateResult]]]:
        """Yield (frame_index, results) for every n-th frame of a video."""
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % every_n == 0:
                    yield idx, self.run(frame)
                idx += 1
        finally:
            cap.release()


def draw(image_bgr: np.ndarray, results: list[PlateResult]) -> np.ndarray:
    """Return a copy of the image with boxes and read text drawn on it."""
    out = image_bgr.copy()
    thick = max(2, out.shape[1] // 500)
    for r in results:
        b = r.box
        p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
        cv2.rectangle(out, p1, p2, (0, 200, 0), thick)
        label = f"{r.text or '?'}  det {b.score:.2f}"
        scale = max(0.6, out.shape[1] / 1400)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        y = max(th + 6, p1[1] - 6)
        cv2.rectangle(out, (p1[0], y - th - 6), (p1[0] + tw + 6, y + 4), (0, 200, 0), -1)
        cv2.putText(out, label, (p1[0] + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick)
    return out


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t) * 1000
