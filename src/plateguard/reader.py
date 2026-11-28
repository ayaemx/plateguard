"""Stage 2: read the characters on a plate crop.

Two readers share one interface, ``read(crop) -> (text, confidence, candidates)``:

* ``FastPlateReader`` (default): fast-plate-ocr, a model trained only on licence plates
  from many countries. It reads two-line plates and ignores separators like "-" and ".".
* ``PlateReader``: EasyOCR, a general text reader. Kept as the baseline: on the labelled
  test crops it reads far fewer plates correctly (see README).

The old GP code forced every result into one UK format (2 letters, 2 digits, 3 letters)
and silently threw away anything else. Here the format check is optional and
configurable, so the readers work for any country and nothing is hidden.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

ALLOWED = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def normalise(text: str) -> str:
    """Upper-case and keep only letters and digits."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def preprocess(crop_bgr: np.ndarray, min_height: int = 64) -> np.ndarray:
    """Grayscale, upscale small crops and boost contrast before OCR."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    if gray.shape[0] < min_height:
        scale = min_height / max(1, gray.shape[0])
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


# Characters OCR commonly confuses, and what they become when the position
# is known to hold a digit (D) or a letter (L).
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7", "A": "4", "J": "3"}
TO_LETTER = {v: k for k, v in {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4"}.items()}


def apply_template(text: str, template: str) -> str | None:
    """Fix look-alike characters by position.

    ``template`` uses L for a letter and D for a digit, e.g. UK "LLDDLLL".
    Returns the corrected text, or None if the length does not match.
    """
    if len(text) != len(template):
        return None
    out = []
    for ch, kind in zip(text, template):
        if kind == "D" and not ch.isdigit():
            ch = TO_DIGIT.get(ch, ch)
        elif kind == "L" and ch.isdigit():
            ch = TO_LETTER.get(ch, ch)
        out.append(ch)
    fixed = "".join(out)
    ok = all((k == "D") == c.isdigit() for c, k in zip(fixed, template))
    return fixed if ok else None


class PlateReader:
    """OCR for plate crops, using EasyOCR by default.

    Args:
        pattern: optional regex a plate must fully match. ``None`` accepts any non-empty text.
        template: optional L/D layout (e.g. UK "LLDDLLL") used to fix look-alike
            characters by position. Off by default so the raw OCR quality stays visible.
        min_rel_height: ignore text lines shorter than this fraction of the tallest one
            (drops dealer names and small print under the plate number).
        gpu: run EasyOCR on GPU if available.
    """

    def __init__(
        self,
        pattern: str | None = None,
        template: str | None = None,
        min_rel_height: float = 0.6,
        gpu: bool = False,
        languages=("en",),
    ) -> None:
        import easyocr  # lazy import

        self.reader = easyocr.Reader(list(languages), gpu=gpu, verbose=False)
        self.pattern = re.compile(pattern) if pattern else None
        self.template = template.upper() if template else None
        self.min_rel_height = min_rel_height

    @staticmethod
    def _height(piece) -> float:
        ys = [p[1] for p in piece[0]]
        return max(ys) - min(ys)

    def _accept(self, text: str) -> str | None:
        if not text:
            return None
        if self.template:
            text = apply_template(text, self.template)
            if text is None:
                return None
        if self.pattern and not self.pattern.fullmatch(text):
            return None
        return text

    def read(self, crop_bgr: np.ndarray) -> tuple[str | None, float | None, list[tuple[str, float]]]:
        """Return (text, confidence, all_candidates) for one plate crop.

        Multi-line plates come back from EasyOCR as several pieces; they are joined
        top-to-bottom, left-to-right before checking the pattern.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return None, None, []
        pieces = [p for p in self.reader.readtext(preprocess(crop_bgr), allowlist=ALLOWED) if normalise(p[1])]
        candidates = [(normalise(t), float(s)) for _, t, s in pieces]
        if not pieces:
            return None, None, []

        tallest = max(self._height(p) for p in pieces)
        main = [p for p in pieces if self._height(p) >= self.min_rel_height * tallest]
        ordered = sorted(main, key=lambda p: (round(p[0][0][1] / max(1.0, tallest / 2)), p[0][0][0]))
        joined = normalise("".join(t for _, t, _ in ordered))
        joined_score = float(np.mean([s for _, _, s in main]))

        main_cands = sorted(((normalise(t), float(s)) for _, t, s in main), key=lambda c: -c[1])
        for text, score in [(joined, joined_score), *main_cands]:
            accepted = self._accept(text)
            if accepted:
                return accepted, score, candidates
        return None, None, candidates


class FastPlateReader:
    """Plate-specific OCR (fast-plate-ocr, ONNX). Same ``read`` interface as PlateReader.

    Args:
        model: a fast-plate-ocr hub model name.
        pattern / template: optional checks, as in PlateReader.
        gpu: use CUDA if available.
    """

    def __init__(
        self,
        model: str = "cct-s-v2-global-model",
        pattern: str | None = None,
        template: str | None = None,
        gpu: bool = False,
    ) -> None:
        from fast_plate_ocr import LicensePlateRecognizer  # lazy import

        self.model_name = model
        self.model = LicensePlateRecognizer(model, device="cuda" if gpu else "cpu")
        self.pattern = re.compile(pattern) if pattern else None
        self.template = template.upper() if template else None

    def read(self, crop_bgr: np.ndarray) -> tuple[str | None, float | None, list[tuple[str, float]]]:
        if crop_bgr is None or crop_bgr.size == 0:
            return None, None, []
        pred = self.model.run(crop_bgr, return_confidence=True)[0]
        text = normalise(pred.plate)
        probs = getattr(pred, "char_probs", None)
        score = float(np.mean(probs)) if probs is not None and len(probs) else None
        candidates = [(text, score if score is not None else 0.0)] if text else []
        if not text:
            return None, None, candidates
        if self.template:
            fixed = apply_template(text, self.template)
            if fixed is None:
                return None, None, candidates
            text = fixed
        if self.pattern and not self.pattern.fullmatch(text):
            return None, None, candidates
        return text, score, candidates


def make_reader(engine: str = "fast", **kwargs):
    """Build a reader by name: "fast" (fast-plate-ocr, default) or "easyocr"."""
    if engine == "fast":
        return FastPlateReader(**kwargs)
    if engine == "easyocr":
        return PlateReader(**kwargs)
    raise ValueError(f"unknown reader engine: {engine!r} (use 'fast' or 'easyocr')")
