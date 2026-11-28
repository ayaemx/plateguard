"""PlateGuard: a licence-plate recognition pipeline built to be evaluated and attacked.

Two stages, the same shape as many safety-critical vision systems:
  1. Detector (YOLOv8) finds licence plates in an image.
  2. Reader (plate OCR) turns each plate crop into text.
"""

from .types import Box, PlateResult
from .detector import PlateDetector
from .reader import FastPlateReader, PlateReader, make_reader
from .pipeline import PlatePipeline

__all__ = ["Box", "PlateResult", "PlateDetector", "PlateReader", "FastPlateReader", "make_reader", "PlatePipeline"]
__version__ = "0.1.0"
