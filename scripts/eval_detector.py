"""Evaluate the detector on a held-out split and save the numbers as JSON.

    python scripts/eval_detector.py --weights weights/plate_detector.pt \
        --data data/plates/data.yaml --split test --out results/baseline_detector.json

Reports mAP@0.5, mAP@0.5:0.95, precision and recall: the detection numbers the GP
report was missing. The same script is reused later on attacked images.
"""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="results/detector_eval.json")
    args = ap.parse_args()

    m = YOLO(args.weights).val(data=args.data, split=args.split, imgsz=args.imgsz, plots=True)
    scores = {
        "weights": args.weights,
        "split": args.split,
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
