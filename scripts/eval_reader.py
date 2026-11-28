"""Evaluate the OCR stage on labelled plate crops.

    python scripts/eval_reader.py --crops data/ocr_eval --out results/baseline_reader.json

Expects a folder of plate crop images plus labels.csv with two columns:

    filename,text
    crop_0001.jpg,AB12CDE

The detection dataset has boxes but no plate text, so this set is labelled by hand
(150-300 crops is enough). scripts/export_crops.py cuts the crops out for you.
Leave the text empty for crops that can't be read by eye; they are skipped.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plateguard.metrics import ReadScore  # noqa: E402
from plateguard.reader import make_reader, normalise  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--pattern", default=None)
    ap.add_argument("--reader", default="fast", choices=["fast", "easyocr"])
    ap.add_argument("--template", default=None, help="e.g. LLDDLLL for UK plates")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out", default="results/reader_eval.json")
    args = ap.parse_args()

    root = Path(args.crops)
    rows = list(csv.DictReader(open(root / "labels.csv")))
    skipped = sum(1 for r in rows if not r["text"].strip())
    rows = [r for r in rows if r["text"].strip()]  # empty text = unreadable even by eye, left out
    reader = make_reader(args.reader, pattern=args.pattern, template=args.template, gpu=args.gpu)
    score, mistakes = ReadScore(), []
    for row in rows:
        truth = normalise(row["text"])
        pred, conf, _ = reader.read(cv2.imread(str(root / row["filename"])))
        score.add(pred, truth)
        if pred != truth:
            mistakes.append({"file": row["filename"], "truth": truth, "pred": pred})

    out = {
        "reader": args.reader,
        "n": score.n,
        "skipped_unreadable": skipped,
        "exact_match_accuracy": round(score.accuracy, 4),
        "character_error_rate": round(score.cer, 4),
        "mistakes": mistakes,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"n={score.n} (skipped {skipped})  exact-match={score.accuracy:.1%}  CER={score.cer:.1%}")


if __name__ == "__main__":
    main()
