"""Cut plate crops from a YOLO-format split, ready for hand-labelling.

    python scripts/export_crops.py --split data/plates/test --n 250 --out data/ocr_eval

Uses the ground-truth boxes (not the detector), so OCR is measured on its own.
Writes the crops plus a labels.csv with an empty text column for you to fill in.
"""

import argparse
import csv
import random
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="folder containing images/ and labels/")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--min-width", type=int, default=60, help="skip plates too small to read by eye")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/ocr_eval")
    args = ap.parse_args()

    split, out = Path(args.split), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted((split / "images").iterdir())
    random.Random(args.seed).shuffle(images)

    rows = []
    for img_path in images:
        if len(rows) >= args.n:
            break
        label = split / "labels" / (img_path.stem + ".txt")
        img = cv2.imread(str(img_path))
        if img is None or not label.exists():
            continue
        h, w = img.shape[:2]
        for line in label.read_text().split("\n"):
            parts = line.split()
            if len(parts) != 5:
                continue
            _, cx, cy, bw, bh = map(float, parts)
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            if x2 - x1 < args.min_width:
                continue
            name = f"crop_{len(rows) + 1:04d}.jpg"
            cv2.imwrite(str(out / name), img[max(0, y1):y2, max(0, x1):x2])
            rows.append({"filename": name, "text": "", "source": img_path.name})
            if len(rows) >= args.n:
                break

    with open(out / "labels.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["filename", "text", "source"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} crops written to {out}/ - now type each plate's text into labels.csv")


if __name__ == "__main__":
    main()
