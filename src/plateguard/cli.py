"""Command line: run the pipeline on images, folders or videos.

    python -m plateguard.cli samples/ --weights weights/plate_detector.pt --out runs/demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .detector import PlateDetector
from .pipeline import PlatePipeline, Timer, draw
from .reader import make_reader

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="plateguard", description=__doc__)
    ap.add_argument("source", help="image, folder of images, or video")
    ap.add_argument("--weights", default="weights/plate_detector.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pattern", default=None, help="regex a plate must match, e.g. UK: [A-Z]{2}[0-9]{2}[A-Z]{3}")
    ap.add_argument("--reader", default="fast", choices=["fast", "easyocr"], help="OCR engine for stage 2")
    ap.add_argument("--template", default=None, help="L/D layout to fix look-alike characters, e.g. UK: LLDDLLL")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--every", type=int, default=5, help="video: process every n-th frame")
    ap.add_argument("--out", default="runs/predict")
    args = ap.parse_args(argv)

    pipe = PlatePipeline(
        PlateDetector(args.weights, conf=args.conf, device=0 if args.gpu else "cpu"),
        make_reader(args.reader, pattern=args.pattern, template=args.template, gpu=args.gpu),
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(args.source)
    records = []

    if src.suffix.lower() in VIDEO_EXT:
        for frame_idx, results in pipe.run_video(src, every_n=args.every):
            records += [{"frame": frame_idx, **r.to_dict()} for r in results]
            for r in results:
                print(f"frame {frame_idx:>6}  {r.text or '?':<12} det {r.box.score:.2f}")
    else:
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT) if src.is_dir() else [src]
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"skip (unreadable): {f}")
                continue
            with Timer() as t:
                results = pipe.run(img)
            cv2.imwrite(str(out / f.name), draw(img, results))
            texts = ", ".join(f"{r.text or '?'} ({r.box.score:.2f})" for r in results) or "no plate"
            print(f"{f.name:<20} {t.ms:7.0f} ms  {texts}")
            records += [{"file": f.name, **r.to_dict()} for r in results]

    (out / "results.json").write_text(json.dumps(records, indent=2))
    print(f"\nsaved to {out}/")


if __name__ == "__main__":
    main()
