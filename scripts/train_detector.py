"""Train the plate detector (run on a GPU, e.g. Google Colab).

    python scripts/train_detector.py --data data/plates/data.yaml --epochs 50

Everything needed to reproduce the run is saved under <project>/<name>/:
weights (best.pt, last.pt), args.yaml, results.csv and the training curves.

On Colab, point --project at Google Drive so every epoch's checkpoint survives a
disconnect, and continue an interrupted run with --resume:

    python scripts/train_detector.py --data ... --project /content/drive/MyDrive/plateguard/runs
    python scripts/train_detector.py --resume /content/drive/MyDrive/plateguard/runs/plate_yolov8n/weights/last.pt
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="YOLO data.yaml (not needed with --resume)")
    ap.add_argument("--model", default="yolov8n.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="plate_yolov8n")
    ap.add_argument("--patience", type=int, default=15, help="early stopping")
    ap.add_argument("--project", default="runs/detect", help="parent folder for the run (use Drive on Colab)")
    ap.add_argument("--resume", default=None, help="path to last.pt of an interrupted run")
    args = ap.parse_args()

    if args.resume:
        # Continues with the original run's settings, epoch count and folder.
        model = YOLO(args.resume)
        model.train(resume=True)
    else:
        if not args.data:
            ap.error("--data is required unless --resume is given")
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            patience=args.patience,
            name=args.name,
            project=str(Path(args.project).resolve()),
            exist_ok=True,  # last.pt is rewritten after every epoch
        )

    # Ask the trainer where it saved: the folder layout differs between Ultralytics versions.
    best = Path(model.trainer.best)
    print(f"run folder: {model.trainer.save_dir}")
    Path("weights").mkdir(exist_ok=True)
    shutil.copy(best, "weights/plate_detector.pt")
    print(f"best weights copied to weights/plate_detector.pt (from {best})")


if __name__ == "__main__":
    main()
