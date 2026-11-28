"""Build adversarial copies of a YOLO split and score the detector on each.

    python scripts/attack_detector.py --weights weights/plate_detector.pt \
        --split data/plates/test --data data/plates/data.yaml \
        --attacks noise fgsm bim --eps 0 1 2 4 8 16 --out runs/attacks

For every (attack, eps) it writes letterboxed 640x640 PNG images plus matching labels to
``<out>/<attack>_eps<k>/``, runs the same detector evaluation as eval_detector.py on
them, and collects everything in ``<out>/attack_results.csv``. eps is given in grey
levels (out of 255). eps 0 is the clean, letterboxed baseline, so every row is compared
on identical images. PSNR shows how visible each perturbation is.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plateguard.attacks import ATTACKS, letterbox, letterbox_labels, load_torch_detector, psnr, to_image, to_tensor  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_set(model, images, split, out_dir, attack, eps255, device, steps, limit):
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    psnrs = []
    for i, img_path in enumerate(images[:limit] if limit else images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lb, scale, pad = letterbox(img)
        if eps255 == 0:
            adv = lb
        else:
            x = to_tensor(lb, device)
            x_adv = ATTACKS[attack](model, x, eps255 / 255, steps=steps, seed=i)
            adv = to_image(x_adv)
            psnrs.append(psnr(lb, adv))
        cv2.imwrite(str(out_dir / "images" / (img_path.stem + ".png")), adv)
        lbl = split / "labels" / (img_path.stem + ".txt")
        lines = lbl.read_text().splitlines() if lbl.exists() else []
        (out_dir / "labels" / (img_path.stem + ".txt")).write_text("\n".join(letterbox_labels(lines, w, h, scale, pad)))
    return float(np.mean(psnrs)) if psnrs else float("inf")


def evaluate(weights, set_dir, names, imgsz=640):
    from ultralytics import YOLO

    cfg = {"path": str(set_dir.resolve()), "train": "images", "val": "images", "names": names}
    yml = set_dir / "data.yaml"
    yml.write_text(yaml.safe_dump(cfg))
    m = YOLO(weights).val(data=str(yml), split="val", imgsz=imgsz, plots=False, verbose=False)
    return {
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", required=True, help="folder with images/ and labels/ (YOLO format)")
    ap.add_argument("--data", required=True, help="the dataset's data.yaml (for class names)")
    ap.add_argument("--attacks", nargs="+", default=["noise", "fgsm", "bim"], choices=list(ATTACKS))
    ap.add_argument("--eps", nargs="+", type=int, default=[0, 1, 2, 4, 8, 16], help="grey levels out of 255")
    ap.add_argument("--steps", type=int, default=10, help="BIM iterations")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    ap.add_argument("--out", default="runs/attacks")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    split, out = Path(args.split), Path(args.out)
    names = yaml.safe_load(open(args.data))["names"]
    images = sorted(p for p in (split / "images").iterdir() if p.suffix.lower() in IMAGE_EXT)
    model = load_torch_detector(args.weights, args.device)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    plan = [("clean", 0)] + [(a, e) for a in args.attacks for e in args.eps if e > 0]
    for attack, eps in plan:
        t = time.time()
        set_dir = out / f"{attack}_eps{eps}"
        mean_psnr = build_set(model, images, split, set_dir, attack, eps, args.device, args.steps, args.limit)
        scores = evaluate(args.weights, set_dir, names)
        row = {"attack": attack, "eps_255": eps, "psnr_db": round(mean_psnr, 2), **scores, "seconds": round(time.time() - t, 1)}
        rows.append(row)
        print(row, flush=True)
        with open(out / "attack_results.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            wr.writeheader()
            wr.writerows(rows)
    print(f"\nsaved {out / 'attack_results.csv'}")


if __name__ == "__main__":
    main()
