# PlateGuard

Licence-plate recognition (YOLOv8 + OCR), rebuilt from my graduation project to be
**measured properly** and then **attacked and defended**.

```
image ──► Stage 1: YOLOv8 detector ──► plate crop ──► Stage 2: OCR reader ──► "ZE73LCV"
          (finds the plate)                            (reads the characters)
```

The two-stage shape (a detector, then a model that reads what it found) is the same as many
safety-critical vision systems, for example traffic-sign recognition in self-driving cars.
That makes it a good testbed for adversarial robustness: an attacker can make the plate
*disappear* (attack stage 1) or make it *misread* (attack stage 2).

## Status

| Phase | What | Status |
| --- | --- | --- |
| 0 | Clean rebuild: package, CLI, metrics, tests | ✅ done |
| 1 | Train my own detector, report mAP on a held-out test split | ✅ done |
| 2 | Labelled OCR test set; exact-match accuracy and character error rate | ✅ done |
| 3 | Attacks: FGSM and BIM on both stages, accuracy vs. attack strength | 🔄 detector attacks built (notebook 02) |
| 4 | Defence: adversarial training; clean vs. attacked accuracy | planned |
| 5 | Report + charts | planned |

See [docs/ROADMAP.md](docs/ROADMAP.md) for the detailed plan.

## Results (clean images)

**Detector**: YOLOv8n, trained from COCO weights on 21,173 images (seed 42, Kaggle T4).
Early stopping ended training at epoch 42; the best weights are from epoch 27.
Scored on the held-out **test split (1,019 images)**, never seen in training:

| mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
| --- | --- | --- | --- |
| **0.983** | **0.694** | **0.994** | **0.965** |

**Reader**: 250 plate crops cut from the test split with the ground-truth boxes, labelled
by eye ([benchmarks/ocr_eval_labels.csv](benchmarks/ocr_eval_labels.csv)). 50 that could not be
read reliably (blurred, cut off, non-Latin scripts, decorative) are left out, so n = 200.
Most plates are Vietnamese, including two-line motorbike plates.

| Reader | Exact plate | Character error rate |
| --- | --- | --- |
| EasyOCR (general text OCR, baseline) | 5.0% | 33.6% |
| EasyOCR + better preprocessing (gray, CLAHE, 128 px) | 8.5% | 31.0% |
| **fast-plate-ocr `cct-s-v2-global-model`** (plate-specific, default) | **95.5%** | **0.8%** |

EasyOCR mostly confuses look-alike characters (5/6/G, 1/I, 8/B) and reads the plate's "-" and
"." separators as characters. A model trained only on plates avoids both.
Caveat: the public plate-OCR model may have seen images from the same public datasets during its
own training, so its score here can be optimistic.

## Quick start

```bash
pip install -e .
plateguard samples/ --weights weights/plate_detector.pt --out runs/demo
plateguard samples/ --weights weights/plate_detector.pt --reader easyocr   # baseline reader
plateguard video.mp4 --weights weights/plate_detector.pt --every 5
pytest
```

Output: annotated images and a `results.json` with every box, score and reading.

## Train and evaluate (GPU)

Open [`notebooks/01_train_detector_colab.ipynb`](notebooks/01_train_detector_colab.ipynb) in Google Colab.
It downloads the dataset, trains, evaluates on the test split and saves everything to Drive.
Or run the scripts directly:

```bash
python scripts/train_detector.py --data data/plates/data.yaml --epochs 50
python scripts/eval_detector.py  --weights weights/plate_detector.pt --data data/plates/data.yaml --split test
python scripts/export_crops.py   --split data/plates/test --n 250 --out data/ocr_eval   # then label them
python scripts/eval_reader.py    --crops data/ocr_eval --reader fast   # or --reader easyocr
python scripts/attack_detector.py --weights weights/plate_detector.pt --split data/plates/test \
       --data data/plates/data.yaml --attacks noise fgsm bim --eps 0 1 2 4 8 16
```

## Layout

```
src/plateguard/
  types.py      Box (IoU, clipping) and PlateResult
  detector.py   Stage 1: YOLOv8 wrapper (exposes the torch model for attacks)
  reader.py     Stage 2: plate OCR (fast-plate-ocr, default) or EasyOCR baseline; optional plate template
  pipeline.py   detector + reader for images and videos, drawing
  metrics.py    detection P/R/F1, OCR exact-match and CER
  attacks.py    FGSM, BIM and random-noise control against the detector ("vanish" attack)
  cli.py        command line
scripts/        train, evaluate, export crops for labelling
notebooks/      Colab notebooks
tests/          unit tests
```

## Data

Reading model: [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (MIT licence), global plate model.

Detection: [Roboflow Universe – License Plate Recognition v4](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e)
(about 24k images, CC BY 4.0). Reading: a hand-labelled set of crops from its test split. See [data/README.md](data/README.md).

## What changed from the graduation project version

The GP module (2024) was adapted from an open-source tutorial
([Automatic-License-Plate-Recognition-using-YOLOv8](https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8))
and used its pretrained plate weights (trained June 2023). This rebuild fixes its weak points:

| GP version | PlateGuard |
| --- | --- |
| Pretrained tutorial weights | Detector trained here, seed fixed, run saved |
| No evaluation numbers | mAP / precision / recall on a held-out test split; OCR accuracy and CER |
| UK format hard-coded; anything else silently dropped | Format optional; every raw candidate kept in the output |
| Models reloaded on every frame; Windows paths hard-coded | Models load once; paths are arguments |
| Read dealer small print as part of the plate | Small-print lines filtered by height |
| No tests | Unit tests for geometry, metrics and the reader's corrections |
