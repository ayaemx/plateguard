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
| 3 | Attacks: FGSM and BIM on both stages, accuracy vs. attack strength | ✅ done (results below) |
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

## Results (attacks on the detector)

White-box, digital "vanish" attack: the perturbation pushes every plate score down, so the
detector stops seeing plates. Budgets ε are in grey levels out of 255 (L∞), applied to the
640×640 letterboxed input. BIM uses 10 steps. Random sign noise of the same size is the control.
Same 1,019 test images as above ([full table](results/attacks_2026-11-29/attack_results.csv),
notebook 02 on a Kaggle T4).

| ε (/255) | Noise recall | FGSM recall | BIM recall | BIM mAP@0.5 | BIM PSNR (dB) |
| --- | --- | --- | --- | --- | --- |
| 0 (clean) | 0.965 | 0.965 | 0.965 | 0.983 | – |
| 1 | 0.965 | 0.909 | 0.888 | 0.934 | 49.8 |
| 2 | 0.965 | 0.880 | 0.588 | 0.691 | 44.9 |
| 4 | 0.964 | 0.870 | 0.300 | 0.368 | 40.2 |
| 8 | 0.962 | 0.840 | **0.127** | **0.130** | 34.4 |
| 16 | 0.948 | 0.678 | **0.053** | **0.033** | 28.6 |

![Recall and mAP@0.5 vs. ε](results/attacks_2026-11-29/attack_curves.png)

- Random noise barely matters (recall 0.965 → 0.948 even at ε = 16), so the drop is caused by
  the attack direction, not by noise in general.
- One-step FGSM hurts slowly; iterative BIM is far stronger. At ε = 8 BIM hides 87% of plates
  while the image stays at 34 dB PSNR, a change that is hard to see
  ([examples](results/attacks_2026-11-29/bim_examples.jpg): clean / BIM ε = 8 / difference ×16).
- This matches the paper's finding (BIM ≫ FGSM) but on the **detection** stage, which the paper
  does not attack.

## Results (attacks on the reader)

The reader (fast-plate-ocr) ships as ONNX, which has no gradients. `onnx2torch` rebuilds the
same network in PyTorch (outputs match to ~1e-6), so this is a true **white-box** attack on the
real reader. The attack is untargeted: it pushes every character slot away from the true text.
It changes the reader's 128×64 input; attacked images are rounded back to 8-bit and read again
by the **original ONNX model**. Same 200 hand-labelled crops as above
([full table](results/reader_attacks_2026-12-01/reader_attack_results.csv), CPU, ~14 min).

| ε (/255) | Noise exact | FGSM exact | BIM exact | BIM CER | BIM PSNR (dB) |
| --- | --- | --- | --- | --- | --- |
| 0 (clean) | 95.5% | 95.5% | 95.5% | 0.8% | – |
| 1 | 95.5% | 86.0% | 77.5% | 5.2% | 48.7 |
| 2 | 95.5% | 78.5% | 49.5% | 11.8% | 42.9 |
| 4 | 95.5% | 69.0% | **23.5%** | 16.9% | 38.0 |
| 8 | 95.5% | 52.0% | **1.5%** | 23.5% | 32.9 |
| 16 | 95.0% | 28.5% | **0.0%** | 31.8% | 27.7 |

![Exact-match and CER vs. ε](results/reader_attacks_2026-12-01/reader_attack_curves.png)

- The reader is more fragile than the detector: BIM at ε = 2 already halves exact-match
  accuracy, and at ε = 8 almost no plate is read correctly. Random noise of the same size
  changes nothing.
- The errors are small and plausible, which is worse for a real system than an empty
  reading: one character dropped or changed (`51K28501` → `51K28507`), or the two lines of a
  motorbike plate swapped (`50HB2282` → `502282HB`)
  ([examples](results/reader_attacks_2026-12-01/reader_examples.jpg)).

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
pip install -e ".[attacks]"   # onnx + onnx2torch, for the reader attack
python scripts/attack_reader.py --crops data/ocr_eval --labels benchmarks/ocr_eval_labels.csv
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
  reader_attacks.py  FGSM and BIM against the reader (ONNX model rebuilt in PyTorch)
  cli.py        command line
scripts/        train, evaluate, export crops, attack the detector and the reader
notebooks/      Colab and Kaggle notebooks
results/        attack result tables, charts and example images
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
