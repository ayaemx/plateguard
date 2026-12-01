# Roadmap

The aim: reproduce the method of *Robust Traffic Sign Recognition Against FGSM and BIM
Adversarial Attacks* (IEEE NILES 2025, DOI 10.1109/NILES68063.2025.11232075) on a system I
built myself, and extend it to the stage that paper leaves open: the detector.

| Paper | PlateGuard |
| --- | --- |
| YOLOv8s finds the traffic sign | YOLOv8n finds the licence plate |
| VGG16 classifies the sign | OCR reads the plate characters |
| FGSM and BIM attacks | Same |
| Adversarial training of the classifier | Same, plus testing the detector |

## Phase 1 · My own detector
- [x] Train YOLOv8n on Roboflow v4 (notebook 01), seed 42
- [x] Report on the **test** split: mAP@0.5, mAP@0.5:0.95, precision, recall
- [ ] Compare with the 2023 tutorial weights on the same split
- [ ] Note failure cases (small/far plates, night, angle) with example images

## Phase 2 · Measure the reader
- [x] Export 250 crops from the test split, label them by hand (200 readable)
- [x] Report exact-match accuracy and CER
- [x] Compare EasyOCR with a plate-specific reader (fast-plate-ocr): 5% → 95.5% exact

## Phase 3 · Attacks (white-box, digital)
Budgets ε ∈ {1, 2, 4, 8, 16}/255 on pixel values in [0, 1].
- [x] **Detector, "vanish" attack:** FGSM and BIM that push plate confidence down
      (`plateguard.attacks`, `scripts/attack_detector.py`, notebook 02)
- [x] Run on the full test split and record recall and mAP vs. ε
      (1,019 images: BIM ε=8 → recall 0.965 → 0.127; FGSM 0.840; noise 0.962; see README)
- [x] **Reader attack:** perturb the crop to change the read text; measure exact-match and CER vs. ε
      (white-box: the ONNX reader converted to PyTorch with onnx2torch; `plateguard.reader_attacks`,
      `scripts/attack_reader.py`). BIM ε=8 → exact-match 95.5% → 1.5%
- [x] Check the perturbation is invisible: clean / attacked / difference images, PSNR per row
- [x] Sanity check: random noise of the same size as a control

## Phase 4 · Defence
- [ ] Adversarial training of the detector with FGSM examples (as the paper does for VGG16)
- [ ] Report clean accuracy vs. robust accuracy under FGSM and BIM, before and after
- [ ] Discuss the trade-off and what stronger attacks (PGD, physical stickers) would do

## Phase 5 · Write-up
- [ ] 2-page report: setup, numbers, charts, limitations
- [ ] Questions for discussion, e.g. how to defend the detection stage, not only the classifier
