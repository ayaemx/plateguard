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
- [ ] Train YOLOv8n on Roboflow v4 (notebook 01), seed 42
- [ ] Report on the **test** split: mAP@0.5, mAP@0.5:0.95, precision, recall
- [ ] Compare with the 2023 tutorial weights on the same split
- [ ] Note failure cases (small/far plates, night, angle) with example images

## Phase 2 · Measure the reader
- [ ] Export 250 crops from the test split, label them by hand
- [ ] Report exact-match accuracy and CER, with and without the plate template
- [ ] Optional: compare EasyOCR with a second reader (e.g. PaddleOCR or a small CRNN trained on the crops)

## Phase 3 · Attacks (white-box, digital)
Budgets ε ∈ {1, 2, 4, 8, 16}/255 on pixel values in [0, 1].
- [ ] **Detector, "vanish" attack:** FGSM and BIM that push plate confidence down;
      measure recall and mAP vs. ε
- [ ] **Reader attack:** perturb the crop to change the read text; measure exact-match and CER vs. ε
      (gradient attack if the reader is a differentiable model, otherwise transfer from a surrogate)
- [ ] Check the perturbation is invisible: show clean / attacked / difference images, report PSNR
- [ ] Sanity check: random noise of the same size should barely hurt

## Phase 4 · Defence
- [ ] Adversarial training of the detector with FGSM examples (as the paper does for VGG16)
- [ ] Report clean accuracy vs. robust accuracy under FGSM and BIM, before and after
- [ ] Discuss the trade-off and what stronger attacks (PGD, physical stickers) would do

## Phase 5 · Write-up
- [ ] 2-page report: setup, numbers, charts, limitations
- [ ] Questions for discussion, e.g. how to defend the detection stage, not only the classifier
