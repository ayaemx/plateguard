# Data

Not committed to git (too large). Two sets live here:

## `plates/` – detection dataset
Roboflow Universe, **License Plate Recognition** (roboflow-universe-projects/license-plate-recognition-rxg4e),
version 4, YOLOv8 export, licence CC BY 4.0. About 24k images with one class, `License_Plate`,
already split into `train/`, `valid/`, `test/`.

The Colab notebook downloads it for you (needs a free Roboflow API key).

## `ocr_eval/` – reading dataset (you label this)
The detection set has boxes but no plate text. Make a small labelled set:

```bash
python scripts/export_crops.py --split data/plates/test --n 250 --out data/ocr_eval
```

then open `data/ocr_eval/labels.csv` and type each plate's characters in the `text` column
(letters and digits only, no spaces). Leave out crops you can't read yourself.
