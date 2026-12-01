"""Attack the plate reader with FGSM and BIM; measure exact-match and CER vs. attack strength.

    python scripts/attack_reader.py --crops data/ocr_eval \
        --labels benchmarks/ocr_eval_labels.csv --out runs/reader_attacks

Uses the hand-labelled crops from Phase 2 (rows with empty text are skipped). For every
attack and budget eps (grey levels out of 255) it writes one row to reader_attack_results.csv:
attack, eps_255, psnr_db, exact_match, cer, n. It also saves reader_attack_curves.png and
reader_examples.jpg (clean / attacked / difference, with what the reader read).
Runs on a CPU in a few minutes.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plateguard.metrics import ReadScore  # noqa: E402
from plateguard.reader import normalise  # noqa: E402
from plateguard.reader_attacks import (  # noqa: E402
    READER_ATTACKS,
    decode,
    encode,
    load_torch_reader,
    prepare,
    psnr,
)


def read_onnx(rec, cfg, batch_u8: np.ndarray) -> list[str]:
    """Read uint8 images [N, H, W, 3] with the original ONNX model."""
    probs = rec.model.run([rec.plate_output_name], {"input": batch_u8})[0]
    return [normalise(decode(p, cfg)) for p in probs]


def label(img: np.ndarray, text: str, scale: int = 3) -> np.ndarray:
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    bar = np.full((28, big.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([big, bar])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--labels", default="benchmarks/ocr_eval_labels.csv")
    ap.add_argument("--model", default="cct-s-v2-global-model")
    ap.add_argument("--attacks", nargs="+", default=["noise", "fgsm", "bim"])
    ap.add_argument("--eps", nargs="+", type=float, default=[1, 2, 4, 8, 16])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--examples", type=int, default=6)
    ap.add_argument("--out", default="runs/reader_attacks")
    args = ap.parse_args()

    net, rec, cfg = load_torch_reader(args.model)
    rows = [r for r in csv.DictReader(open(args.labels)) if r["text"].strip()]
    root = Path(args.crops)
    x_u8 = np.stack([prepare(cv2.imread(str(root / r["filename"])), cfg) for r in rows])
    truths = [normalise(r["text"]) for r in rows]
    target = torch.stack([encode(t, cfg) for t in truths])
    x = torch.from_numpy(x_u8).float()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def score(adv_u8: np.ndarray) -> tuple[ReadScore, list[str]]:
        preds = read_onnx(rec, cfg, adv_u8)
        s = ReadScore()
        for p, t in zip(preds, truths):
            s.add(p or None, t)
        return s, preds

    results = []
    clean, clean_preds = score(x_u8)
    results.append({"attack": "clean", "eps_255": 0, "psnr_db": float("inf"),
                    "exact_match": round(clean.accuracy, 4), "cer": round(clean.cer, 4), "n": clean.n})
    print(results[-1])
    adv_store = {}
    for name in args.attacks:
        for eps in args.eps:
            t0 = time.time()
            parts = []
            for i in range(0, len(x), args.batch):
                xb, tb = x[i : i + args.batch], target[i : i + args.batch]
                if name == "bim":
                    parts.append(READER_ATTACKS[name](net, xb, tb, eps, steps=args.steps))
                elif name == "noise":
                    parts.append(READER_ATTACKS[name](net, xb, tb, eps, seed=i))
                else:
                    parts.append(READER_ATTACKS[name](net, xb, tb, eps))
            adv_u8 = torch.cat(parts).round().clamp(0, 255).to(torch.uint8).numpy()
            s, preds = score(adv_u8)
            adv_store[(name, eps)] = (adv_u8, preds)
            results.append({
                "attack": name, "eps_255": eps,
                "psnr_db": round(float(np.mean([psnr(a, b) for a, b in zip(x_u8, adv_u8)])), 2),
                "exact_match": round(s.accuracy, 4), "cer": round(s.cer, 4), "n": s.n,
                "seconds": round(time.time() - t0, 1),
            })
            print(results[-1])

    keys = ["attack", "eps_255", "psnr_db", "exact_match", "cer", "n", "seconds"]
    with open(out / "reader_attack_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in keys})
    print("saved", out / "reader_attack_results.csv")

    # examples: crops the reader got right on clean images, attacked with BIM at a mid budget
    show_eps = 4.0 if ("bim", 4.0) in adv_store else (args.eps[len(args.eps) // 2])
    if ("bim", show_eps) in adv_store:
        adv_u8, preds = adv_store[("bim", show_eps)]
        picks = [i for i, (p, t) in enumerate(zip(clean_preds, truths)) if p == t][: args.examples]
        tiles = []
        for i in picks:
            diff = np.clip((adv_u8[i].astype(int) - x_u8[i].astype(int)) * 8 + 128, 0, 255).astype(np.uint8)
            tiles.append(np.hstack([
                label(x_u8[i], f"clean: {clean_preds[i]}"),
                label(adv_u8[i], f"BIM eps={show_eps:g}: {preds[i] or '(nothing)'}"),
                label(diff, "difference x8"),
            ]))
        if tiles:
            cv2.imwrite(str(out / "reader_examples.jpg"), np.vstack(tiles))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        style = {"noise": ("o", ":", "random noise"), "fgsm": ("s", "--", "FGSM"), "bim": ("^", "-", "BIM")}
        for metric, ax in zip(["exact_match", "cer"], axes):
            for name in args.attacks:
                pts = [(0, results[0][metric])] + [(r["eps_255"], r[metric]) for r in results if r["attack"] == name]
                mk, ls, lab = style.get(name, ("o", "-", name))
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, linestyle=ls, label=lab)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xticks([0] + list(args.eps))
            ax.set_xticklabels(["0"] + [f"{e:g}" for e in args.eps])
            ax.set_xlabel("ε (grey levels out of 255)")
            ax.set_ylabel("exact-match accuracy" if metric == "exact_match" else "character error rate")
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
            ax.set_title(f"{'Exact plate' if metric == 'exact_match' else 'CER'} on {clean.n} labelled crops")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(out / "reader_attack_curves.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
