"""Evaluation metrics: the numbers the GP never reported.

Detection: precision / recall / F1 at an IoU threshold (mAP comes from Ultralytics val).
Reading:   exact-match plate accuracy and character error rate (CER).
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Box


def levenshtein(a: str, b: str) -> int:
    """Edit distance: insertions, deletions and substitutions needed to turn a into b."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@dataclass
class ReadScore:
    n: int = 0
    exact: int = 0
    edits: int = 0
    chars: int = 0

    def add(self, predicted: str | None, truth: str) -> None:
        predicted = predicted or ""
        self.n += 1
        self.exact += predicted == truth
        self.edits += levenshtein(predicted, truth)
        self.chars += len(truth)

    @property
    def accuracy(self) -> float:
        return self.exact / self.n if self.n else 0.0

    @property
    def cer(self) -> float:
        return self.edits / self.chars if self.chars else 0.0


@dataclass
class DetScore:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, predicted: list[Box], truth: list[Box], iou_thr: float = 0.5) -> None:
        """Greedy one-to-one matching, highest-score predictions first."""
        unmatched = list(truth)
        for p in sorted(predicted, key=lambda b: -b.score):
            best = max(unmatched, key=p.iou, default=None)
            if best is not None and p.iou(best) >= iou_thr:
                self.tp += 1
                unmatched.remove(best)
            else:
                self.fp += 1
        self.fn += len(unmatched)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0
