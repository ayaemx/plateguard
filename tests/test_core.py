import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plateguard.metrics import DetScore, ReadScore, levenshtein  # noqa: E402
from plateguard.reader import normalise  # noqa: E402
from plateguard.types import Box  # noqa: E402


def test_iou():
    a = Box(0, 0, 10, 10)
    assert a.iou(a) == 1.0
    assert a.iou(Box(20, 20, 30, 30)) == 0.0
    assert abs(a.iou(Box(5, 0, 15, 10)) - 50 / 150) < 1e-9


def test_clip():
    b = Box(-5, -5, 120, 90).clip(100, 80)
    assert (b.x1, b.y1, b.x2, b.y2) == (0, 0, 100, 80)


def test_levenshtein():
    assert levenshtein("AB12CDE", "AB12CDE") == 0
    assert levenshtein("AB12CDE", "A812CDE") == 1
    assert levenshtein("", "ABC") == 3


def test_read_score():
    s = ReadScore()
    s.add("AB12CDE", "AB12CDE")
    s.add("A812CDE", "AB12CDE")
    s.add(None, "XY99ZZZ")
    assert s.accuracy == 1 / 3
    assert abs(s.cer - (0 + 1 + 7) / 21) < 1e-9


def test_det_score():
    s = DetScore()
    truth = [Box(0, 0, 10, 10), Box(50, 50, 60, 60)]
    pred = [Box(1, 1, 10, 10, 0.9), Box(100, 100, 110, 110, 0.8)]
    s.add(pred, truth)
    assert (s.tp, s.fp, s.fn) == (1, 1, 1)
    assert s.precision == 0.5 and s.recall == 0.5


def test_apply_template():
    from plateguard.reader import apply_template

    assert apply_template("KHO5ZZK", "LLDDLLL") == "KH05ZZK"
    assert apply_template("AP0SJE0", "LLDDLLL") == "AP05JEO"  # S in digit slot -> 5, 0 in letter slot -> O
    assert apply_template("AP05JEX7", "LLDDLLL") is None  # wrong length
    assert apply_template("ABC", "LLDDLLL") is None


def test_normalise():
    assert normalise(" ab-12 cde ") == "AB12CDE"
