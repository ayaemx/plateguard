import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plateguard.attacks import letterbox, letterbox_labels, psnr, random_sign_noise, to_image, to_tensor  # noqa: E402


def test_letterbox_shape_and_padding():
    img = np.zeros((320, 640, 3), np.uint8)  # wide image -> padded top and bottom
    out, scale, (px, py) = letterbox(img)
    assert out.shape == (640, 640, 3)
    assert scale == 1.0 and px == 0 and py == 160
    assert out[0, 0, 0] == 114 and out[320, 320, 0] == 0


def test_letterbox_labels_keep_the_box_on_the_object():
    # a box filling the whole 640x320 image must fill the middle band after letterboxing
    (line,) = letterbox_labels(["0 0.5 0.5 1.0 1.0"], w=640, h=320, scale=1.0, pad=(0, 160))
    _, cx, cy, bw, bh = map(float, line.split())
    assert (cx, cy, bw, bh) == (0.5, 0.5, 1.0, 0.5)


def test_noise_stays_inside_eps_box():
    x = torch.rand(1, 3, 32, 32)
    eps = 4 / 255
    adv = random_sign_noise(x, eps, seed=0)
    assert (adv - x).abs().max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1


def test_tensor_image_round_trip_and_psnr():
    img = (np.random.default_rng(0).random((16, 16, 3)) * 255).astype(np.uint8)
    assert np.array_equal(to_image(to_tensor(img)), img)
    assert psnr(img, img) == float("inf")
    noisy = np.clip(img.astype(int) + 4, 0, 255).astype(np.uint8)
    assert 30 < psnr(img, noisy) < 50
