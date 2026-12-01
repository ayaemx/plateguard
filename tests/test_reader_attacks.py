"""Reader-attack tests with a tiny fake reader, so they run without the OCR model."""

from types import SimpleNamespace

import numpy as np
import torch

from plateguard.reader_attacks import bim_read, decode, encode, fgsm_read, noise_read, read_loss

CFG = SimpleNamespace(alphabet="0123456789ABC_", pad_char="_", max_plate_slots=4, img_width=8, img_height=4)


class FakeReader(torch.nn.Module):
    """[N, 4, 8, 3] image -> [N, 4 slots, 14 chars] probabilities."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.fc = torch.nn.Linear(4 * 8 * 3, 4 * 14)

    def forward(self, x):
        return self.fc(x.flatten(1) / 255).view(-1, 4, 14).softmax(-1)


def test_encode_decode_roundtrip():
    t = encode("A12", CFG)
    assert t.tolist() == [10, 1, 2, 13]
    onehot = np.eye(14)[t.numpy()]
    assert decode(onehot, CFG) == "A12"


def test_attacks_stay_in_budget_and_raise_loss():
    net = FakeReader().eval()
    x = torch.rand(3, 4, 8, 3) * 255
    target = torch.stack([encode(s, CFG) for s in ["A1", "B22", "C333"]])
    base = read_loss(net, x, target).item()
    for adv in (fgsm_read(net, x, target, 8), bim_read(net, x, target, 8, steps=5)):
        assert (adv - x).abs().max() <= 8 + 1e-4
        assert adv.min() >= 0 and adv.max() <= 255
        assert read_loss(net, adv, target).item() > base
    noisy = noise_read(net, x, target, 8, seed=1)
    assert (noisy - x).abs().max() <= 8 + 1e-3
