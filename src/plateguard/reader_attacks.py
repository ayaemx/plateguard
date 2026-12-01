"""White-box FGSM and BIM attacks on the plate reader (stage 2).

The default reader (fast-plate-ocr, ``cct-s-v2-global-model``) ships as an ONNX file, which
has no gradients. ``onnx2torch`` rebuilds the same network in PyTorch; its outputs match the
ONNX model to about 1e-6, so the gradients used here are those of the real reader, not of a
stand-in model.

The attack works on the reader's own input: the crop resized to 128 x 64 pixels, values
0-255. It is *untargeted*: it pushes every character slot away from the true text
(cross-entropy over the 10 slots). Attacked images are rounded back to uint8 and read again
by the original ONNX model, so the scores are what the real pipeline would output.

Like the detector attacks, this is a digital attack (pixels are changed directly).
"""

from __future__ import annotations

import numpy as np
import torch

from .attacks import psnr, random_sign_noise

__all__ = [
    "load_torch_reader",
    "prepare",
    "encode",
    "decode",
    "read_loss",
    "fgsm_read",
    "bim_read",
    "noise_read",
    "READER_ATTACKS",
    "psnr",
]


def load_torch_reader(model: str = "cct-s-v2-global-model", device: str = "cpu"):
    """Return (torch_model, onnx_recognizer, config).

    The torch model takes float images of shape [N, H, W, 3] with values 0-255 and returns
    per-slot character probabilities [N, slots, alphabet].
    """
    import onnx
    from fast_plate_ocr import LicensePlateRecognizer
    from onnx2torch import convert

    rec = LicensePlateRecognizer(model, device="cpu")
    path = rec.model._model_path  # onnxruntime keeps the file path
    graph = onnx.load(path)
    graph.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT  # was uint8
    net = convert(graph).eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net, rec, rec.config


def _plate_output(out):
    return out[0] if isinstance(out, (list, tuple)) else out


def prepare(crop: np.ndarray, cfg) -> np.ndarray:
    """Resize a crop to the reader's input size (uint8, H x W x 3).

    Channel order is left as given, the same way the pipeline passes crops to the reader.
    """
    import cv2

    return cv2.resize(crop, (cfg.img_width, cfg.img_height), interpolation=cv2.INTER_LINEAR)


def encode(text: str, cfg) -> torch.Tensor:
    """Text -> slot indices, padded with the pad character."""
    text = text[: cfg.max_plate_slots].ljust(cfg.max_plate_slots, cfg.pad_char)
    return torch.tensor([cfg.alphabet.index(c) for c in text], dtype=torch.long)


def decode(probs: np.ndarray, cfg) -> str:
    """Slot probabilities -> text, pad characters removed."""
    return "".join(cfg.alphabet[i] for i in probs.argmax(-1)).replace(cfg.pad_char, "")


def read_loss(net, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the true text, summed over slots and images."""
    probs = _plate_output(net(x))
    logp = torch.log(probs.clamp_min(1e-12))
    return torch.nn.functional.nll_loss(logp.flatten(0, 1), target.flatten(), reduction="sum")


def _grad(net, x, target):
    x = x.clone().requires_grad_(True)
    read_loss(net, x, target).backward()
    return x.grad.detach()


def fgsm_read(net, x: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    """One step of size eps (grey levels out of 255) that increases the loss."""
    adv = x + eps * _grad(net, x, target).sign()
    return adv.clamp(0, 255).detach()


def bim_read(
    net, x: torch.Tensor, target: torch.Tensor, eps: float, steps: int = 10, alpha: float | None = None
) -> torch.Tensor:
    """BIM: small FGSM steps, each projected back into the eps box around x."""
    alpha = alpha if alpha is not None else max(eps / steps * 2.5, 1.0)
    adv = x.clone()
    for _ in range(steps):
        adv = adv + alpha * _grad(net, adv, target).sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 255).detach()
    return adv


def noise_read(net, x: torch.Tensor, target: torch.Tensor, eps: float, seed: int = 0) -> torch.Tensor:
    """Control: random +/- eps per pixel, same size as the attacks."""
    return (random_sign_noise(x / 255.0, eps / 255.0, seed=seed) * 255.0).detach()


READER_ATTACKS = {"noise": noise_read, "fgsm": fgsm_read, "bim": bim_read}
