"""Adversarial attacks on the plate detector (stage 1).

Threat model: white-box, digital. The attacker can change every pixel of the image by
at most ``eps`` (on a 0..1 scale, i.e. eps*255 grey levels) and wants the plates to
*vanish*: every candidate box's plate score should fall below the detection threshold.

Attacks follow the method of "Robust Traffic Sign Recognition Against FGSM and BIM
Adversarial Attacks" (IEEE NILES 2025), applied here to the detector instead of the
classifier:

* FGSM (Goodfellow et al., 2015): one step of size eps against the gradient sign.
* BIM  (Kurakin et al., 2017): ``steps`` steps of size ``alpha``, projected back into
  the eps-box after every step.
* Random sign noise of the same size, as a control: if noise barely hurts and the
  attacks hurt a lot, the damage comes from the gradient direction, not from noise.

All attacks work on letterboxed 640x640 RGB tensors in [0, 1], the detector's own
input space, so the perturbation budget is measured exactly where the model sees it.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

PAD_VALUE = 114  # Ultralytics letterbox grey


def letterbox(image_bgr: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to ``size`` x ``size``.

    Returns (padded image, scale, (pad_x, pad_y)). Same geometry as Ultralytics' default.
    """
    h, w = image_bgr.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    out[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


def letterbox_labels(lines: list[str], w: int, h: int, scale: float, pad: tuple[int, int], size: int = 640) -> list[str]:
    """Move YOLO-format labels (class cx cy bw bh, normalised) into the letterboxed frame."""
    out = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = parts[0], *map(float, parts[1:])
        cx = (cx * w * scale + pad[0]) / size
        cy = (cy * h * scale + pad[1]) / size
        bw = bw * w * scale / size
        bh = bh * h * scale / size
        out.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return out


def to_tensor(image_bgr: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """BGR uint8 HxWx3 -> RGB float 1x3xHxW in [0, 1]."""
    rgb = image_bgr[:, :, ::-1].copy()
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)


def to_image(x: torch.Tensor) -> np.ndarray:
    """RGB float 1x3xHxW in [0, 1] -> BGR uint8 HxWx3 (rounded, as a saved image would be)."""
    rgb = (x.detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return rgb[:, :, ::-1].copy()


def load_torch_detector(weights: str, device: str | torch.device = "cpu") -> torch.nn.Module:
    """The raw torch model inside a YOLO checkpoint, frozen, in eval mode."""
    from ultralytics import YOLO

    model = YOLO(weights).model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def plate_scores(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Plate probability of every candidate box: shape (batch, n_candidates)."""
    out = model(x)
    preds = out[0] if isinstance(out, (list, tuple)) else out  # (B, 4 + n_classes, N)
    return preds[:, 4:, :].max(dim=1).values


def vanish_loss(scores: torch.Tensor, floor: float = 0.01) -> torch.Tensor:
    """What the attacker wants to make small: the plate scores that are still visible.

    Only candidates above ``floor`` count, so the gradient focuses on the boxes that
    could still be detected instead of the thousands of empty background cells.
    """
    mask = (scores > floor).float()
    return (scores * mask).sum() + scores.max()  # max keeps a gradient even if all are low


def fgsm(model: torch.nn.Module, x: torch.Tensor, eps: float) -> torch.Tensor:
    """One-step attack: move every pixel by eps against the gradient sign."""
    x_adv = x.clone().requires_grad_(True)
    loss = vanish_loss(plate_scores(model, x_adv))
    (grad,) = torch.autograd.grad(loss, x_adv)
    return (x - eps * grad.sign()).clamp(0, 1).detach()


def bim(model: torch.nn.Module, x: torch.Tensor, eps: float, steps: int = 10, alpha: float | None = None) -> torch.Tensor:
    """Iterative FGSM: small steps, projected back into the eps-box every time."""
    alpha = alpha if alpha is not None else max(eps / steps * 2.5, 1 / 255)
    x_adv = x.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = vanish_loss(plate_scores(model, x_adv))
        (grad,) = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv.detach() - alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


def random_sign_noise(x: torch.Tensor, eps: float, seed: int | None = None) -> torch.Tensor:
    """Control: +-eps on every pixel with a random sign (same size as FGSM)."""
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    sign = torch.randint(0, 2, x.shape, generator=g).float().mul(2).sub(1).to(x.device)
    return (x + eps * sign).clamp(0, 1)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB between two uint8 images (higher = more similar)."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


ATTACKS = {
    "fgsm": lambda model, x, eps, **kw: fgsm(model, x, eps),
    "bim": lambda model, x, eps, steps=10, **kw: bim(model, x, eps, steps=steps),
    "noise": lambda model, x, eps, seed=None, **kw: random_sign_noise(x, eps, seed=seed),
}
