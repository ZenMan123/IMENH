"""Чтение YUV-файлов, PSNR и базовая модель QECNN."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

W, H = 480, 320
ROOT = Path(__file__).resolve().parent


def read_yuv(folder):
    """Все кадры .yuv-файла из папки folder -> тензор (N, 3, H, W) со значениями в [0, 1]."""
    path = next((ROOT / folder).glob("*.yuv"))
    frames = np.fromfile(path, dtype=np.uint8).reshape(-1, W * H * 3 // 2)
    out = np.empty((len(frames), 3, H, W), dtype=np.float32)
    for i, f in enumerate(frames):
        y = f[: W * H].reshape(H, W).astype(np.float64)
        u = cv2.resize(f[W * H : W * H * 5 // 4].reshape(H // 2, W // 2), (W, H), interpolation=cv2.INTER_CUBIC) - 128.0
        v = cv2.resize(f[W * H * 5 // 4 :].reshape(H // 2, W // 2), (W, H), interpolation=cv2.INTER_CUBIC) - 128.0
        rgb = np.stack([y + 1.4075 * v, y - 0.3455 * u - 0.7169 * v, y + 1.7790 * u])
        out[i] = np.clip(rgb, 0, 255) / 255.0
    return torch.from_numpy(out)


def psnr(ref, out):
    """PSNR каждой картинки в батче (MSE по всем пикселям и каналам)."""
    mse = (ref - out).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / (mse + 1e-10))


class QECNN(nn.Module):
    """Базовая модель QECNN, веса best_model2026.pth."""

    def __init__(self):
        super().__init__()
        f, k = [3, 128, 64, 64, 32], [9, 7, 3, 1]
        for i in range(1, 5):
            a, b, p = f[i - 1], f[i], k[i - 1] // 2
            setattr(self, f"conv{i}", nn.Conv2d(a, b, k[i - 1], padding=p))
            setattr(self, f"prelu{i}", nn.PReLU(b))
            setattr(self, f"conv{i}{i}", nn.Conv2d(a if i == 1 else 2 * a, b, k[i - 1], padding=p))
            setattr(self, f"prelu{i}{i}", nn.PReLU(b))
        self.conv_out = nn.Conv2d(64, 3, 5, padding=2)

    def forward(self, x):
        left = both = x
        for i in range(1, 5):
            new = getattr(self, f"prelu{i}")(getattr(self, f"conv{i}")(left))
            right = getattr(self, f"prelu{i}{i}")(getattr(self, f"conv{i}{i}")(both))
            left, both = new, torch.cat([new, right], 1)
        return x + self.conv_out(both)
