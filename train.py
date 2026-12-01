"""Обучение NAFNet на 200 кадрах BSD500train. Результат: nafnet.pt.

Запуск: python train.py
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # нужно для детерминированного cuBLAS, до первого обращения к CUDA
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # данные и веса ищутся рядом со скриптом

import random
import time

import numpy as np
import torch

from nafnet import NAFNet
from support import psnr, read_yuv

ITERS, BATCH, PATCH, LR, SEED = 6000, 16, 128, 1e-3, 0

# воспроизводимость: одинаковые сиды и только детерминированные алгоритмы
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)  # заодно задаёт сид на всех GPU
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)  # ошибка, если какая-то операция недетерминирована

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}", flush=True)
print("Загрузка обучающих кадров...", flush=True)
raw = read_yuv("trainrawyuv").to(device)
comp = read_yuv("traincompyuv").to(device)
print(f"Кадров: {len(raw)}, размер {raw.shape[3]}x{raw.shape[2]}", flush=True)

model = NAFNet().to(device)
print(f"NAFNet: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} млн параметров", flush=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.9), weight_decay=0)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, ITERS, eta_min=1e-7)


def random_batch():
    """Случайные патчи 128x128. Сжатый патч и оригинал вырезаются, поворачиваются и отражаются одинаково."""
    n = torch.randint(len(raw), (BATCH,)).tolist()
    y = torch.randint(raw.shape[2] - PATCH + 1, (BATCH,)).tolist()
    x = torch.randint(raw.shape[3] - PATCH + 1, (BATCH,)).tolist()
    inp = torch.stack([comp[i, :, a : a + PATCH, b : b + PATCH] for i, a, b in zip(n, y, x)])
    tgt = torch.stack([raw[i, :, a : a + PATCH, b : b + PATCH] for i, a, b in zip(n, y, x)])
    k = int(torch.randint(4, ()))  # поворот на k * 90 градусов
    inp, tgt = inp.rot90(k, (2, 3)), tgt.rot90(k, (2, 3))
    if torch.rand(()) < 0.5:  # отражение
        inp, tgt = inp.flip(3), tgt.flip(3)
    return inp, tgt


print(f"Обучение: {ITERS} итераций, батч {BATCH} патчей {PATCH}x{PATCH}", flush=True)
start = time.time()
for it in range(1, ITERS + 1):
    inp, tgt = random_batch()
    loss = -psnr(tgt, model(inp)).mean()  # функция потерь: минус средний PSNR патчей
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    if it % 500 == 0:
        print(f"iter {it}/{ITERS}  train PSNR {-loss.item():.2f} dB  {time.time() - start:.0f} s", flush=True)

torch.save(model.state_dict(), "nafnet.pt")
print(f"Готово за {time.time() - start:.0f} s, веса сохранены в nafnet.pt")
