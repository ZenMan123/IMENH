"""PSNR на 100 тестовых кадрах для x265, базовой QECNN и NAFNet. Результат: папка results/.

Запуск: python test.py
"""

import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # данные и веса ищутся рядом со скриптом

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nafnet import NAFNet
from support import QECNN, psnr, read_yuv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}", flush=True)
print("Загрузка тестовых кадров...", flush=True)
raw, comp = read_yuv("testrawyuv"), read_yuv("testcompyuv")
print(f"Кадров: {len(raw)}", flush=True)
print("Загрузка моделей: QECNN (best_model2026.pth), NAFNet (nafnet.pt)", flush=True)
qecnn = QECNN().to(device).eval()
qecnn.load_state_dict(torch.load("best_model2026.pth", map_location=device, weights_only=True))
nafnet = NAFNet().to(device).eval()
nafnet.load_state_dict(torch.load("nafnet.pt", map_location=device, weights_only=True))

print("Подсчёт PSNR...", flush=True)
scores = []  # строка на кадр: PSNR x265, QECNN, NAFNet
with torch.no_grad():
    for i in range(len(raw)):
        x, ref = comp[i : i + 1].to(device), raw[i : i + 1].to(device)
        outputs = [x, qecnn(x), nafnet(x).clamp(0, 1)]
        scores.append([psnr(ref, o).item() for o in outputs])
        if (i + 1) % 10 == 0:
            print(f"  кадров обработано: {i + 1}/{len(raw)}", flush=True)
scores = np.array(scores)
x265, base, ours = scores.mean(0)
print(f"x265   {x265:.3f} dB")
print(f"QECNN  {base:.3f} dB")
print(f"NAFNet {ours:.3f} dB  (+{ours - x265:.3f} к x265, +{ours - base:.3f} к QECNN)")

print("Сохранение таблицы и графиков в results/...", flush=True)
os.makedirs("results", exist_ok=True)
np.savetxt("results/psnr.csv", scores, delimiter=",", fmt="%.4f", header="x265,qecnn,nafnet", comments="")

# PSNR 100 изображений, отсортированных по PSNR x265, и прирост к x265
s = scores[scores[:, 0].argsort()]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[2, 1])
for column, name in enumerate(["x265", "QECNN", "NAFNet"]):
    top.plot(s[:, column], label=f"{name}: {s[:, column].mean():.3f} dB")
    bottom.plot(s[:, column] - s[:, 0])
top.set_ylabel("PSNR, dB")
bottom.set_ylabel("прирост к x265, dB")
bottom.set_xlabel("тестовые изображения, по возрастанию PSNR x265")
top.legend()
top.grid(alpha=0.3)
bottom.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/psnr.png", dpi=150)

# фрагмент изображения с наибольшим приростом NAFNet над QECNN: x265 | QECNN | NAFNet | оригинал
i = int((scores[:, 2] - scores[:, 1]).argmax())
with torch.no_grad():
    x = comp[i : i + 1].to(device)
    images = [x, qecnn(x), nafnet(x).clamp(0, 1), raw[i : i + 1]]
names = [f"x265: {scores[i, 0]:.2f} dB", f"QECNN: {scores[i, 1]:.2f} dB", f"NAFNet: {scores[i, 2]:.2f} dB", "оригинал"]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
for ax, im, name in zip(axes, images, names):
    ax.imshow(im[0, :, 80:240, 140:340].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    ax.set_title(name)
    ax.axis("off")
fig.suptitle(f"тестовое изображение {i}")
fig.tight_layout()
fig.savefig(f"results/example_{i}.png", dpi=150)
print(f"Сохранено: results/psnr.csv, results/psnr.png, results/example_{i}.png")
