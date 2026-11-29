"""Demo amaçlı sentetik örnek veri üretir (gerçek benchmark verisi DEĞİLDİR)."""

from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent.parent / "datasets"
out.mkdir(exist_ok=True)
rng = np.random.default_rng(7)

# 3 Gauss kümesi (250 nokta) ve etiket sütunu (algoritma etiketi kullanmaz)
centers = np.array([[2.0, 6.0], [7.0, 6.5], [4.5, 1.5]])
sizes = [85, 85, 80]
pts = np.vstack([c + rng.normal(0, 0.7, (s, 2)) for c, s in zip(centers, sizes)])
labels = np.repeat([0, 1, 2], sizes)

with (out / "sample_3blobs.csv").open("w", encoding="utf-8") as f:
    f.write("x,y,label\n")

    for (x, y), lab in zip(pts, labels):
        f.write(f"{x:.4f},{y:.4f},{lab}\n")

# İki yarım ay (300 nokta): single-linkage'ın başarılı olduğu örnek
t = rng.uniform(0, np.pi, 150)
a = np.c_[np.cos(t), np.sin(t)] + rng.normal(0, 0.06, (150, 2))
b = np.c_[1 - np.cos(t), 0.4 - np.sin(t)] + rng.normal(0, 0.06, (150, 2))

moons = np.vstack([a, b])

with (out / "sample_two_moons.csv").open("w", encoding="utf-8") as f:
    f.write("x,y,label\n")

    for i, (x, y) in enumerate(moons):
        f.write(f"{x:.4f},{y:.4f},{0 if i < 150 else 1}\n")
        
print("Örnek veriler yazıldı:", out)
