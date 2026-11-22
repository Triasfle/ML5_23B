#!/usr/bin/env python3
"""Simulasi perhitungan manual Agglomerative Clustering (3 baris data dummy).

Menghitung standardisasi, matriks jarak, tinggi penggabungan (single, complete,
average, Ward), dan silhouette secara manual dengan NumPy, lalu memverifikasinya
terhadap scipy dan scikit-learn.

Output:
  results/data/simulasi_agglomerative_3baris.csv
  results/metrics/simulasi_manual_agglomerative.json
  results/figures/agglomerative_simulasi_dendrogram.png
"""
import json
import sys
from pathlib import Path

import matplotlib
SHOW = "--no-show" not in sys.argv   # tampilkan dendrogram di jendela (juga disimpan)
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[2]
(ROOT / "results/data").mkdir(parents=True, exist_ok=True)
(ROOT / "results/metrics").mkdir(parents=True, exist_ok=True)
(ROOT / "results/figures").mkdir(parents=True, exist_ok=True)

names = ["P1", "P2", "P3"]
X = np.array([[1, 2, 3], [2, 3, 4], [0, 0, 0]], dtype=float)

# 1. Standardisasi: z = (x - mu) / sigma (pembagi n)
mu, sd = X.mean(axis=0), X.std(axis=0)
Z = (X - mu) / sd
print("Data terstandardisasi:\n", Z.round(4))

# 2. Matriks jarak Euclidean
D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
d12, d13, d23 = D[0, 1], D[0, 2], D[1, 2]
print(f"\nd(P1,P2)={d12:.3f}  d(P1,P3)={d13:.3f}  d(P2,P3)={d23:.3f}")
assert d12 < min(d13, d23), "P1-P2 harus pasangan terdekat"

# 3. Tinggi penggabungan kedua untuk tiap linkage
delta1 = (1 * 1 / 2) * d12 ** 2                       # Ward, penggabungan 1
mu_ab = Z[:2].mean(axis=0)
delta2 = (2 * 1 / 3) * np.sum((mu_ab - Z[2]) ** 2)    # Ward, penggabungan 2
heights = {
    "single": min(d13, d23),
    "complete": max(d13, d23),
    "average": (d13 + d23) / 2,
    "ward": float(np.sqrt(2 * delta2)),               # skala scipy: sqrt(2*delta)
}
total_sse = float(((Z - Z.mean(axis=0)) ** 2).sum())
assert np.isclose(delta1 + delta2, total_sse), "jumlah delta Ward harus = total SSE"
print("\nTinggi penggabungan 1 :", round(d12, 3))
for m, h in heights.items():
    print(f"Tinggi penggabungan 2 ({m:8s}): {h:.3f}")
print(f"Ward: delta1={delta1:.3f}, delta2={delta2:.3f}, total SSE={total_sse:.3f}")

# 4. Silhouette untuk k=2: {P1,P2} dan {P3} (cluster 1 titik -> s = 0)
s1 = (d13 - d12) / max(d13, d12)
s2 = (d23 - d12) / max(d23, d12)
sil = (s1 + s2 + 0.0) / 3
print(f"Silhouette: s(P1)={s1:.3f}, s(P2)={s2:.3f}, s(P3)=0 -> rata-rata {sil:.3f}")

# 5. Verifikasi terhadap scipy dan scikit-learn
for m, h in heights.items():
    Zs = linkage(Z, method=m)
    assert np.isclose(Zs[0, 2], d12) and np.isclose(Zs[1, 2], h), m
labels = fcluster(linkage(Z, "ward"), t=2, criterion="maxclust")
assert np.isclose(silhouette_score(Z, labels), sil)
print("\nVerifikasi scipy/sklearn: COCOK")

# 6. Simpan hasil
pd.DataFrame(Z, index=names, columns=["f1", "f2", "f3"]).round(4).to_csv(
    ROOT / "results/data/simulasi_agglomerative_3baris.csv")
with open(ROOT / "results/metrics/simulasi_manual_agglomerative.json", "w") as f:
    json.dump({"jarak": {"P1-P2": d12, "P1-P3": d13, "P2-P3": d23},
               "tinggi_penggabungan_1": d12, "tinggi_penggabungan_2": heights,
               "ward_delta": [delta1, delta2], "total_sse": total_sse,
               "silhouette_k2": sil, "label_ward_k2": labels.tolist()}, f, indent=2)

fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharey=True)
for ax, m in zip(axes.ravel(), heights):
    dendrogram(linkage(Z, method=m), labels=names, ax=ax)
    ax.set_title(f"{m.capitalize()} linkage"); ax.set_ylim(0, 4.6)
fig.suptitle("Dendrogram data dummy (3 baris)")
fig.tight_layout()
fig.savefig(ROOT / "results/figures/agglomerative_simulasi_dendrogram.png", dpi=150)
if SHOW:
    plt.show()
