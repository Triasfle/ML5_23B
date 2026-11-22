#!/usr/bin/env python3
"""Agglomerative Clustering pada Wine Quality (red dan white, dianalisis terpisah).

Alur: muat data -> deduplikasi -> standardisasi 11 fitur (tanpa quality) ->
dendrogram (sampel 80 baris) -> bandingkan linkage (ward, complete, average) dan
k = 2..6 dengan silhouette, Davies-Bouldin, Calinski-Harabasz dan ukuran cluster ->
model final Ward (k dengan silhouette tertinggi) -> profil cluster, crosstab
terhadap quality, scatter plot.

Tanpa K-Means. Kolom quality tidak dipakai sebagai fitur.

Data dibaca dari data/raw/winequality-{red,white}.csv bila ada; jika tidak ada,
diunduh dari UCI. Lokasi lain bisa diberikan lewat --red dan --white.

Contoh:
  python3 src/unsupervised/agglomerative_clustering.py
  python3 src/unsupervised/agglomerative_clustering.py --only red
  python3 src/unsupervised/agglomerative_clustering.py --no-show   # tanpa jendela grafik

Grafik selalu disimpan ke results/figures/, dan ditampilkan di jendela kecuali --no-show.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
SHOW = "--no-show" not in sys.argv   # grafik ditampilkan di jendela (juga disimpan ke results/figures)
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/"
FILES = {"red": "winequality-red.csv", "white": "winequality-white.csv"}
FIG, MET, DAT = ROOT / "results/figures", ROOT / "results/metrics", ROOT / "results/data"
for d in (FIG, MET, DAT):
    d.mkdir(parents=True, exist_ok=True)


def load(name, path=None):
    local = Path(path) if path else RAW / FILES[name]
    src = local if local.exists() else UCI + FILES[name]
    print(f"[{name}] membaca data dari: {src}")
    df = pd.read_csv(src, sep=";")
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[{name}] {n_raw} baris, {n_raw - len(df)} duplikat dibuang -> {len(df)} baris")
    return df


def analyze(name, df):
    features = [c for c in df.columns if c != "quality"]
    X = StandardScaler().fit_transform(df[features])

    # Dendrogram (sampel 80 baris, Ward)
    idx = np.random.RandomState(42).choice(len(X), 80, replace=False)
    plt.figure(figsize=(10, 4))
    dendrogram(linkage(X[idx], method="ward"), no_labels=True)
    plt.title(f"Dendrogram {name} wine (Ward, sampel 80)"); plt.ylabel("Jarak Ward")
    plt.savefig(FIG / f"agglomerative_{name}_dendrogram.png", dpi=150, bbox_inches="tight")
    if not SHOW:
        plt.close()

    # Bandingkan linkage dan k dengan evaluation metrics
    rows = []
    for link in ["ward", "complete", "average"]:
        for k in range(2, 7):
            lab = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X)
            sizes = np.bincount(lab)
            rows.append((link, k, silhouette_score(X, lab), davies_bouldin_score(X, lab),
                         calinski_harabasz_score(X, lab), sizes.min(), sizes.max()))
    res = pd.DataFrame(rows, columns=["linkage", "k", "silhouette", "davies_bouldin",
                                      "calinski_harabasz", "ukuran_min", "ukuran_max"])
    res.round(3).to_csv(DAT / f"agglomerative_{name}_perbandingan_linkage.csv", index=False)
    print(f"\n=== {name.upper()} === perbandingan linkage dan k")
    print(res.round(3).to_string(index=False))

    # Model final: Ward dengan silhouette tertinggi
    rw = res[res.linkage == "ward"]
    best = rw.loc[rw.silhouette.idxmax()]
    best_k = int(best.k)
    df = df.copy()
    df["cluster"] = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(X)
    sizes = df["cluster"].value_counts().sort_index()
    print(f"\nk terpilih (Ward): {best_k}\n{sizes.to_string()}")

    profile = df.groupby("cluster")[features].mean().round(2).T
    cross = pd.crosstab(df["cluster"], df["quality"])
    cross_n = pd.crosstab(df["cluster"], df["quality"], normalize="index").round(2)
    profile.to_csv(DAT / f"agglomerative_{name}_profil_cluster.csv")
    cross.to_csv(DAT / f"agglomerative_{name}_crosstab_quality.csv")
    print("\nRata-rata fitur per cluster:\n", profile)
    print("\nCrosstab cluster vs quality:\n", cross)
    print("\nProporsi per cluster:\n", cross_n)

    # Scatter: 2 fitur terpenting (Decision Tree, hanya untuk memilih fitur plot)
    dt = DecisionTreeClassifier(random_state=42).fit(X, df["quality"])
    top2 = list(pd.Series(dt.feature_importances_, index=features).nlargest(2).index)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, (fx, fy) in zip(ax, [tuple(top2), ("fixed acidity", "pH")]):
        sc = a.scatter(df[fx], df[fy], c=df["cluster"], cmap="viridis", s=12)
        a.set_xlabel(fx); a.set_ylabel(fy)
    fig.colorbar(sc, ax=ax, label="cluster")
    fig.suptitle(f"Cluster {name} wine (Ward, k={best_k})")
    fig.savefig(FIG / f"agglomerative_{name}_scatter.png", dpi=150, bbox_inches="tight")
    if not SHOW:
        plt.close(fig)

    return {"n_baris": int(len(df)), "linkage": "ward", "k": best_k,
            "silhouette": round(float(best.silhouette), 3),
            "davies_bouldin": round(float(best.davies_bouldin), 3),
            "calinski_harabasz": round(float(best.calinski_harabasz), 1),
            "ukuran_cluster": [int(s) for s in sizes],
            "dua_fitur_terpenting": top2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--red", help="path winequality-red.csv")
    ap.add_argument("--white", help="path winequality-white.csv")
    ap.add_argument("--no-show", action="store_true", help="jangan tampilkan jendela grafik, hanya simpan ke file")
    ap.add_argument("--only", choices=["red", "white"], help="jalankan satu dataset saja")
    a = ap.parse_args()
    paths, summary = {"red": a.red, "white": a.white}, {}
    for name in ([a.only] if a.only else ["red", "white"]):
        summary[name] = analyze(name, load(name, paths[name]))
    out = MET / ("agglomerative_ringkasan.json" if not a.only else f"agglomerative_{a.only}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nRingkasan:\n", json.dumps(summary, indent=2, ensure_ascii=False))
    if SHOW:
        print("\nMenampilkan grafik. Tutup semua jendela grafik untuk mengakhiri.")
        plt.show()


if __name__ == "__main__":
    main()
