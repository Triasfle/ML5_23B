# Tambahan untuk README.md (branch `unsupervised`)

Salin bagian di bawah ke README.md. Ubah juga baris tabel status di bagian atas:

```
| Agglomerative Clustering    | Wine Quality     | selesai          |
```

---

## Menjalankan: Agglomerative Clustering

### Simulasi perhitungan manual

```
python3 src/unsupervised/simulasi_manual_agglomerative.py
```

Menghitung standardisasi, jarak, tinggi penggabungan (single, complete, average, Ward), dan silhouette untuk 3 baris data dummy, lalu memverifikasinya terhadap scipy dan scikit-learn. Output: `results/data/simulasi_agglomerative_3baris.csv`, `results/metrics/simulasi_manual_agglomerative.json`, dan `results/figures/agglomerative_simulasi_dendrogram.png`.

### Pipeline Agglomerative Clustering

```
python3 src/unsupervised/agglomerative_clustering.py
```

Alur: muat data red dan white (dari `data/raw/`, atau diunduh dari UCI bila tidak ada) → deduplikasi → standardisasi → dendrogram → bandingkan linkage (ward, complete, average) dan k = 2–6 dengan silhouette, Davies-Bouldin, Calinski-Harabasz → model final Ward → profil cluster, crosstab terhadap quality, scatter plot. Opsi: `--only red`, `--red PATH`, `--white PATH`.

## Hasil utama: clustering

Red dan white dianalisis terpisah (total 5.320 baris setelah deduplikasi). Linkage Ward dipilih karena complete dan average hanya memisahkan outlier (cluster 1–8 baris).

| Data | Linkage, k | Silhouette | Davies-Bouldin | Calinski-Harabasz | Ukuran cluster |
| ---- | ---------- | ---------- | -------------- | ----------------- | -------------- |
| Red (1.359) | Ward, 2 | 0,206 | 1,795 | 216,9 | 1.098 ; 261 |
| White (3.961) | Ward, 3 | 0,185 | 1,590 | 590,2 | 2.505 ; 1.381 ; 75 |

[![Cluster red](results/figures/agglomerative_red_scatter.png)](results/figures/agglomerative_red_scatter.png)

Analisis lengkap ada di [`reports/bagian_agglomerative.md`](reports/bagian_agglomerative.md).

---

# Langkah upload

Paket ini bisa dijalankan sendiri (tanpa repo) dari folder hasil extract:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements_unsupervised.txt
python src\unsupervised\simulasi_manual_agglomerative.py
python src\unsupervised\agglomerative_clustering.py
```

Data diunduh otomatis dari UCI bila `data/raw/` tidak ada.

Untuk meng-upload ke GitHub:

1. Clone repo: `git clone https://github.com/Triasfle/ML5_23B.git`, lalu masuk ke foldernya.
2. Buat branch: `git checkout -b unsupervised`
3. Salin `src/unsupervised`, `results`, `reports`, `notebooks`, dan `presentation` ke root repo (gabungkan dengan folder yang sudah ada, jangan menimpa file Decision Tree).
4. Salin `requirements_unsupervised.txt` ke root repo. **Jangan menimpa `requirements.txt` milik repo**, karena dipakai bagian lain (Decision Tree, ResNet18). Sebagai gantinya, tambahkan satu baris `scipy` ke `requirements.txt` repo.
5. Salin bagian README di atas ke `README.md`, dan ubah status Agglomerative menjadi selesai.
6. Commit dan push:
   ```
   git add .
   git commit -m "Tambah Agglomerative Clustering (unsupervised)"
   git push -u origin unsupervised
   ```
