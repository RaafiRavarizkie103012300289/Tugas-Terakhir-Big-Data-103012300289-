# Analisis Sentimen Ulasan Produk Tokopedia dengan Apache Spark

Model machine learning untuk mengenali **ulasan negatif** di Tokopedia dan menemukan pola perilaku pelanggan. Seluruh data diolah dengan Apache Spark.

Tugas Besar mata kuliah **Artificial Intelligence dan Big Data**, Program Studi Informatika, Fakultas Informatika.
**Raafi Ravarizkie** (103012300289)

## Ringkasan

| | |
|---|---|
| Data | 574.578 ulasan mentah, November 2017 sampai November 2025 |
| Tantangan | Ulasan negatif hanya 2,7% dari data berlabel |
| Model terbaik | Linear SVM (F1 negatif 0,653, PR-AUC 0,664) |
| Hasil utama | 72% ulasan negatif tertangkap, dengan precision 60% |

## Dataset

[Tokopedia Product and Review Dataset](https://www.kaggle.com/datasets/musabiam/tokopedia-product-and-review-dataset) dari Kaggle (CSV, 361,7 MB, 25 kolom). Dataset diunduh otomatis oleh notebook, sehingga tidak disimpan di repositori ini.

| Tahap | Jumlah ulasan |
|---|---:|
| Mentah | 574.578 |
| Valid | 484.040 |
| Tanpa duplikat | 387.109 |
| Berlabel (tanpa bintang 3) | 378.965 |
| Unik, label konsisten | 313.802 |

Label dibuat dari rating: bintang 1-2 **negatif**, bintang 4-5 **positif**, dan bintang 3 netral (tidak dipakai melatih).

## Alur Kerja

```mermaid
flowchart LR
    A["Dataset Kaggle"] --> B["Parse dan explode"]
    B --> C["Cleaning dan normalisasi"]
    C --> D["Pelabelan"]
    D --> E["TF-IDF unigram + bigram"]
    E --> F["Naive Bayes, Logistic Regression, Linear SVM"]
    F --> G["Evaluasi dan insight"]
```

- **Spark SQL dan DataFrame** untuk membaca, mengurai, membersihkan, dan mengagregasi data.
- **Spark ML Pipeline** untuk pembentukan fitur dan pelatihan model.
- **Tanpa Python UDF** dalam pengolahan teks.

Data pemodelan dibagi 70% latih, 15% validasi, dan 15% uji (seed 42). Hyperparameter dan ambang keputusan dipilih pada data validasi. Bobot kelas dipakai untuk menangani data yang tidak seimbang.

## Cara Menjalankan

Berkas utama: `Analisis_Sentimen_Ulasan_Produk_Tokopedia_dengan_Apache.ipynb`

### Google Colab (disarankan)

1. Unduh notebook dari repositori ini, lalu unggah ke [Google Colab](https://colab.research.google.com/).
2. Pilih **Runtime > Run all**.

### Komputer lokal

Kebutuhan: Python 3, Java 17 atau lebih baru, dan Jupyter.

```bash
pip install pyspark kagglehub pandas numpy matplotlib scikit-learn jupyter
jupyter notebook
```

Buka notebook, lalu jalankan semua sel. Memori driver Spark diatur 8 GB; sesuaikan `spark.driver.memory` bila perlu.

Untuk memakai dataset yang sudah diunduh, isi variabel lingkungan `DATA_DIR` sebelum membuka Jupyter:

```bash
export DATA_DIR=/path/ke/folder/dataset    # Linux atau macOS
set DATA_DIR=C:\path\ke\folder\dataset     # Windows (Command Prompt)
```

Grafik hasil analisis tersimpan di folder `hasil/`.

## Hasil

### Kinerja model pada data uji (47.282 ulasan)

| Metrik | Naive Bayes | Logistic Regression | Linear SVM |
|---|---:|---:|---:|
| Precision negatif | 0,604 | 0,560 | 0,598 |
| Recall negatif | 0,678 | 0,675 | **0,719** |
| F1 negatif | 0,639 | 0,612 | **0,653** |
| ROC-AUC | 0,977 | 0,974 | **0,978** |
| PR-AUC | 0,656 | 0,632 | **0,664** |

Selisih antarmodel kecil dan berasal dari satu kali pembagian data.

### Pola perilaku pelanggan

Persentase ulasan negatif, dibandingkan dengan rata-rata 2,7%:

- **Panjang ulasan:** 9,5% pada ulasan lebih dari 25 kata, dan 1,7% pada ulasan 1-3 kata.
- **Harga:** 3,8% pada produk di bawah Rp25 ribu, dan 2,0% pada produk Rp500 ribu ke atas.
- **Kategori:** 5,3% pada alat tulis kantor, dan 1,1% pada komputer dan laptop.
- **Produk:** satu produk pewarna pakaian mencapai 14,9%.
- **Waktu:** 0,55% pada 2018, sekitar 2% pada 2021-2024, dan 3,65% pada 2025.

Angka-angka ini menunjukkan hubungan, bukan sebab-akibat.

## Keterbatasan

- Label berasal dari rating, sehingga bisa tidak sesuai dengan isi ulasan.
- Model berbasis hitungan kata belum memahami negasi dengan baik.
- Analisis topik memakai kamus kata kunci, sehingga hanya indikatif.
- Spark dijalankan dalam mode lokal, belum diuji pada klaster.
- Parser bawaan gagal membaca daftar ulasan yang memuat apostrof, tanda petik, atau spasi khusus, sehingga seluruh ulasan produk tersebut hilang. Jumlah yang hilang belum diukur.

## Pengembangan Lanjutan

- Memperbaiki parser daftar ulasan, lalu menjalankan ulang analisis.
- Mencoba IndoBERT.
- Analisis topik berbasis model.
- Menguji pipeline pada klaster Spark.

## Tautan

- [Video penjelasan proyek](https://drive.google.com/file/d/1FM7vbt0ye5q7-6-X3M3gC97DnBZeCju_/view?usp=sharing)
- [Dataset di Kaggle](https://www.kaggle.com/datasets/musabiam/tokopedia-product-and-review-dataset)
