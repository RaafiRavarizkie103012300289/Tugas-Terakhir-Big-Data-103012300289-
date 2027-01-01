# Analisis Sentimen Ulasan Produk Tokopedia dengan Apache Spark

Mengenali ulasan negatif di Tokopedia secara otomatis dan menemukan pola perilaku pelanggan memakai **Apache Spark** dan machine learning. Datanya 574.578 ulasan mentah (November 2017 sampai November 2025); ulasan negatif hanya 2,7% dari data berlabel.

Tugas Besar mata kuliah Artificial Intelligence dan Big Data.

## Pratinjau

**Contoh output** (peluang sebuah ulasan bernada negatif, model Logistic Regression):

| Ulasan | Peluang negatif |
|---|---:|
| Barang bagus banget, pengiriman cepat, packing rapi. Makasih seller | 0,002 |
| Brg rusak pas sampai, penjual gak mau tanggung jawab | 0,926 |
| Warna beda sama foto, kecewa bgt | 0,916 |
| Tidak mengecewakan, sesuai harga | 0,468 |

Contoh terakhir sebenarnya positif. Model belum memahami negasi sepenuhnya.

**Perbandingan model pada data uji**

![Perbandingan kinerja Naive Bayes, Logistic Regression, dan Linear SVM](assets/perbandingan-model.png)

**Confusion matrix Linear SVM** (47.282 ulasan uji)

![Confusion matrix Linear SVM](assets/confusion-matrix.png)

**Kata yang paling berpengaruh** (Logistic Regression)

![Kata yang mendorong prediksi negatif dan positif](assets/kata-berpengaruh.png)

**Tren ulasan negatif per bulan**

![Persentase ulasan negatif per bulan](assets/tren-bulanan.png)

Sekitar 0,55% pada 2018, sekitar 2% pada 2021-2024, dan 3,65% pada 2025.

## Fitur Utama

- Klasifikasi sentimen positif dan negatif dengan Naive Bayes, Logistic Regression, dan Linear SVM.
- Normalisasi teks bahasa Indonesia, termasuk singkatan seperti `gak`, `brg`, dan `bgt`.
- Fitur TF-IDF unigram dan bigram.
- Analisis keluhan menurut panjang ulasan, harga, kategori, produk, waktu, dan topik. Contohnya, ulasan lebih dari 25 kata negatif 9,5%, dibanding 1,7% pada ulasan 1-3 kata.
- Model terbaik, Linear SVM, menemukan 72% ulasan negatif dengan precision 60% (F1 0,653).

## Tech Stack

| Kebutuhan | Alat |
|---|---|
| Pemrosesan data | Apache Spark (PySpark), Spark SQL |
| Machine learning | Spark MLlib |
| Evaluasi | scikit-learn |
| Visualisasi | Matplotlib |
| Pendukung | pandas, NumPy, kagglehub |
| Lingkungan | Python 3, Jupyter atau Google Colab |

## Instalasi dan Cara Menjalankan

### Prasyarat

- Python 3
- Java 17 atau lebih baru
- Git

### Komputer lokal

```bash
git clone https://github.com/RaafiRavarizkie103012300289/Tugas-Terakhir-Big-Data-103012300289-.git
cd Tugas-Terakhir-Big-Data-103012300289-

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install pyspark kagglehub pandas numpy matplotlib scikit-learn jupyter

jupyter notebook "Analisis_Sentimen_Ulasan_Produk_Tokopedia_dengan_Apache_(1).ipynb"
```

Setelah notebook terbuka, jalankan semua sel.

### Google Colab

Unggah berkas `.ipynb` ke [Google Colab](https://colab.research.google.com/), lalu pilih **Runtime > Run all**.

## Contoh Penggunaan

Untuk mencoba ulasan sendiri, ubah daftar `contoh` pada sel demonstrasi, lalu jalankan ulang sel tersebut setelah model selesai dilatih:

```python
contoh = [
    "Barangnya sesuai foto, pengiriman cepat",
    "Baru dipakai sehari sudah rusak, kecewa",
]
```

## Konfigurasi

Dataset diunduh otomatis dari Kaggle. Untuk memakai dataset yang sudah ada di komputer, atur variabel lingkungan `DATA_DIR` sebelum membuka Jupyter:

```bash
export DATA_DIR=/path/ke/folder/dataset      # Linux atau macOS
$env:DATA_DIR="C:\path\ke\folder\dataset"    # Windows PowerShell
```

Pengaturan lain ada di dalam notebook:

| Pengaturan | Nilai bawaan | Fungsi |
|---|---|---|
| `master` | `local[*]` | Mode lokal, memakai semua inti prosesor |
| `spark.driver.memory` | `8g` | Memori untuk Spark |
| `spark.sql.shuffle.partitions` | `32` | Jumlah partisi saat shuffle |
| `MODEL_ROWS` | `500_000` | Batas jumlah ulasan untuk pemodelan |
| `SEED` | `42` | Seed pembagian data |
| `OUT` | `hasil` | Folder penyimpanan grafik |

## Kontribusi

Proyek ini adalah karya individu. Seluruhnya dikerjakan oleh **Raafi Ravarizkie** (103012300289):
- Pengolahan dan pembersihan data dengan Apache Spark.
- Pelatihan dan evaluasi model.
- Analisis pola perilaku dan visualisasi.
- Dokumentasi: laporan, slide, dan video penjelasan.

## Pengembangan Lanjutan

- Mencoba IndoBERT.
- Analisis topik berbasis model.
- Menguji pipeline pada klaster Spark.

## Kontak

**Raafi Ravarizkie** (103012300289), Program Studi Informatika, Fakultas Informatika
GitHub: [@RaafiRavarizkie103012300289](https://github.com/RaafiRavarizkie103012300289)

## Tautan

- [Video penjelasan proyek](https://drive.google.com/file/d/1Kle8tyTkwOJ_l6hZ2puYZYiSfhwYPqE4/view?usp=drive_link)
- [Dataset di Kaggle](https://www.kaggle.com/datasets/musabiam/tokopedia-product-and-review-dataset)
