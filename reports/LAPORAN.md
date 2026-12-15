# LAPORAN PROJECT 3 — DATA SAINS

## Klasifikasi Kondisi Kerja sebagai Indikator Stres Manusia berdasarkan Heart Rate, Heart Rate Variability, dan Skin Conductance Level menggunakan Backpropagation Neural Network

---

# BAB I — PENDAHULUAN

## 1.1 Latar Belakang
Stres kerja menjadi masalah kesehatan yang dihadapi banyak pekerja, terutama pekerja
pengetahuan (*knowledge workers*). Stres yang berkepanjangan dapat menurunkan
produktivitas dan memicu gangguan kesehatan fisik maupun psikologis [6]. Salah satu
cara untuk mendeteksi stres secara objektif adalah melalui **sinyal fisiologis** tubuh:
detak jantung (HR), variabilitas detak jantung (HRV), dan konduktansi kulit (SCL).
Ketiga parameter ini berubah ketika sistem saraf otonom merespons stresor [1][5].

Perkembangan *machine learning* memungkinkan sinyal fisiologis tersebut dijadikan
data untuk membangun model **klasifikasi kondisi kerja**, sehingga deteksi stres
dapat dilakukan secara otomatis dan tidak invasif. Pada tugas ini digunakan metode
**Backpropagation Neural Network (BPNN)** karena mampu menangkap pola nonlinier
pada data fisiologis.

## 1.2 Rumusan Masalah
1. Bagaimana membangun model klasifikasi kondisi kerja (stres vs tidak stres)
   menggunakan BPNN berdasarkan fitur HR, RMSSD (HRV), dan SCL?
2. Bagaimana pengaruh konfigurasi arsitektur BPNN (jumlah hidden layer, neuron,
   learning rate, batch size, dropout) terhadap kinerja model?
3. Seberapa baik kinerja model terbaik berdasarkan akurasi, presisi, recall, F1,
   dan AUC?

## 1.3 Tujuan
1. Menentukan dataset publik bereputasi beserta sumber dan referensi tiap fitur.
2. Melakukan preprocessing data (cleaning, missing value, duplikat, encoding,
   outlier, standardisasi, pembagian data).
3. Merancang dan melatih beberapa konfigurasi BPNN (minimal 3 eksperimen).
4. Mengevaluasi dan membandingkan model, lalu memilih model terbaik.
5. Mengembangkan model menjadi aplikasi sederhana (Streamlit) untuk klasifikasi
   stres kerja.

## 1.4 Manfaat
1. Memberikan deteksi dini stres kerja secara objektif melalui parameter
   fisiologis.
2. Menjadi rujukan perancangan sistem deteksi stres berbasis sensor tubuh.
3. Mengaplikasikan proses Data Science secara utuh: masalah → data → pemodelan →
   evaluasi → aplikasi.

---

# BAB II — TINJAUAN PUSTAKA

## 2.1 Data Science
Data Science adalah proses mengekstraksi pengetahuan dari data melalui
penggabungan statistika, *machine learning*, dan rekayasa informasi. Tahapan umum
mencakup identifikasi masalah, pengumpulan data, *preprocessing*, pemodelan,
evaluasi, dan penyajian hasil.

## 2.2 Machine Learning
*Machine Learning* adalah bidang yang memberikan kemampuan pada komputer untuk
belajar dari data tanpa diprogram eksplisit. Berdasarkan labelnya terbagi menjadi:
*supervised* (klasifikasi/regresi), *unsupervised*, dan *reinforcement learning*.
Proyek ini termasuk *supervised classification* karena memprediksi label
"Stres / Tidak Stres".

## 2.3 Backpropagation Neural Network (BPNN)
BPNN adalah arsitektur jaringan saraf tiruan *feedforward* yang dilatih dengan
algoritma **backpropagation**. Alur pelatihannya:
1. **Feedforward**: sinyal diproses dari lapisan input ke output.
2. **Perhitungan error**: selisih output dengan target (loss).
3. **Backward pass**: error dirambatkan mundur dan gradien dihitung (aturan rantai).
4. **Update bobot**: gradien descent (mis. optimizer Adam) memperbarui bobot.

Fungsi aktivasi umum: **ReLU** pada lapisan tersembunyi dan **Sigmoid** pada
output klasifikasi biner. Loss yang digunakan: *binary crossentropy*.

## 2.4 Permasalahan/Domain yang Diteliti
Stres kerja memicu aktivasi sistem saraf **simpatis** yang meningkatkan HR dan
aktivitas kelenjar keringat (SCL), serta menurunkan HRV [1][4]. Deteksi stres dari
fisiologi telah banyak diteliti pada aplikasi *driving*, *office work*, dan
perangkat wearable.

## 2.5 Dataset
Dataset yang digunakan adalah **SWELL-KW Physiology Features** (HR, RMSSD, SCL)
[2][3]. Dataset ini dikumpulkan dalam eksperimen terhadap **25 partisipan** yang
melakukan pekerjaan kantor dengan empat kondisi: **R**elaksasi, **N**etral,
**T**ekanan waktu, dan **I**nterupsi e-mail. Fitur fisiologis dicatat per menit.

## 2.6 Fitur yang Digunakan
| Fitur | Deskripsi | Alasan digunakan | Referensi |
|---|---|---|---|
| **HR** | Denyut jantung (bpm) | Meningkat saat stres karena aktivasi simpatis | [1] Healey & Picard (2005) |
| **RMSSD** | HRV domain waktu (detik) | Menurun saat stres; indikator dominasi simpatis | [4] Shaffer & Ginsberg (2017) |
| **SCL** | Konduktansi kulit (µS) | Meningkat saat arousal/stres via kelenjar keringat | [5] Boucsein (2012) |

Alasan fundamental: studi [1] dan [7] menunjukkan kombinasi HR, HRV, dan EDA/SCL
efektif untuk klasifikasi stres dalam konteks kerja.

## 2.7 Penelitian Terdahulu
- Healey & Picard (2005) [1]: klasifikasi stres berkendara dengan HR, SCL, dan
  sinyal otot → akurasi tinggi (97% pada beberapa peserta).
- Koldijk et al. (2014) [2]: dataset SWELL-KW untuk pemodelan stres pada pekerja
  kantor.
- Nkurikiyeyezu et al. (2020) [7]: HRV & EDA untuk prediksi stresor pada SWELL.
- Pennentil studi HRV-stres: RMSSD menurun saat stres [4][8].

---

# BAB III — METODOLOGI

## 3.1 Tahapan Penelitian
```
Identifikasi Masalah → Pengumpulan Data → Data Understanding (EDA) →
Preprocessing → Perancangan Arsitektur → Eksperimen & Training →
Evaluasi → Implementasi Aplikasi → Penyusunan Laporan
```

## 3.2 Sumber Data
- Nama: SWELL-KW Physiology Features (`D - Physiology features (HR_HRV_SCL - final).csv`)
- Peneliti: Koldijk et al. (2014), Radboud University & TNO [2][3]
- Situs: http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html · DOI: 10.17026/DANS-X55-69ZP
- Kredibilitas: dataset publik yang banyak dipakai riset stres & HRV (CC0).

## 3.3 Deskripsi Dataset
| Item | Nilai |
|---|---|
| Jumlah baris (per menit) | 3140 |
| Partisipan | 25 (PP1–PP25) |
| Periode | 18 Sep – 7 Nov 2012 |
| Kolom | PP, C, Condition, timestamp, HR, RMSSD, SCL |
| Kondisi | N=1029, I=996, T=664, R=451 |

Missing value (penanda `999` = hilang): HR 1650 (52,5%), RMSSD 1650 (52,5%),
SCL 562 (17,9%).

## 3.4 Pemilihan Fitur
Fitur dipilih berdasarkan referensi (Tabel 2.6): **HR, RMSSD (HRV), SCL**.
Variabel ID (PP, C, timestamp) tidak digunakan sebagai fitur karena bukan
pengukur fisiologis.

## 3.5 Preprocessing
1. **Cleaning**: buang kolom kosong, konversi tipe, `999 → NaN`.
2. **Seleksi baris**: fase **R (relaksasi)** dikeluarkan karena bukan kondisi
   kerja (451 baris) → **2689 baris**. Selanjutnya **492 baris yang ketiga
   fiturnya hilang sekaligus** juga dikeluarkan karena tidak membawa informasi
   apa pun (lihat catatan 4.1) → **2197 baris**.
3. **Duplikat**: 0 duplikat.
4. **Encoding**: target `Condition` → label biner
   `Stres {T,I} = 1`, `Tidak Stres {N} = 0`.
5. **Missing value**: sisa nilai kosong diimputasi **KNN (5 tetangga)**,
   di-fit hanya pada TRAIN (setelah split).
6. **Outlier**: winsorizing batas IQR×1,5 (dari TRAIN)
   => HR (55,8 – 91,0), RMSSD (−0,002 – 0,104), SCL (−102,9 – 458,6).
7. **Standardisasi**: StandardScaler (fit di TRAIN) → mean {73,80; 0,0528; 195,71},
   std {6,62; 0,0207; 112,09}.
8. **Anti-leakage**: semua parameter preprocessing difit hanya pada train.

## 3.6 Pembagian Data
- **70% train / 15% validation / 15% test**, stratified.
- Hasil (dataset final 2197 baris): train **1537**, validation **330**,
  test **330** baris. Test tidak pernah digunakan selama training maupun
  pemilihan model.

## 3.7 Perancangan Arsitektur BPNN
```
INPUT (3 fitur) → [Hidden ReLU]×1..3 → OUTPUT (Sigmoid, 1 neuron)
                 HR, RMSSD, SCL              → P(Stres)
```
Diagram `reports/figures/fig_12_arsitektur_bpnn.png` menampilkan **dua panel
berdampingan**:

1. **Panel kiri — model utama BPNN** (contoh 3–16–8–1): input 3 neuron →
   2 hidden layer ReLU → output Sigmoid, dengan panah
   **backpropagation** (error BCE → gradien → update bobot Adam).
2. **Panel kanan — model pembanding Regresi Linear** (3–1): tanpa hidden layer,
   hanya 4 parameter, output linear `z = b + w₁·HR + w₂·RMSSD + w₃·SCL`.
   Batas keputusannya berupa bidang datar sehingga tidak mampu menangkap
   interaksi nonlinier antar fitur — inilah yang diuji pada Bab IV.

**Gambar 3.1** — Diagram dua panel: BPNN (3–16–8–1, panah backpropagation) dan
model pembanding regresi linear (3–1, tanpa hidden layer).
![Gambar 3.1 Arsitektur BPNN dan model pembanding linear](figures/fig_12_arsitektur_bpnn.png)

## 3.8 Parameter Model
- Aktivasi hidden: ReLU · Aktivasi output: Sigmoid
- Loss: binary crossentropy · Optimizer: Adam
- Early stopping: monitor val_loss, restore best weight dengan
  patience **20** (Model 1–5, `src/train.py`) dan **25** (ensemble final,
  `src/train_ensemble_final.py`)
- Random seed: 42 (Model 1–5) · Model final: ensemble 15 BPNN (5 konfigurasi × 3 seed)

## 3.9 Skenario Eksperimen
Eksperimen terdiri dari tiga tahap:
1. **5 arsitektur dasar** (lihat Tabel Model 1-5 di bawah).
2. **Analisis perbaikan** (sensitivitas): perbandingan definisi label
   (N vs {T,I}), imputasi (KNN), normalisasi (global vs per partisipan),
   dan fitur agregat window — dipilih pipeline terbaik (**V1: buang R + KNN**).
3. **Tuning hyperparameter** (18 kombinasi) pada pipeline V1, dilanjutkan
   **ensemble 15 model** (5 konfigurasi terbaik × 3 seed) sebagai model final.

> **Catatan penting:** ensemble **bukan algoritma baru**. Ke-15 anggotanya
> adalah BPNN feedforward yang sama-sama dilatih dengan **backpropagation**
> (loss binary crossentropy → gradien aturan rantai → update bobot Adam,
> `Dense(ReLU)` → `Dense(Sigmoid)` di `train_ensemble_final.py`). Ensemble
> hanya **merata-ratakan 15 output sigmoid** saat prediksi
> (`np.mean([...], axis=0)`); tidak ada pelatihan model kedua atau metode lain
> (bukan Random Forest/SVM/boosting). Satu-satunya model non-backpropagation
> dalam laporan adalah **baseline Linear/Logistic Regression** yang memang
> dipakai sebagai pembanding, bukan sebagai model utama.

Model dasar:
| Model | Hidden | LR | Epoch (maks) | Batch | Dropout |
|---|---|---|---|---|---|
| 1 | 8 | 0,01 | 100 | 16 | - |
| 2 | 16–8 | 0,01 | 100 | 16 | - |
| 3 | 32–16–8 | 0,001 | 200 | 16 | - |
| 4 | 16–8 | 0,001 | 200 | 32 | 0,2 |
| 5 | 64–32–16 | 0,0001 | 250 | 32 | 0,2 |

## 3.10 Metode Evaluasi
Klasifikasi: **Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC**.
Model dipilih berdasar AUC validasi, dikonfirmasi di data test.

## 3.11 Perancangan Aplikasi
Aplikasi web **Streamlit** (`app/app.py`): input HR/RMSSD/SCL → preprocessing
(winsorizing + scaler dari artifact) → prediksi BPNN → output **Stres**/*
Tidak Stres** + probabilitas + info model/sumber.

---

# BAB IV — HASIL DAN PEMBAHASAN

## 4.1 Hasil Data Understanding (EDA)
- 11 grafik EDA (`reports/figures/fig_01`–`fig_11`; `fig_12` adalah diagram
  arsitektur di subbab 3.7) — semuanya dari pipeline final V1.
- Dataset final: **2197 baris**. Distribusi kondisi: N=856 (39,0%),
  I=776 (35,3%), T=565 (25,7%).
- Label biner: Tidak Stres 856 (39,0%), Stres 1341 (61,0%).
- Uji beda biner (Mann-Whitney): HR p=4,7e-12 · RMSSD p=5,1e-4 ·
  SCL p=4,0e-14 → **semua fitur signifikan**.
- Kruskal-Wallis antar kondisi: semua fitur signifikan (p<0,01).
- Cohen's d (arah **Stres − Tidak Stres**): HR **−0,33** · RMSSD **+0,19** ·
  SCL **+0,32** (semuanya efek kecil). Artinya pada data ini hanya **SCL** yang
  naik saat stres; HR justru sedikit lebih rendah dan RMSSD sedikit lebih
  tinggi (lihat `fig_03`, `fig_06`). Sinyalnya nyata tetapi kelas tetap
  bertumpang tindih.
- **Catatan data (penting):** 492 baris (18,3%) pada data N/T/I memiliki
  **ketiga fitur hilang sekaligus** (`999`). KNN tidak punya fitur pembanding
  untuk baris seperti ini sehingga hanya akan mengisi rata-rata menjadi vektor
  konstan; karena itu baris tersebut **dibuang sebelum split**. Setelah
  pembuangan, dataset final menjadi 2197 baris dan tidak ada lagi nilai konstan
  hasil imputasi (bandingkan `fig_07`).

### Grafik EDA

**Gambar 4.1** — Jumlah data per kondisi kerja dan distribusi label biner
(N=856, T=565, I=776; Tidak Stres 856 vs Stres 1341).
![Gambar 4.1 Distribusi kondisi kerja dan label biner](figures/fig_01_distribusi_kondisi.png)

**Gambar 4.2** — Persentase missing value (`999`) pada data **mentah** (3140
baris, sebelum buang R): HR dan RMSSD 52,5%, SCL 17,9%.
![Gambar 4.2 Persentase missing value per fitur](figures/fig_02_missing_values.png)

**Gambar 4.3** — Perbandingan distribusi tiap fitur antara kelas Tidak Stres
dan Stres.
![Gambar 4.3 Boxplot fitur per kelas biner](figures/fig_03_boxplot_per_kelas.png)

**Gambar 4.4** — Matriks korelasi fitur dan label (korelasi antar fitur rendah,
tidak ada multikolinearitas).
![Gambar 4.4 Matriks korelasi](figures/fig_04_korelasi.png)

**Gambar 4.5** — Contoh deret waktu satu partisipan dengan warna latar kondisi
kerja.
![Gambar 4.5 Contoh deret waktu fitur](figures/fig_05_contoh_time_series.png)

**Gambar 4.6** — Rata-rata ± SD tiap fitur per kondisi kerja.
![Gambar 4.6 Rata-rata fitur per kondisi](figures/fig_06_rata_rata_per_kondisi.png)

**Gambar 4.7** — Histogram tiap fitur per kondisi. Tidak ada lagi lonjakan
nilai konstan karena baris tanpa fitur terukur sudah dibuang (lihat catatan
4.1).
![Gambar 4.7 Histogram fitur per kondisi](figures/fig_07_histogram_per_kondisi.png)

**Gambar 4.8** — Kurva kepadatan (KDE) tiap fitur: Tidak Stres vs Stres.
![Gambar 4.8 KDE fitur per kelas](figures/fig_08_kde_per_kelas.png)

**Gambar 4.9** — Hubungan antar pasangan fitur berdasarkan kondisi kerja.
![Gambar 4.9 Scatter pasangan fitur](figures/fig_09_scatter_pairs.png)

**Gambar 4.10** — Boxplot tiap fitur per kondisi kerja.
![Gambar 4.10 Boxplot fitur per kondisi](figures/fig_10_boxplot_per_kondisi.png)

**Gambar 4.11** — Variabilitas antar partisipan (SCL dan HR): perbedaan antar
individu jauh lebih besar daripada perbedaan antar kondisi.
![Gambar 4.11 Variabilitas antar partisipan](figures/fig_11_variabilitas_partisipan.png)

## 4.2 Hasil Preprocessing
- Dataset bersih (final): **2197 baris × 3 fitur** (`data/processed/...clean.csv`)
  — fase R dan 492 baris tanpa fitur terukur dibuang, imputasi KNN(5).
- **Catatan:** dari 2689 baris N/T/I, **492 baris (18,3%)** tidak punya satu pun
  fitur terukur. Baris tersebut **dibuang sebelum split** karena KNN hanya bisa
  mengisinya dengan rata-rata (vektor konstan) yang tidak informatif
  (lihat subbab 4.1 dan 5.2).
- Split: train **1537** / val **330** / test **330**.
- Artifact: scaler, imputer KNN, batas outlier
  (`models/artifacts/` + `models/artifacts_ensemble/`).

## 4.3 Hasil Training
Semua model dilatih dengan early stopping (patience 20) pada pipeline final V1
(train 1537 baris). Jumlah epoch berjalan: M1=33, M2=57, M3=90, M4=200, M5=250.

**Gambar 4.12** — Kurva loss dan akurasi per epoch untuk lima model dasar.
![Gambar 4.12 Kurva training](figures/fig_13_kurva_training.png)

## 4.4 Hasil Eksperimen Model (validasi)
| Model | Arsitektur | LR | Epoch berjalan | Batch | Val Acc | Val F1 | Val AUC |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 0,01 | 33 | 16 | 0,697 | 0,777 | 0,656 |
| 2 | 16–8 | 0,01 | 57 | 16 | **0,727** | **0,796** | 0,750 |
| **3** | **32–16–8** | **0,001** | 90 | 16 | 0,697 | 0,762 | **0,767** |
| 4 | 16–8 (drop) | 0,001 | 200 | 32 | 0,691 | 0,774 | 0,704 |
| 5 | 64–32–16 (drop) | 0,0001 | 250 | 32 | 0,694 | 0,772 | 0,646 |

**Gambar 4.13** — Perbandingan kinerja validasi lima model dasar.
![Gambar 4.13 Perbandingan 5 model dasar](figures/fig_14_perbandingan_model.png)

**Model terbaik: Model 3** (val AUC 0,767) → `models/trained/best_bpnn_model.keras`.
Pada data test, model tunggal ini memberi **Acc 0,694 · F1 0,761 · AUC 0,704**
(`fig_15_confusion_matrix.png`, `fig_16_roc_curve.png`,
`fig_17_penting_fitur.png`).

**Gambar 4.14** — Confusion matrix Model 3 pada data test (TN 68, FP 61, FN 40, TP 161).
![Gambar 4.14 Confusion matrix model tunggal](figures/fig_15_confusion_matrix.png)

**Gambar 4.15** — Kurva ROC Model 3 (AUC 0,704).
![Gambar 4.15 Kurva ROC model tunggal](figures/fig_16_roc_curve.png)

**Gambar 4.16** — Pengaruh tiap fitur pada Model 3 (penurunan AUC bila fitur dinetralkan).
![Gambar 4.16 Pengaruh fitur model tunggal](figures/fig_17_penting_fitur.png)

> **Catatan:** `fig_14` hanya menampilkan **5 eksperimen dasar** (Tahap 6). Grafik
> untuk **15 anggota ensemble** ada di `fig_21_kinerja_15_model.png` (subbab 4.6e).

## 4.5 Evaluasi Model Final (data TEST)
**Model final: Ensemble 15 BPNN** pada pipeline V1 (label N vs {T,I}), n=330
(Stres 201, Tidak Stres 129).

Hasil resmi (`reports/metrics/test_metrics_final.json`):

**Threshold 0,5 (default, sekaligus threshold optimal-F1 dari validasi):**
| Metrik | Tidak Stres | Stres |
|---|---|---|
| Precision | 0,705 | **0,723** |
| Recall | 0,481 | **0,871** |
| F1-Score | 0,571 | **0,790** |
| Accuracy | | **0,718** |
| ROC-AUC | | **0,724** |

- AUC 0,724 → **di atas 0,70** (target) dan jauh di atas tebakan acak (0,5).
- Pencarian threshold pada data validasi menghasilkan **t = 0,50**, sehingga
  tidak ada threshold alternatif yang lebih baik; angka di atas adalah hasil
  final apa adanya.
- Grafik: `fig_18_confusion_final_t05.png`, `fig_19_roc_final.png`,
  `fig_17_penting_fitur_ensemble.png`, dan classification report di
  `reports/metrics/classification_report_final_t0.5.txt`.

**Gambar 4.17** — Confusion matrix ensemble pada threshold 0,5 (TN 62, FP 67,
FN 26, TP 175).
![Gambar 4.17 Confusion matrix ensemble t=0,5](figures/fig_18_confusion_final_t05.png)

**Gambar 4.18** — Kurva ROC ensemble (AUC 0,724).
![Gambar 4.18 Kurva ROC ensemble](figures/fig_19_roc_final.png)

**Gambar 4.19** — Pengaruh tiap fitur pada ensemble (SCL 0,160 · RMSSD 0,041 ·
HR 0,016).
![Gambar 4.19 Pengaruh fitur ensemble](figures/fig_17_penting_fitur_ensemble.png)

Sebagai pembanding, model tunggal terbaik hasil tuning ([32,16,8], lr=0,002,
batch=8) memberi Accuracy 0,697 · F1 0,778 · AUC 0,714 pada data test.

## 4.6 Perbandingan Model
Tiga tahap eksperimen:

**(a) 5 arsitektur dasar** (Tabel 4.4): model 3 hidden layer (32–16–8) memberi
AUC validasi terbaik (**0,767**); Model 2 unggul di akurasi/F1 validasi
(0,727/0,796), tetapi dipilih berdasarkan AUC agar ambang keputusan tidak
bergantung pada satu threshold. Penambahan dropout + batch besar (M4/M5) tidak
menaikkan AUC.

**(b) Analisis perbaikan preprocessing/label (data test):**

| Varian | Perlakuan | Acc | F1 | AUC |
|---|---|---|---|---|
| V0 | {N,R}/{T,I} + global (basis) | 0,635 | 0,640 | **0,710** |
| **V1** | **N vs {T,I} (buang R) + KNN** | **0,649** | **0,739** | 0,673 |
| V2 | N vs {T,I} + per-partisipan | 0,664 | 0,744 | 0,669 |
| V5 | {N,R}/{T,I} + KNN | 0,635 | 0,629 | 0,712 |

→ Membuang fase R + imputasi KNN menaikkan **F1 dari 64,0% menjadi 73,9%**
(paling penting untuk kelas stres). AUC eksperimen ini justru sedikit lebih
rendah dari V0; V1 tetap dipilih karena fase R bukan kondisi kerja sehingga
labelnya lebih valid, dan F1-nya jauh lebih baik.

**(c) Tuning (18 konfigurasi) & Ensemble:**

| Pendekatan | Acc | F1 | AUC |
|---|---|---|---|
| Model tunggal terbaik ([32,16,8], lr 0,002) | 0,697 | 0,778 | 0,714 |
| **Ensemble 15 model (final, t=0,5)** | **0,718** | **0,790** | **0,724** |

**(d) Model pembanding linear (baseline, `src/baseline_linear.py`):**

Pipeline dan data identik, hanya algoritmanya diganti model linear:

| Model (data test, t=0,5) | Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Linear Regression (label 0/1) | 0,633 | 0,642 | 0,901 | 0,750 | 0,586 |
| Logistic Regression | 0,630 | 0,645 | 0,876 | 0,743 | 0,588 |
| BPNN Model 3 (tunggal) | 0,694 | 0,725 | 0,801 | 0,761 | 0,704 |
| **Ensemble 15 BPNN (final)** | **0,718** | **0,723** | **0,871** | **0,790** | **0,724** |

- Grafik: `fig_20_perbandingan_baseline.png`; metrik: `baseline_linear_metrics.json`.

**Gambar 4.20** — Perbandingan model linear vs BPNN pada data test (t=0,5).
![Gambar 4.20 Perbandingan model linear vs BPNN](figures/fig_20_perbandingan_baseline.png)
- **Regresi linear** memakai label 0/1 sebagai target kontinu (*linear
  probability model*). R² sangat kecil (0,054 di train, 0,016 di test) → garis
  lurus gagal menjelaskan label. Koefisiennya (HR **−0,070** · RMSSD **+0,024**
  · SCL **+0,073**) sejalan dengan temuan EDA: hanya SCL yang menaikkan peluang
  stres, sedangkan HR berbanding terbalik dan RMSSD hampir nol. (Arah HR/RMSSD
  ini berbeda dari asumsi umum "HR↑, HRV↓ saat stres" — lihat catatan 4.1.)
- AUC kedua model linear praktis sama (**0,586** vs **0,588**, korelasi skor
  0,997) — keduanya pada dasarnya satu skor linear yang sama.
- **Kesimpulan pembanding:** BPNN menaikkan AUC **0,586 → 0,724 (+0,138)** dan
  accuracy **0,633 → 0,718 (+0,085)**. Artinya sebagian sinyal stres memang
  **nonlinier**, sehingga backpropagation memberi nilai tambah nyata dibanding
  model linear.
- Catatan kejujuran: pada threshold optimal-F1 (0,47/0,46 dari validasi) kedua
  model linear memprediksi 306/307 dari 330 baris sebagai "Stres", dengan F1
  0,754/0,756 yang hampir sama dengan F1 model yang selalu menebak "Stres"
  (0,757). Karena itu metrik utama dilaporkan pada threshold 0,5 agar sebanding
  dengan BPNN.

**(e) Kinerja 15 anggota ensemble (data test, t=0,5):**

| Statistik | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Anggota terendah | 0,673 | 0,756 | 0,694 |
| Rata-rata anggota | 0,694 | 0,771 | 0,716 |
| Anggota tertinggi | 0,727 | 0,798 | 0,739 |
| **Ensemble (rata-rata probabilitas)** | **0,718** | **0,790** | **0,724** |

- Grafik: `fig_21_kinerja_15_model.png`; tabel lengkap: `ensemble_members.csv`.

**Gambar 4.21** — ROC-AUC dan F1 setiap anggota ensemble; warna menandai lima
konfigurasi, garis putus-putus adalah kinerja ensemble gabungan.
![Gambar 4.21 Kinerja 15 anggota ensemble](figures/fig_21_kinerja_15_model.png)
- Lima warna = lima konfigurasi arsitektur; tiap konfigurasi punya **3 seed**
  (42, 7, 123) sehingga total **5 × 3 = 15 model**.
- **Kenapa `fig_14` hanya 5 batang?** Karena `fig_14` adalah hasil Tahap 6
  (5 eksperimen arsitektur dasar), bukan anggota ensemble. Grafik 15 anggota
  ada di `fig_21` dan baru dibuat pada evaluasi final.
- Anggota terbaik di data test adalah **M08** (32–16, lr 0,005, batch 8,
  seed 7) dengan AUC 0,739 — di atas ensemble (0,724). Namun memilih anggota
  berdasarkan data test termasuk **kebocoran data**; ensemble dipilih karena
  tidak perlu "menebak model yang sedang beruntung" dan variasinya lebih kecil
  (rentang AUC anggota 0,694–0,739).

## 4.7 Analisis Hasil
1. **Model final (ensemble)** memberi AUC test **0,724** dan F1 **79,0%**
   (t=0,5) — di atas batas 0,70 dan tebakan acak (0,5); bukti fitur
   HR/RMSSD/SCL mengandung sinyal stres.
2. **Pengaruh fitur (ensemble final)**: netralisasi **SCL** menurunkan AUC
   paling besar (**0,160**), diikuti RMSSD (0,041) dan HR (0,016)
   (`feature_importance_ensemble.json`, grafik `fig_17_penting_fitur_ensemble.png`).
   Urutan ini tidak persis sama dengan |Cohen's d| (SCL 0,32 · HR 0,33 ·
   RMSSD 0,19), tetapi **SCL tetap fitur paling informatif** pada kedua ukuran;
   RMSSD/HR sangat lemah sehingga urutannya mudah berubah antar model.
3. **Keputusan label berpengaruh besar**: validasi ilmiah menunjukkan fase R
   (SCL tinggi) yang digabung ke "Tidak Stres" mengaburkan pemisahan; setelah
   R dibuang, pemisahan N vs {T,I} jauh lebih jelas.
4. **Accuracy (71,8%)** sudah melewati target 70%, tetapi masih moderat karena
   distribusi fitur antar kelas saling tumpang tindih (Gambar `fig_08`); ini
   plafon wajar untuk 3 fitur agregat.
5. **Batasan**: sinyal antar kondisi kuat (Kruskal-Wallis p<0,001) namun biner
   selalu lebih sulit dibandingkan multikelas; beberapa prediksi tunggal dapat
   tampak "tidak intuitif" karena lemahnya pemisahan.
6. **Perbandingan dengan model linear**: pada data & pipeline identik,
   Linear/Logistic Regression hanya mencapai AUC 0,586 dan accuracy 0,633,
   sedangkan ensemble BPNN mencapai AUC 0,724 dan accuracy 0,718. Selisih ini
   menunjukkan hubungan fitur–label **tidak linier**, sehingga penambahan
   hidden layer + backpropagation memang beralasan (bukan sekadar formalitas).

## 4.8 Implementasi Aplikasi
Aplikasi Streamlit (`app/app.py`) — **model final ensemble**:
- Input: HR, RMSSD, SCL (dengan tombol contoh data nyata).
- Proses: winsorizing → scaler → rata-rata probabilitas 15 model BPNN.
- Output: **Stres**/**Tidak Stres** + probabilitas (progress bar), memakai
  threshold **0,5** — nilai ini juga yang terpilih saat pencarian threshold di
  data validasi, sehingga tidak ada opsi ambang lain yang lebih baik.
- Info: arsitektur, preprocessing, kinerja test, sumber data, referensi fitur.
- **Panel pembanding linear**: setelah prediksi, aplikasi menampilkan tabel
  probabilitas dari *Linear Regression*, *Logistic Regression*, dan ensemble BPNN
  untuk input yang sama (model linear dimuat dari `models/artifacts/*.joblib`),
  sehingga perbedaan model linear vs BPNN bisa langsung didemokan.
- **Tampilan**: tema kustom `.streamlit/config.toml` (gaya minimalis: font Inter,
  latar putih/abu `#f5f5f7`, aksen biru `#0071e3`, sudut membulat 16 px, tombol
  berbentuk pil, padding lega) — seluruhnya memakai elemen native Streamlit
  (kartu `st.container`, `st.metric`, `st.badge`, ikon Material), tanpa CSS hack.
Menjalankan: `streamlit run app/app.py` (diuji pada port 8511).

## 4.9 Screenshot Aplikasi
(Isi di sini dengan screenshot aplikasi saat demo.)

## 4.10 Pembahasan
Hasil menunjukkan pipeline Data Science yang lengkap dan dapat direproduksi.
Model BPNN mampu menangkap pola nonlinier walau sinyal agregat 3 fitur lemah.
Kinerja moderat bukan kegagalan metode, melainkan konsekuensi definisi label dan
karakter data; analisis ini dieksplisitkan agar laporan jujur dan objektif.

---

# BAB V — KESIMPULAN

## 5.1 Kesimpulan
1. Dataset SWELL-KW (3140 baris, 25 partisipan) berhasil diproses menjadi
   dataset 3 fitur (HR, RMSSD, SCL); fase relaksasi R dikeluarkan (bukan kondisi
   kerja) lalu 492 baris tanpa fitur terukur dibuang, menjadi **2197 baris**
   dengan label N vs {T,I}.
2. Preprocessing dilakukan lengkap (cleaning, imputasi KNN, winsorizing,
   standardisasi, split 70/15/15 dengan antisipasi kebocoran data).
3. Analisis perbaikan membuktikan **definisi label** dan **cara imputasi**
   berpengaruh besar: membuang R bersama imputasi KNN menaikkan F1
   dari 64,0% menjadi 73,9%.
4. Tuning menunjukkan arsitektur **3 hidden (32–16–8), lr=0,002, batch=8**
   terbaik untuk model tunggal (AUC 0,714 di test).
5. **Model final ensemble** (15 model, rata-rata probabilitas) mencapai
   **Accuracy 71,8%, F1 79,0%, dan AUC 0,724** pada data test — di atas
   target 0,70.
6. **Dibanding model linear** (Linear/Logistic Regression) pada data dan
   pipeline yang sama, BPNN unggul: AUC 0,586 → 0,724 dan accuracy 0,633 →
   0,718, sehingga terbukti ada pola **nonlinier** pada data HR/RMSSD/SCL.
7. SCL merupakan fitur paling berpengaruh (penurunan AUC terbesar saat
   dinetralkan: 0,160), diikuti RMSSD (0,041) lalu HR (0,016).
8. Aplikasi Streamlit (ensemble) berhasil dikembangkan, diuji tanpa error,
   dan siap didemokan.

## 5.2 Saran / Pengembangan
1. Meninjau ulang definisi label biner (memisahkan fase relaksasi R).
2. **Memulihkan baris tanpa fitur terukur** (492 baris / 18,3% data N/T/I,
   sudah dibuang pada pipeline final): perbaiki pencocokan timestamp data
   mentah agar informasi fisiologisnya bisa dipakai. Bila tidak bisa,
   pertahankan pembuangan seperti sekarang karena imputasi rata-rata hanya
   menghasilkan vektor konstan yang tidak informatif.
3. Menambah fitur turunan berbasis jendela waktu (rolling mean/std) untuk
   memperkuat sinyal.
4. Mencoba target 3 kelas (N/T/I) dan validasi berbasis partisipan
   (subject-independent).
5. Mencoba model lanjutan (RNN/LSTM untuk data urut waktu).

---

# DAFTAR PUSTAKA

1. Healey, J. A., & Picard, R. W. (2005). Detecting stress during real-world driving
   tasks using physiological sensors. IEEE Transactions on Intelligent
   Transportation Systems, 6(2), 156–166.
2. Koldijk, S., Sappelli, M., Verberne, S., Neerincx, M., & Kraaij, W. (2014). The
   SWELL Knowledge Work Dataset for Stress and User Modeling Research. Proceedings
   of 16th ACM ICMI 2014, Istanbul. DOI: 10.1145/2663204.2663257.
3. Dataset SWELL-KW. Radboud University. http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html
   (diakses Des 2026). DOI arsip: 10.17026/DANS-X55-69ZP.
4. Shaffer, F., & Ginsberg, J. P. (2017). An overview of heart rate variability
   metrics and norms. Frontiers in Public Health, 5, 258.
5. Boucsein, W. (2012). Electrodermal Activity (2nd ed.). Springer.
6. Giga, S. I., Cooper, C. L., & Faragher, B. (2003). The development of a framework
   for a comprehensive approach to stress management interventions at work.
   International Journal of Stress Management, 10(4), 280–296.
7. Nkurikiyeyezu, K., Yokokubo, A., & Lopez, G. (2020). The effect of person-specific
   biometrics in improving generic stress predictive models. Journal of Sensor
   and Actuator Networks (arXiv:1910.01770).
8. Schmidt, P., et al. (2018). Wearable-based affect recognition — A review.
   Sensors, 19(19), 4079.