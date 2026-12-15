# Slide Presentasi — Project 3 Data Sains

**Klasifikasi Kondisi Kerja sebagai Indikator Stres Manusia menggunakan
Backpropagation Neural Network (HR, HRV/RMSSD, SCL)**

---

## Slide 1 — Judul
Klasifikasi Kondisi Kerja sebagai Indikator Stres Manusia berdasarkan HR, HRV (RMSSD),
dan SCL menggunakan Backpropagation Neural Network
— Kelompok / Nama anggota / Mata Kuliah Data Sains

## Slide 2 — Latar Belakang & Masalah
- Stres kerja menurunkan produktivitas dan kesehatan pekerja (pengetahuan).
- Stres memicu respons fisiologis: HR↑, HRV↓, SCL↑.
- Masalah: bagaimana mendeteksi kondisi kerja (stres/tidak) secara otomatis?
- Solusi: klasifikasi machine learning (BPNN) dari 3 parameter fisiologis.

## Slide 3 — Dataset & Sumber
- SWELL-KW Physiology Features (Koldijk et al., 2014, ICMI) — Radboud U & TNO.
- 3.140 baris (per menit) · 25 partisipan · kondisi R/N/T/I.
- Sumber: cs.ru.nl/~skoldijk/SWELL-KW/ · DOI 10.17026/DANS-X55-69ZP

## Slide 4 — Fitur & Referensi
| Fitur | Peran | Referensi |
|---|---|---|
| HR | ↑ saat stres | Healey & Picard (2005) |
| RMSSD (HRV) | ↓ saat stres | Shaffer & Ginsberg (2017) |
| SCL | ↑ saat arousal | Boucsein (2012) |

## Slide 5 — Preprocessing (Pipeline Final V1)
Cleaning (999→NaN) · **Fase R (relaksasi) dibuang** → 2.689 baris · **492 baris
tanpa fitur terukur dibuang** → 2.197 baris · Label Stres{T,I}=1 / Tidak{N}=0 ·
Imputasi **KNN (k=5)** · Winsorizing outlier IQR 1,5 · StandardScaler ·
Split 70/15/15 stratified (anti-leakage) → 1.537/330/330.

## Slide 6 — Arsitektur BPNN
```
INPUT(3) → Hidden ReLU (1–3 lapis) → OUTPUT Sigmoid(1) → P(Stres)
```
Loss: binary crossentropy · Optimizer: Adam · Early stopping (patience 20;
ensemble 25) ·
**Model final = ensemble 15 BPNN (5 konfigurasi × 3 seed), probabilitas dirata-rata.**
Diagram `fig_12`: panel kiri BPNN, panel kanan **model pembanding Regresi Linear** (tanpa hidden layer).

## Slide 7 — Eksperimen (5 model dasar, validasi)
| Model | Arsitektur | LR | Val Acc | Val AUC |
|---|---|---|---|---|
| 1 | 8 | 0,01 | 0,697 | 0,656 |
| 2 | 16–8 | 0,01 | **0,727** | 0,750 |
| **3** | **32–16–8** | **0,001** | 0,697 | **0,767** |
| 4 | 16–8+drop | 0,001 | 0,691 | 0,704 |
| 5 | 64–32–16+drop | 0,0001 | 0,694 | 0,646 |

Model 3 (AUC terbaik) → lalu di-tuning 18 konfigurasi → dijadikan **ensemble 15 model**.
Grafik `fig_14` = 5 eksperimen dasar; kinerja **15 anggota ensemble** ada di `fig_21`.

## Slide 8 — Evaluasi Model Final (data Test, n=330)
**Ensemble 15 BPNN @ threshold 0,5:**
Accuracy **71,8%** · F1 **79,0%** · **AUC 0,724** · Precision Stres 72,3% ·
Recall Stres 87,1% (175 dari 201 stres tertangkap).
Pencarian threshold di validasi menghasilkan 0,50 (tidak ada ambang lain yang
lebih baik). Grafik: confusion matrix (`fig_18`), ROC (`fig_19`), pengaruh fitur
(`fig_17_penting_fitur_ensemble`).

## Slide 9 — Analisis & Pembanding Linear
- **SCL paling berpengaruh** (AUC turun 0,160 bila dinetralkan) → RMSSD 0,041 → HR 0,016.
- Membuang fase R + imputasi KNN menaikkan F1 dari 64,0% → 73,9%.
- **Model pembanding linear** (pipeline sama): Linear Regression AUC 0,586 ·
  Logistic Regression 0,588 · BPNN ensemble **0,724**
  → terbukti ada pola **nonlinier**, backpropagation memberi nilai tambah.
- Accuracy 71,8% sudah di atas target 70%; kelas tetap tumpang tindih (plafon wajar 3 fitur).
- **Catatan jujur:** pada data ini hanya **SCL** yang naik saat stres (d=+0,32);
  HR justru sedikit lebih rendah (d=−0,33) dan RMSSD sedikit lebih tinggi
  (d=+0,19) — berbeda dari asumsi umum "HR↑ HRV↓", tetapi konsisten di semua
  grafik dan model.

## Slide 10 — Demo Aplikasi
Streamlit: input HR/RMSSD/SCL → tombol prediksi → output Stres/Tidak Stres +
probabilitas. (Running: localhost:8511)

## Slide 11 — Kesimpulan
- Pipeline Data Science lengkap & reproducible (dataset → app).
- **Ensemble BPNN final: AUC 0,724 (test) · F1 79,0% · Recall stres 87,1%.**
- Aplikasi berhasil diimplementasikan dan diuji tanpa error.

## Slide 12 — Daftar Pustaka & Tanya Jawab
1. Healey & Picard (2005) · 2. Koldijk et al. (2014) · 3. Shaffer & Ginsberg (2017)
4. Boucsein (2012) · 5. Nkurikiyeyezu et al. (2020)