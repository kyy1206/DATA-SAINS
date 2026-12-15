# 🧠 Deteksi Stres Kerja dengan Backpropagation Neural Network (BPNN)

Tugas Project 3 Mata Kuliah Data Sains:
**Klasifikasi Kondisi Kerja sebagai Indikator Stres Manusia berdasarkan
Heart Rate, Heart Rate Variability, dan Skin Conductance Level menggunakan
Backpropagation Neural Network.**

## Ringkasan

| Aspek | Isi |
|---|---|
| Dataset | SWELL-KW Physiology Features (HR, RMSSD, SCL) — Koldijk et al. (2014) |
| Baris / partisipan | 3.140 baris mentah / 25 partisipan → **2.197 baris final** |
| Target | Biner: **Stres** {T, I} vs **Tidak Stres** {N} (fase R dibuang) |
| Fitur input | 3: HR, RMSSD (HRV), SCL |
| Model | BPNN (TensorFlow/Keras) — ensemble 15 model (5 konfigurasi × 3 seed) |
| Aplikasi | Streamlit (`app/app.py`) |

## Struktur folder

```text
BPNN/
├── data/
│   ├── raw/                  # dataset asli dari dosen
│   ├── processed/            # data bersih (buang R + 492 baris kosong + KNN)
│   └── splits/               # train/validation/test (skala-z)
├── src/
│   ├── config.py             # konfigurasi terpusat
│   ├── data_collection.py    # Tahap 2 – data card
│   ├── data_prep.py          # Tahap 4 – preprocessing
│   ├── eda.py                # Tahap 3 – EDA + uji statistik
│   ├── architecture.py       # Tahap 5 – desain & diagram arsitektur
│   ├── train.py              # Tahap 6 – pelatihan 5 model
│   ├── evaluate.py           # Tahap 7 – evaluasi model terbaik
│   ├── experiments_improved.py  # analisis perbaikan V0–V5
│   ├── tune_v1.py            # tuning hyperparameter pipeline V1
│   ├── train_ensemble_final.py  # model final: ensemble 15 BPNN
│   ├── evaluate_final.py     # Tahap 7 – evaluasi ensemble final (CM/ROC/fitur)
│   ├── evaluate_ensemble_members.py  # evaluasi 15 anggota ensemble (fig_21)
│   ├── ensemble_v1.py        # uji ensemble (json, opsional)
│   └── baseline_linear.py    # model pembanding linear (Linear/Logistic Regression)
├── models/
│   ├── artifacts/            # scaler, imputer, batas outlier
│   └── trained/              # model BPNN + best_bpnn_model.keras
├── reports/
│   ├── figures/              # semua grafik (EDA, training, evaluasi)
│   └── metrics/              # metrik & tabel
├── app/app.py                # aplikasi Streamlit
├── .streamlit/config.toml    # tema tampilan (gaya minimalis)
└── presentation/             # slide presentasi
```

## Cara menjalankan

```powershell
# 1. setup
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. pipeline (urut)
python src/data_prep.py        # preprocessing: buang R + 492 baris kosong + KNN
python src/eda.py              # EDA + grafik + uji statistik
python src/architecture.py     # diagram & desain arsitektur
python src/train.py            # training 5 model dasar
python src/evaluate.py         # evaluasi model dasar
python src/experiments_improved.py   # analisis perbaikan (V0-V5)
python src/tune_v1.py          # tuning hyperparameter pipeline V1
python src/train_ensemble_final.py   # PIPELINE FINAL: simpan ensemble + artifact
python src/evaluate_final.py   # evaluasi FINAL: CM, ROC, pengaruh fitur ensemble
python src/evaluate_ensemble_members.py  # kinerja 15 anggota ensemble (fig_21)
python src/baseline_linear.py  # model pembanding linear (butuh artifact ensemble)
python src/ensemble_v1.py      # opsional: uji ensemble (hanya menulis json)

# 3. aplikasi (memakai ensemble final)
streamlit run app/app.py
```

## Preprocessing (ringkas)
- `999 → NaN` (penanda data hilang)
- **Fase R (relaksasi) dibuang** (bukan kondisi kerja) → 2.689 baris
- **492 baris yang ketiga fiturnya hilang dibuang** (tidak informatif) → **2.197 baris**
- **Imputasi KNN (k=5)** untuk sisa nilai kosong, di-fit pada **train**
- Winsorizing outlier (IQR × 1.5, batas dari nilai teramati **train**)
- `StandardScaler` (fit di **train**)
- Split **70/15/15 stratified** (anti data leakage) → 1.537/330/330

## Sumber data & referensi
Koldijk, S., Sappelli, M., Verberne, S., Neerincx, M., & Kraaij, W. (2014).
*The SWELL Knowledge Work Dataset for Stress and User Modeling Research.*
Proceedings of ICMI 2014, Istanbul. DOI: 10.1145/2663204.2663257
Dataset: http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html