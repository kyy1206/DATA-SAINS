# 🧠 Deteksi Stres Kerja dengan Backpropagation Neural Network (BPNN)

Tugas Project 3 Mata Kuliah Data Sains:
**Klasifikasi Kondisi Kerja sebagai Indikator Stres Manusia berdasarkan
Heart Rate, Heart Rate Variability, dan Skin Conductance Level menggunakan
Backpropagation Neural Network.**

## Ringkasan

| Aspek | Isi |
|---|---|
| Dataset | SWELL-KW Physiology Features (HR, RMSSD, SCL) — Koldijk et al. (2014) |
| Baris / partisipan | 3.140 baris / 25 partisipan |
| Target | Biner: **Stres** {T, I} vs **Tidak Stres** {N, R} |
| Fitur input | 3: HR, RMSSD (HRV), SCL |
| Model | BPNN (TensorFlow/Keras), 5 skenario arsitektur |
| Aplikasi | Streamlit (`app/app.py`) |

## Struktur folder

```text
BPNN/
├── data/
│   ├── raw/                  # dataset asli dari dosen
│   ├── processed/            # data bersih (imputasi per partisipan)
│   └── splits/               # train/validation/test (skala-z)
├── src/
│   ├── config.py             # konfigurasi terpusat
│   ├── data_collection.py    # Tahap 2 – data card
│   ├── data_prep.py          # Tahap 4 – preprocessing
│   ├── eda.py                # Tahap 3 – EDA + uji statistik
│   ├── architecture.py       # Tahap 5 – desain & diagram arsitektur
│   ├── train.py              # Tahap 6 – pelatihan 5 model
│   ├── evaluate.py           # Tahap 7 – evaluasi model terbaik
│   ├── evaluate_final.py     # Tahap 7 – evaluasi ensemble final (CM/ROC/fitur)
│   ├── evaluate_ensemble_members.py  # evaluasi 15 anggota ensemble (fig_21)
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
python src/data_prep.py        # preprocessing (opsional, versi dasar)
python src/eda.py              # EDA + grafik + uji statistik
python src/architecture.py     # diagram & desain arsitektur
python src/train.py            # training 5 model dasar (opsional)
python src/evaluate.py         # evaluasi (opsional, model dasar)
python src/evaluate_final.py    # evaluasi FINAL: CM, ROC, pengaruh fitur ensemble
python src/baseline_linear.py   # model pembanding linear (Linear & Logistic Regression)
python src/experiments_improved.py   # analisis perbaikan (V0-V5)
python src/tune_v1.py          # tuning hyperparameter pipeline V1
python src/ensemble_v1.py      # uji ensemble (5 config x 3 seed)
python src/train_ensemble_final.py   # PIPELINE FINAL: simpan ensemble + artifact
python src/evaluate_ensemble_members.py  # kinerja 15 anggota ensemble (fig_21)

# 3. aplikasi (memakai ensemble final)
streamlit run app/app.py
```

## Preprocessing (ringkas)
- `999 → NaN` (penanda data hilang)
- **Imputasi median per partisipan** (HR/RMSSD/SCL), semua 3.140 baris dipertahankan
- Winzoring outlier (IQR × 1.5, batas dari nilai teramati **train**)
- `StandardScaler` (fit di **train**)
- Split **70/15/15 stratified** (anti data leakage)

## Sumber data & referensi
Koldijk, S., Sappelli, M., Verberne, S., Neerincx, M., & Kraaij, W. (2014).
*The SWELL Knowledge Work Dataset for Stress and User Modeling Research.*
Proceedings of ICMI 2014, Istanbul. DOI: 10.1145/2663204.2663257
Dataset: http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html