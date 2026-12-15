# Klasifikasi Tingkat Stres Manusia dengan BPNN

Project Data Science untuk mengklasifikasikan tingkat stres menggunakan fitur
detak jantung dan aktivitas elektrodermal.

## Struktur folder

```text
BPNN/
├── data/
│   ├── raw/                     Dataset asli
│   ├── processed/               Dataset hasil cleaning
│   └── splits/                  Train, validation, dan test
├── notebooks/                   Notebook sumber utama
├── models/
│   ├── artifacts/               Imputer, scaler, label encoder
│   └── trained/                 Model BPNN terbaik
├── docs/
│   └── diagrams/
│       ├── 01_data_understanding/
│       ├── 02_preprocessing/
│       ├── 03_model/
│       └── 04_evaluation/
├── results/
│   ├── experiments/             Hasil 5 eksperimen
│   └── metrics/                 Metrik test dan classification report
├── app/                         Aplikasi Streamlit
├── docs/
│   ├── report/                  Laporan DOCX
│   └── sources/                 Sumber dan referensi
├── presentation/                Slide presentasi PPTX
├── tools/
│   └── generate_diagrams.py      Generator diagram dokumentasi
├── requirements.txt
└── README.md
```

## File penting

- `data/processed/physiology_features_clean.csv`: hasil cleaning dan encoding.
- `data/splits/train.csv`, `validation.csv`, `test.csv`: data imputasi dan standardisasi.
- `notebooks/01_data_understanding.ipynb` sampai `04_evaluation.ipynb`: notebook sumber.
- `models/trained/best_bpnn_model.pkl`: model terbaik.
- `app/app.py`: aplikasi Streamlit.
- `docs/report/laporan_project.docx`: laporan project.
- `presentation/slide_presentasi.pptx`: slide presentasi.

## Menjalankan project

```powershell
cd D:\Dzaky_Files\Dokumen\Coding_Project\DATASAINS\BPNN
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Buka notebook pada folder `notebooks/` secara berurutan:

1. `01_data_understanding.ipynb`
2. `02_preprocessing.ipynb`
3. `03_bpnn_experiment.ipynb`
4. `04_evaluation.ipynb`

Notebook preprocessing menggunakan IQR 1.5 berbasis data training untuk
membatasi outlier. Batas tersebut diterapkan ke train, validation, dan test
tanpa menghitung ulang dari validation atau test.

## Membuat diagram

```powershell
.\.venv\Scripts\python.exe tools\generate_diagrams.py
```
