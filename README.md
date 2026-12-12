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
├── results/
│   ├── experiments/             Hasil 5 eksperimen
│   ├── metrics/                 Metrik test dan classification report
│   ├── confusion_matrices/      Confusion matrix
│   └── plots/                   Grafik preprocessing dan training
├── app/                         Aplikasi Streamlit
├── docs/
│   ├── report/                  Laporan DOCX
│   └── sources/                 Sumber dan referensi
├── presentation/                Slide presentasi PPTX
├── deliverables/                Produk akhir untuk dikumpulkan
├── tools/                       Generator laporan, slide, dan deliverables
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
- `deliverables/`: versi akhir yang siap dikumpulkan.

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

## Membuat laporan, slide, dan produk akhir

```powershell
.\.venv\Scripts\python.exe tools\create_deliverables.py
```
