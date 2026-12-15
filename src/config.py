"""
config.py
=========
Konfigurasi terpusat untuk project Data Sains:
"Klasifikasi Kondisi Kerja sebagai Indikator Stres Manusia berdasarkan
 Heart Rate, Heart Rate Variability (RMSSD), dan Skin Conductance Level
 menggunakan Backpropagation Neural Network (BPNN)."

Semua path dan konstanta penting didefinisikan di sini agar pipeline
(data_prep -> train -> evaluate -> app) konsisten dan bebas hard-code.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Path project
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
TRAINED_DIR = MODELS_DIR / "trained"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

for _d in (PROCESSED_DIR, SPLITS_DIR, ARTIFACTS_DIR, TRAINED_DIR, FIGURES_DIR, METRICS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Nama file dataset mentah (sesuai file dari dosen / SWELL-KW physiology features)
RAW_FILE = RAW_DIR / "D - Physiology features (HR_HRV_SCL - final).csv"

# ---------------------------------------------------------------------------
# Kolom dataset
# ---------------------------------------------------------------------------
# Kolom asli yang bermakna (sisanya kolom kosong sisa separator)
COL_PARTICIPANT = "PP"        # ID partisipan (PP1..PP25)
COL_BLOCK = "C"               # tipe blok pengukuran (1, 2, 3)
COL_CONDITION = "Condition"   # label kondisi kerja: R, N, T, I
COL_TIME = "timestamp"        # waktu (YYYYMMDDThhmmss)

FEATURES = ["HR", "RMSSD", "SCL"]  # 3 fitur input BPNN

FEATURE_INFO = {
    "HR": {
        "nama": "Heart Rate (denyut per menit, bpm)",
        "deskripsi": "Laju detak jantung per menit. Meningkat saat tubuh "
                     "mengalami beban/stres karena aktivasi sistem saraf simpatis.",
        "satuan": "bpm",
        "ref": "[1] Healey & Picard (2005); [2] Koldijk et al. (2014)",
    },
    "RMSSD": {
        "nama": "Root Mean Square of Successive Differences (HRV)",
        "deskripsi": "Indeks variabilitas detak jantung (HRV) domain waktu. "
                     "Menurun saat stres karena dominasi simpatis dan "
                     "berkurangnya aktivitas parasimpatis.",
        "satuan": "detik",
        "ref": "[3] Shaffer & Ginsberg (2017); [4] Schmidt et al. (2018)",
    },
    "SCL": {
        "nama": "Skin Conductance Level (konduktansi kulit)",
        "deskripsi": "Tingkat konduktansi kulit (aktivitas elektrodermal). "
                     "Meningkat saat stres/arousal karena aktivitas kelenjar keringat.",
        "satuan": "mikroSiemens",
        "ref": "[5] Boucsein (2012); [1] Healey & Picard (2005)",
    },
}

# ---------------------------------------------------------------------------
# Nilai hilang & target
# ---------------------------------------------------------------------------
MISSING_MARKER = 999.0  # pada dataset ini 999 berarti data hilang (NaN)

# Kondisi kerja yang dianggap "stres" (stressor) -> 1, sisanya -> 0
STRESS_CONDITIONS = {"T", "I"}      # T = time pressure, I = interruption
# PIPELINE FINAL (V1): fase R (relaksasi) BUKAN kondisi kerja dan dibuang,
# sehingga "Tidak Stres" hanya N (netral).
NON_STRESS_CONDITIONS = {"N"}       # N = neutral (tanpa stres)

CONDITION_NAMES = {
    "R": "Relaksasi",
    "N": "Netral (tanpa stres)",
    "T": "Tekanan Waktu",
    "I": "Interupsi",
}
LABEL_NAMES = {0: "Tidak Stres", 1: "Stres"}

# ---------------------------------------------------------------------------
# Preprocessing & split
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15          # dari total, diambil dari sisa setelah test
IQR_FACTOR = 1.5         # batas outlier (winsorizing berbasis IQR data train)
# Buang baris yang KETIGA fiturnya hilang sekaligus (999). Baris seperti ini
# tidak punya informasi apa pun, sehingga KNN hanya bisa mengisinya dengan
# rata-rata train (menjadi vektor konstan). Nilainya = noise, bukan sinyal.
DROP_ALL_MISSING = True

# ---------------------------------------------------------------------------
# Skenario eksperimen BPNN (Bab 5 & 6 tugas: minimal 3 eksperimen)
# hidden: daftar jumlah neuron tiap hidden layer
# ---------------------------------------------------------------------------
EXPERIMENTS = [
    {
        "name": "Model 1",
        "hidden": [8],
        "learning_rate": 0.01,
        "epochs": 100,
        "batch_size": 16,
        "optimizer": "adam",
        "dropout": 0.0,
        "description": "1 hidden layer (8 neuron), lr=0.01, epoch=100, batch=16",
    },
    {
        "name": "Model 2",
        "hidden": [16, 8],
        "learning_rate": 0.01,
        "epochs": 100,
        "batch_size": 16,
        "optimizer": "adam",
        "dropout": 0.0,
        "description": "2 hidden layer (16-8), lr=0.01, epoch=100, batch=16",
    },
    {
        "name": "Model 3",
        "hidden": [32, 16, 8],
        "learning_rate": 0.001,
        "epochs": 200,
        "batch_size": 16,
        "optimizer": "adam",
        "dropout": 0.0,
        "description": "3 hidden layer (32-16-8), lr=0.001, epoch=200, batch=16",
    },
    {
        "name": "Model 4",
        "hidden": [16, 8],
        "learning_rate": 0.001,
        "epochs": 200,
        "batch_size": 32,
        "optimizer": "adam",
        "dropout": 0.2,
        "description": "2 hidden layer (16-8) + dropout 0.2, lr=0.001, epoch=200, batch=32",
    },
    {
        "name": "Model 5",
        "hidden": [64, 32, 16],
        "learning_rate": 0.0001,
        "epochs": 250,
        "batch_size": 32,
        "optimizer": "adam",
        "dropout": 0.2,
        "description": "3 hidden layer (64-32-16) + dropout 0.2, lr=0.0001, epoch=250, batch=32",
    },
]

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BEST_MODEL_FILE = TRAINED_DIR / "best_bpnn_model.keras"
SCALER_FILE = ARTIFACTS_DIR / "scaler.joblib"
IMPUTER_FILE = ARTIFACTS_DIR / "imputer_values.joblib"
OUTLIER_FILE = ARTIFACTS_DIR / "outlier_bounds.joblib"
TARGET_COL = "label"
