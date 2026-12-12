from pathlib import Path
import shutil

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.util import Inches as PptInches


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "results"
REPORT_PATH = PROJECT_ROOT / "docs" / "report" / "laporan_project.docx"
PRESENTATION_PATH = PROJECT_ROOT / "presentation" / "slide_presentasi.pptx"
DELIVERABLES_PATH = PROJECT_ROOT / "deliverables"
APP_SCREENSHOT = PROJECT_ROOT / "app" / "app_screenshot.png"
PREPROCESSING_PLOTS = (
    PROJECT_ROOT / "results" / "plots" / "preprocessing"
)


def add_table(document, rows, headers):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        table.rows[0].cells[index].text = header
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)


def create_report():
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document = Document()

    section = document.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)

    title = document.add_heading(
        "Laporan Project 3 Data Sains", level=0
    )
    title.alignment = 1
    document.add_heading(
        "Klasifikasi Tingkat Stres Manusia Berdasarkan Sinyal Detak Jantung "
        "dan Aktivitas Elektrodermal Menggunakan Metode Backpropagation",
        level=1,
    ).alignment = 1
    document.add_paragraph("Nama kelompok: ______________________________")
    document.add_paragraph("Mata kuliah: Data Sains")
    document.add_paragraph("Tanggal: 12 Desember 2026")

    document.add_heading("BAB I - PENDAHULUAN", level=1)
    document.add_heading("1.1 Latar Belakang", level=2)
    document.add_paragraph(
        "Detak jantung dan aktivitas elektrodermal dapat digunakan sebagai "
        "indikator fisiologis untuk mengklasifikasikan kondisi manusia. "
        "Project ini membangun klasifikasi menggunakan Backpropagation Neural "
        "Network (BPNN)."
    )
    document.add_heading("1.2 Rumusan Masalah", level=2)
    document.add_paragraph(
        "Bagaimana membangun dan mengevaluasi BPNN untuk mengklasifikasikan "
        "target Condition menggunakan HR, RMSSD, dan SCL?"
    )
    document.add_heading("1.3 Tujuan", level=2)
    document.add_paragraph(
        "Membangun model klasifikasi, membandingkan lima konfigurasi BPNN, "
        "mengevaluasi performa, dan mengimplementasikan aplikasi sederhana."
    )
    document.add_heading("1.4 Manfaat", level=2)
    document.add_paragraph(
        "Hasil project dapat menjadi contoh alur Data Science lengkap dari "
        "data understanding hingga aplikasi prediksi."
    )

    document.add_heading("BAB II - TINJAUAN PUSTAKA", level=1)
    document.add_heading("2.1 Data Science dan Machine Learning", level=2)
    document.add_paragraph(
        "Data Science mencakup pengumpulan, preprocessing, pemodelan, "
        "evaluasi, dan implementasi. BPNN adalah jaringan saraf multilayer "
        "yang dilatih menggunakan backpropagation."
    )
    document.add_heading("2.2 Fitur Fisiologis", level=2)
    document.add_paragraph(
        "HR merupakan detak jantung, RMSSD merupakan fitur variabilitas "
        "detak jantung, dan SCL merupakan aktivitas elektrodermal. "
        "Referensi ilmiah untuk ketiga fitur belum tersedia pada project ini "
        "dan wajib dilengkapi sebelum pengumpulan final."
    )
    document.add_heading("2.3 Dataset dan Target", level=2)
    document.add_paragraph(
        "Dataset memiliki 3.140 baris, 25 peserta, serta target Condition "
        "dengan kelas I, N, R, dan T. Makna semantik I/N/R/T belum "
        "dikonfirmasi karena codebook sumber belum tersedia."
    )

    document.add_heading("BAB III - METODOLOGI", level=1)
    document.add_heading("3.1 Sumber dan Deskripsi Dataset", level=2)
    document.add_paragraph(
        "Sumber asli, penulis, tahun, periode, dan metode pengumpulan belum "
        "dikonfirmasi. Dataset yang digunakan adalah file CSV yang diberikan "
        "oleh pengguna."
    )
    document.add_heading("3.2 Preprocessing", level=2)
    document.add_paragraph(
        "Nilai 999 diperlakukan sebagai missing value, duplikat diperiksa, "
        "missing value diimputasi dengan median training, dan fitur "
        "distandardisasi menggunakan StandardScaler."
    )
    for filename in [
        "missing_999.png",
        "condition_distribution.png",
        "train_validation_test_distribution.png",
        "standardized_feature_distribution.png",
    ]:
        image = PREPROCESSING_PLOTS / filename
        if image.exists():
            document.add_picture(str(image), width=Inches(5.5))
    document.add_heading("3.3 Pembagian Data", level=2)
    document.add_paragraph(
        "Pembagian dilakukan berbasis peserta PP agar satu peserta tidak "
        "muncul pada beberapa split. Proporsi yang digunakan adalah "
        "60% training, 20% validation, dan 20% testing."
    )
    document.add_heading("3.4 Arsitektur BPNN", level=2)
    document.add_paragraph(
        "Input terdiri dari 3 neuron: HR, RMSSD, dan SCL. Output terdiri "
        "dari 4 neuron untuk 4 kelas. Hidden activation menggunakan ReLU, "
        "optimizer Adam, batch size 16, dan random state 42."
    )
    document.add_heading("3.5 Skenario Eksperimen", level=2)
    document.add_paragraph(
        "Dijalankan lima konfigurasi untuk membandingkan arsitektur, "
        "learning rate, dan jumlah epoch."
    )

    document.add_heading("BAB IV - HASIL DAN PEMBAHASAN", level=1)
    document.add_heading("4.1 Hasil Data Understanding", level=2)
    document.add_paragraph(
        "Dataset memiliki 3.140 baris dan 25 peserta. Fitur HR, RMSSD, dan "
        "SCL memiliki nilai 999 yang diperlakukan sebagai missing value."
    )
    document.add_heading("4.2 Hasil Preprocessing", level=2)
    document.add_paragraph(
        "Imputasi median dilakukan hanya dari data training untuk menghindari "
        "data leakage. StandardScaler kemudian dipasang pada data training."
    )
    document.add_heading("4.3 Hasil Eksperimen", level=2)
    experiment_results = pd.read_csv(
        RESULTS_PATH / "experiments" / "experiment_results.csv"
    )
    rows = []
    for _, row in experiment_results.iterrows():
        rows.append([
            row["model"],
            row["hidden_layer_sizes"],
            f"{row['learning_rate_init']:.4f}",
            int(row["max_iter"]),
            f"{row['accuracy']:.4f}",
            f"{row['precision']:.4f}",
            f"{row['recall']:.4f}",
            f"{row['f1']:.4f}",
        ])
    add_table(
        document,
        rows,
        ["Model", "Hidden", "LR", "Epoch", "Acc", "Precision", "Recall", "F1"],
    )
    document.add_heading("4.4 Evaluasi Model Terbaik", level=2)
    test_metrics = pd.read_csv(RESULTS_PATH / "metrics" / "test_metrics.csv")
    metrics = test_metrics.iloc[0]
    document.add_paragraph(
        f"Model terbaik: {metrics['model']}. Accuracy: "
        f"{metrics['accuracy']:.4f}, weighted precision: "
        f"{metrics['precision_weighted']:.4f}, weighted recall: "
        f"{metrics['recall_weighted']:.4f}, weighted F1: "
        f"{metrics['f1_weighted']:.4f}."
    )
    confusion_matrix = (
        RESULTS_PATH / "confusion_matrices" / "confusion_matrix.png"
    )
    if confusion_matrix.exists():
        document.add_picture(str(confusion_matrix), width=Inches(5.5))
    document.add_heading("4.5 Implementasi Aplikasi", level=2)
    document.add_paragraph(
        "Aplikasi Streamlit menerima input HR, RMSSD, dan SCL, kemudian "
        "menampilkan hasil klasifikasi dan probabilitas setiap kelas."
    )
    if APP_SCREENSHOT.exists():
        document.add_picture(str(APP_SCREENSHOT), width=Inches(5.5))
    document.add_heading("4.6 Pembahasan", level=2)
    document.add_paragraph(
        "Model 5 memiliki F1 validation terbaik. Namun hasil test masih "
        "rendah dan model belum sepenuhnya konvergen pada batas epoch. "
        "Perlu tuning lebih lanjut serta konfirmasi sumber dan makna label."
    )

    document.add_heading("BAB V - KESIMPULAN", level=1)
    document.add_heading("5.1 Kesimpulan", level=2)
    document.add_paragraph(
        "Alur Data Science dan arsitektur BPNN telah dibangun. Lima model "
        "telah dibandingkan, tetapi performa belum memadai untuk penggunaan "
        "praktis."
    )
    document.add_heading("5.2 Saran", level=2)
    document.add_paragraph(
        "Konfirmasi sumber dataset dan codebook, lengkapi referensi fitur, "
        "tuning epoch/learning rate, tambahkan feature engineering, dan "
        "uji kembali pada data test."
    )

    document.add_heading("DAFTAR PUSTAKA", level=1)
    document.add_paragraph(
        "[PERLU DILENGKAPI] Sumber dataset, jurnal HR, jurnal RMSSD, "
        "dan jurnal SCL."
    )

    document.save(REPORT_PATH)


def add_slide_title(slide, title, subtitle=None):
    slide.shapes.title.text = title
    if subtitle:
        slide.placeholders[1].text = subtitle


def create_presentation():
    PRESENTATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    presentation = Presentation()
    presentation.slide_width = PptInches(13.333)
    presentation.slide_height = PptInches(7.5)

    slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    add_slide_title(
        slide,
        "Klasifikasi Tingkat Stres Manusia",
        "BPNN dengan HR, RMSSD, dan SCL",
    )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Masalah dan Tujuan")
    slide.placeholders[1].text = (
        "• Mengklasifikasikan Condition dari fitur fisiologis\n"
        "• Membandingkan lima konfigurasi BPNN\n"
        "• Mengevaluasi model dan membuat aplikasi sederhana"
    )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Dataset")
    slide.placeholders[1].text = (
        "• 3.140 baris\n"
        "• 25 peserta (PP)\n"
        "• Fitur: HR, RMSSD, SCL\n"
        "• Target: Condition (I, N, R, T)\n"
        "• Sumber asli dan makna I/N/R/T belum dikonfirmasi"
    )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Preprocessing")
    slide.placeholders[1].text = (
        "• Nilai 999 diperlakukan sebagai missing value\n"
        "• Imputasi median dari training\n"
        "• StandardScaler\n"
        "• Split berbasis peserta: 60/20/20\n"
        "• LabelEncoder untuk target"
    )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Grafik Cleaning")
    slide.placeholders[1].text = ""
    for index, filename in enumerate(
        ["missing_999.png", "condition_distribution.png"]
    ):
        image = PREPROCESSING_PLOTS / filename
        if image.exists():
            slide.shapes.add_picture(
                str(image),
                PptInches(0.7 + index * 6.2),
                PptInches(1.7),
                width=PptInches(5.7),
            )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Grafik Split dan Standardisasi")
    slide.placeholders[1].text = ""
    for index, filename in enumerate(
        ["train_validation_test_distribution.png",
         "standardized_feature_distribution.png"]
    ):
        image = PREPROCESSING_PLOTS / filename
        if image.exists():
            slide.shapes.add_picture(
                str(image),
                PptInches(0.7 + index * 6.2),
                PptInches(1.7),
                width=PptInches(5.7),
            )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Arsitektur BPNN")
    slide.placeholders[1].text = (
        "• Input: 3 neuron\n"
        "• Hidden: ReLU\n"
        "• Output: 4 neuron\n"
        "• Optimizer: Adam\n"
        "• Batch size: 16\n"
        "• Model terbaik: 3 → 32 → 16 → 8 → 4"
    )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Eksperimen 5 Model")
    experiment_results = pd.read_csv(
        RESULTS_PATH / "experiments" / "experiment_results.csv"
    )
    table = slide.shapes.add_table(
        len(experiment_results) + 1,
        4,
        PptInches(0.8),
        PptInches(1.6),
        PptInches(11.7),
        PptInches(4.8),
    ).table
    headers = ["Model", "Hidden", "LR", "F1"]
    for index, header in enumerate(headers):
        table.cell(0, index).text = header
    for row_index, (_, row) in enumerate(experiment_results.iterrows(), 1):
        table.cell(row_index, 0).text = row["model"]
        table.cell(row_index, 1).text = row["hidden_layer_sizes"]
        table.cell(row_index, 2).text = f"{row['learning_rate_init']:.4f}"
        table.cell(row_index, 3).text = f"{row['f1']:.4f}"

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Hasil Evaluasi")
    test_metrics = pd.read_csv(RESULTS_PATH / "metrics" / "test_metrics.csv")
    metrics = test_metrics.iloc[0]
    slide.placeholders[1].text = (
        f"Model terbaik: {metrics['model']}\n"
        f"Accuracy: {metrics['accuracy']:.4f}\n"
        f"Weighted F1: {metrics['f1_weighted']:.4f}\n"
        "Hasil masih rendah dan model belum sepenuhnya konvergen."
    )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Aplikasi Sederhana")
    slide.placeholders[1].text = (
        "• Input: HR, RMSSD, SCL\n"
        "• Tombol prediksi\n"
        "• Output kelas dan probabilitas\n"
        "• Informasi model\n"
        "• Peringatan bahwa makna I/N/R/T belum dikonfirmasi"
    )
    if APP_SCREENSHOT.exists():
        slide.shapes.add_picture(
            str(APP_SCREENSHOT), PptInches(7.2), PptInches(1.7),
            width=PptInches(5.2),
        )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Analisis dan Saran")
    slide.placeholders[1].text = (
        "• Model 5 memiliki F1 validation terbaik\n"
        "• Perlu tuning epoch/learning rate lebih lanjut\n"
        "• Konfirmasi sumber dataset dan codebook\n"
        "• Lengkapi referensi ilmiah HR, RMSSD, dan SCL\n"
        "• Tambahkan feature engineering dan uji ulang"
    )

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    add_slide_title(slide, "Kesimpulan")
    slide.placeholders[1].text = (
        "• Alur Data Science sudah dibangun\n"
        "• Lima model BPNN telah dibandingkan\n"
        "• Aplikasi sederhana telah dibuat\n"
        "• Sumber, codebook, dan referensi masih harus dilengkapi"
    )

    presentation.save(PRESENTATION_PATH)


def copy_deliverables():
    DELIVERABLES_PATH.mkdir(parents=True, exist_ok=True)
    destinations = {
        "dataset": DELIVERABLES_PATH / "dataset",
        "source_code": DELIVERABLES_PATH / "source_code",
        "application": DELIVERABLES_PATH / "application",
        "report": DELIVERABLES_PATH / "report",
        "presentation": DELIVERABLES_PATH / "presentation",
        "testing_evidence": DELIVERABLES_PATH / "testing_evidence",
    }
    for path in destinations.values():
        path.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        PROJECT_ROOT / "data" / "raw" / "D - Physiology features (HR_HRV_SCL - final).csv",
        destinations["dataset"],
    )
    processed_dataset = (
        PROJECT_ROOT / "data" / "processed" / "physiology_features_clean.csv"
    )
    if processed_dataset.exists():
        shutil.copy2(processed_dataset, destinations["dataset"])
    for notebook in (PROJECT_ROOT / "notebooks").glob("0*_*.ipynb"):
        shutil.copy2(notebook, destinations["source_code"])
    shutil.copy2(PROJECT_ROOT / "requirements.txt", destinations["source_code"])
    shutil.copy2(PROJECT_ROOT / "app" / "app.py", destinations["application"])
    shutil.copy2(PROJECT_ROOT / "requirements.txt", destinations["application"])
    shutil.copy2(REPORT_PATH, destinations["report"])
    shutil.copy2(PRESENTATION_PATH, destinations["presentation"])

    for source in [
        RESULTS_PATH / "experiments" / "experiment_results.csv",
        RESULTS_PATH / "metrics" / "test_metrics.csv",
        RESULTS_PATH / "metrics" / "classification_report.csv",
        RESULTS_PATH / "confusion_matrices" / "confusion_matrix.png",
        RESULTS_PATH / "plots" / "training_loss.png",
        RESULTS_PATH / "plots" / "best_model_loss_curve.png",
    ]:
        if source.exists():
            shutil.copy2(source, destinations["testing_evidence"])
    preprocessing_plots = (
        RESULTS_PATH / "plots" / "preprocessing"
    )
    if preprocessing_plots.exists():
        for source in preprocessing_plots.glob("*.png"):
            shutil.copy2(source, destinations["testing_evidence"])

    readme = DELIVERABLES_PATH / "README.md"
    readme.write_text(
        "# Produk Akhir Project 3\n\n"
        "- dataset/: dataset asli\n"
        "- source_code/: notebook dan requirements\n"
        "- application/: aplikasi Streamlit\n"
        "- report/: laporan DOCX\n"
        "- presentation/: slide PPTX\n"
        "- testing_evidence/: hasil eksperimen dan evaluasi\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    create_report()
    create_presentation()
    copy_deliverables()
    print("Produk akhir berhasil dibuat.")
