from ast import literal_eval
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import GroupKFold, learning_curve
from sklearn.neural_network import MLPClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "results"
DIAGRAMS_PATH = PROJECT_ROOT / "docs" / "diagrams"
FEATURES = ["HR", "RMSSD", "SCL"]
DIAGRAM_CATEGORIES = {
    "condition_distribution.png": "01_data_understanding",
    "missing_999.png": "01_data_understanding",
    "feature_distribution.png": "01_data_understanding",
    "feature_boxplots_by_class.png": "01_data_understanding",
    "feature_correlation.png": "01_data_understanding",
    "standardized_feature_distribution.png": "02_preprocessing",
    "train_validation_test_distribution.png": "02_preprocessing",
    "outlier_capping.png": "02_preprocessing",
    "preprocessing_pipeline.png": "02_preprocessing",
    "outlier_handling.png": "02_preprocessing",
    "data_split.png": "02_preprocessing",
    "bpnn_architecture.png": "03_model",
    "model_comparison.png": "03_model",
    "model_all_metrics.png": "03_model",
    "model_convergence.png": "03_model",
    "model_hyperparameter_table.png": "03_model",
    "learning_curve.png": "03_model",
    "training_loss.png": "03_model",
    "best_model_loss_curve.png": "03_model",
    "confusion_matrix.png": "04_evaluation",
    "per_class_metrics.png": "04_evaluation",
    "test_evaluation.png": "04_evaluation",
    "roc_curves.png": "04_evaluation",
    "precision_recall_curves.png": "04_evaluation",
    "prediction_probability_distribution.png": "04_evaluation",
}


def save_figure(fig, filename):
    output_path = DIAGRAMS_PATH / DIAGRAM_CATEGORIES[filename]
    output_path.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path / filename,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def load_raw_data():
    raw_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "D - Physiology features (HR_HRV_SCL - final).csv"
    )
    raw = pd.read_csv(
        raw_path,
        usecols=["PP", "C", "Condition", "timestamp", *FEATURES],
    )
    return raw.replace(999, np.nan)


def create_condition_distribution():
    raw = load_raw_data()
    counts = raw["Condition"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values, color="#4C78A8")
    ax.set_title("Distribusi Kelas Condition")
    ax.set_xlabel("Condition")
    ax.set_ylabel("Jumlah baris")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            str(int(value)),
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    save_figure(fig, "condition_distribution.png")


def create_missing_999():
    raw = load_raw_data()
    missing = raw[FEATURES].isna().sum()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(missing.index, missing.values, color="#F2CF5B")
    ax.set_title("Jumlah Nilai 999 per Fitur")
    ax.set_ylabel("Jumlah nilai hilang")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, missing.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            str(int(value)),
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    save_figure(fig, "missing_999.png")


def create_feature_distributions():
    raw = load_raw_data()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, feature in zip(axes, FEATURES):
        values = raw[feature].dropna()
        ax.hist(values, bins=30, color="#4C78A8", edgecolor="white")
        ax.set_title(feature)
        ax.set_xlabel("Nilai")
        ax.set_ylabel("Frekuensi")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Distribusi Fitur Fisiologis", fontsize=16, weight="bold")
    fig.tight_layout()
    save_figure(fig, "feature_distribution.png")


def create_feature_boxplots_by_class():
    raw = load_raw_data()
    labels = sorted(raw["Condition"].dropna().unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, feature in zip(axes, FEATURES):
        values = [
            raw.loc[raw["Condition"] == label, feature].dropna()
            for label in labels
        ]
        ax.boxplot(values, tick_labels=labels)
        ax.set_title(feature)
        ax.set_xlabel("Condition")
        ax.set_ylabel("Nilai")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Distribusi Fitur per Kelas",
        fontsize=16,
        weight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "feature_boxplots_by_class.png")


def create_feature_correlation():
    raw = load_raw_data()
    correlation = raw[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title("Korelasi Fitur Fisiologis")
    for row in range(len(FEATURES)):
        for column in range(len(FEATURES)):
            value = correlation.iloc[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.5 else "black",
            )
    fig.colorbar(image, ax=ax, label="Koefisien korelasi")
    fig.tight_layout()
    save_figure(fig, "feature_correlation.png")


def create_standardized_feature_distribution():
    train = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "train.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, feature in zip(axes, FEATURES):
        ax.hist(train[feature], bins=30, color="#59A14F", edgecolor="white")
        ax.set_title(feature)
        ax.set_xlabel("Nilai standardisasi")
        ax.set_ylabel("Frekuensi")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Distribusi Fitur Setelah StandardScaler",
        fontsize=16,
        weight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "standardized_feature_distribution.png")


def create_train_validation_test_distribution():
    split_names = ["train", "validation", "test"]
    split_labels = ["Training", "Validation", "Testing"]
    frames = [
        pd.read_csv(PROJECT_ROOT / "data" / "splits" / f"{name}.csv")
        for name in split_names
    ]
    classes = sorted(frames[0]["Condition"].dropna().unique())
    counts = pd.DataFrame(
        {
            label: frame["Condition"].value_counts()
            for label, frame in zip(split_labels, frames)
        }
    ).fillna(0)
    counts = counts.reindex(classes)

    fig, ax = plt.subplots(figsize=(9, 5))
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Distribusi Condition per Split")
    ax.set_xlabel("Condition")
    ax.set_ylabel("Jumlah baris")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Split")
    fig.tight_layout()
    save_figure(fig, "train_validation_test_distribution.png")


def create_per_class_metrics():
    report = pd.read_csv(
        RESULTS_PATH / "metrics" / "classification_report.csv",
        index_col=0,
    )
    encoder = joblib.load(
        PROJECT_ROOT / "models" / "artifacts" / "label_encoder.pkl"
    )
    classes = list(encoder.classes_)
    metrics = report.loc[classes, ["precision", "recall", "f1-score"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    metrics.plot(kind="bar", ax=ax)
    ax.set_title("Precision, Recall, dan F1 per Kelas")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Skor")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(["Precision", "Recall", "F1"])
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    save_figure(fig, "per_class_metrics.png")


def create_learning_curve():
    train = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "train.csv")
    validation = pd.read_csv(
        PROJECT_ROOT / "data" / "splits" / "validation.csv"
    )
    train_validation = pd.concat([train, validation], ignore_index=True)
    X = train_validation[FEATURES]
    y = train_validation["Condition_encoded"]
    groups = train_validation["PP"]

    model = joblib.load(
        PROJECT_ROOT / "models" / "trained" / "best_bpnn_model.pkl"
    )
    estimator = MLPClassifier(**model.get_params())
    train_sizes, train_scores, validation_scores = learning_curve(
        estimator,
        X,
        y,
        groups=groups,
        cv=GroupKFold(n_splits=3),
        train_sizes=np.linspace(0.2, 1.0, 5),
        scoring="f1_macro",
        n_jobs=1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    validation_mean = validation_scores.mean(axis=1)
    validation_std = validation_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(train_sizes, train_mean, marker="o", label="Training")
    ax.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.2,
    )
    ax.plot(train_sizes, validation_mean, marker="o", label="Validation")
    ax.fill_between(
        train_sizes,
        validation_mean - validation_std,
        validation_mean + validation_std,
        alpha=0.2,
    )
    ax.set_title("Learning Curve - Macro F1")
    ax.set_xlabel("Jumlah sampel training")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "learning_curve.png")


def load_test_probabilities():
    test = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test.csv")
    model = joblib.load(
        PROJECT_ROOT / "models" / "trained" / "best_bpnn_model.pkl"
    )
    encoder = joblib.load(
        PROJECT_ROOT / "models" / "artifacts" / "label_encoder.pkl"
    )
    y = test["Condition_encoded"].astype(int)
    probabilities = model.predict_proba(test[FEATURES])
    return model, encoder, y, probabilities


def create_roc_curves():
    model, encoder, y, probabilities = load_test_probabilities()
    y_binary = np.eye(len(model.classes_))[y]

    fig, ax = plt.subplots(figsize=(8, 6))
    for class_index, label in enumerate(encoder.classes_):
        false_positive, true_positive, _ = roc_curve(
            y_binary[:, class_index],
            probabilities[:, class_index],
        )
        auc_score = auc(false_positive, true_positive)
        ax.plot(
            false_positive,
            true_positive,
            label=f"{label} (AUC={auc_score:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777")
    ax.set_title("ROC Curve Multiclass - Test Set")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "roc_curves.png")


def create_precision_recall_curves():
    model, encoder, y, probabilities = load_test_probabilities()
    y_binary = np.eye(len(model.classes_))[y]

    fig, ax = plt.subplots(figsize=(8, 6))
    for class_index, label in enumerate(encoder.classes_):
        precision, recall, _ = precision_recall_curve(
            y_binary[:, class_index],
            probabilities[:, class_index],
        )
        average_precision = average_precision_score(
            y_binary[:, class_index],
            probabilities[:, class_index],
        )
        ax.plot(
            recall,
            precision,
            label=f"{label} (AP={average_precision:.3f})",
        )
    ax.set_title("Precision-Recall Curve Multiclass - Test Set")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "precision_recall_curves.png")


def create_probability_distribution():
    _, encoder, y, probabilities = load_test_probabilities()
    max_probabilities = probabilities.max(axis=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for class_index, label in enumerate(encoder.classes_):
        values = max_probabilities[y == class_index]
        ax.hist(values, bins=20, alpha=0.45, label=label)
    ax.set_title("Distribusi Probabilitas Prediksi Maksimum")
    ax.set_xlabel("Probabilitas maksimum")
    ax.set_ylabel("Frekuensi")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Kelas aktual")
    fig.tight_layout()
    save_figure(fig, "prediction_probability_distribution.png")


def create_flowchart(filename, title, labels):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_xlim(0, len(labels) * 2)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.set_title(title, fontsize=16, weight="bold", pad=14)

    for index, label in enumerate(labels):
        x = index * 2 + 1
        box = FancyBboxPatch(
            (x - 0.7, 1.25),
            1.4,
            1.5,
            boxstyle="round,pad=0.08",
            linewidth=1.5,
            edgecolor="#2F5597",
            facecolor="#D9EAF7",
        )
        ax.add_patch(box)
        ax.text(
            x,
            2,
            label,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            wrap=True,
        )
        if index < len(labels) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 0.72, 2),
                    (x + 1.28, 2),
                    arrowstyle="-|>",
                    mutation_scale=16,
                    linewidth=1.5,
                    color="#555555",
                )
            )

    save_figure(fig, filename)


def create_preprocessing_pipeline():
    create_flowchart(
        "preprocessing_pipeline.png",
        "Alur Preprocessing",
        [
            "Dataset raw\nCSV",
            "Cleaning\n999 -> NaN",
            "Split berbasis\npeserta PP",
            "Batas IQR\ntraining saja",
            "Capping\ntrain/val/test",
            "Imputasi\nmedian",
            "StandardScaler",
            "BPNN",
        ],
    )


def create_outlier_handling():
    create_flowchart(
        "outlier_handling.png",
        "Penanganan Outlier yang Aman",
        [
            "Hitung Q1/Q3\ntraining",
            "Hitung batas\nIQR 1.5",
            "Batas bawah\nmaksimum 0",
            "Imputasi\nmedian",
            "Capping dengan\nbatas training",
            "Terapkan ke\ntrain/val/test",
        ],
    )


def create_data_split():
    train = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "train.csv")
    validation = pd.read_csv(
        PROJECT_ROOT / "data" / "splits" / "validation.csv"
    )
    test = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test.csv")
    splits = {"Training": train, "Validation": validation, "Testing": test}

    labels = list(splits)
    rows = [len(splits[label]) for label in labels]
    participants = [splits[label]["PP"].nunique() for label in labels]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, rows, color=["#4C78A8", "#F2CF5B", "#59A14F"])
    ax.set_title("Pembagian Data Berbasis Peserta")
    ax.set_ylabel("Jumlah baris")
    ax.grid(axis="y", alpha=0.25)
    for bar, participant_count in zip(bars, participants):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 20,
            f"{int(bar.get_height())} baris\n{participant_count} peserta",
            ha="center",
            va="bottom",
        )
    fig.tight_layout()
    save_figure(fig, "data_split.png")


def create_architecture():
    test_metrics = pd.read_csv(
        RESULTS_PATH / "metrics" / "test_metrics.csv"
    ).iloc[0]
    hidden_sizes = literal_eval(test_metrics["hidden_layer_sizes"])
    layer_sizes = [3, *hidden_sizes, 4]
    layer_names = ["Input"] + [
        f"Hidden {index}" for index in range(1, len(hidden_sizes) + 1)
    ] + ["Output"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(-1, len(layer_sizes))
    ax.set_ylim(-1, 10)
    ax.axis("off")
    ax.set_title(
        f"Arsitektur Model Terbaik: {test_metrics['model']}",
        fontsize=16,
        weight="bold",
    )

    for index, (layer_name, size) in enumerate(
        zip(layer_names, layer_sizes)
    ):
        x = index
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.42, 3.5),
                0.84,
                3,
                boxstyle="round,pad=0.06",
                facecolor="#D9EAF7",
                edgecolor="#2F5597",
                linewidth=1.5,
            )
        )
        ax.text(x, 5.0, f"{layer_name}\n{size} neuron", ha="center", va="center")
        if index < len(layer_sizes) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 0.43, 5),
                    (x + 0.57, 5),
                    arrowstyle="-|>",
                    mutation_scale=18,
                    color="#555555",
                )
            )

    save_figure(fig, "bpnn_architecture.png")


def create_model_comparison():
    results = pd.read_csv(
        RESULTS_PATH / "experiments" / "experiment_results.csv"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, title, color in [
        (axes[0], "accuracy", "Accuracy Validation", "#4C78A8"),
        (axes[1], "f1", "F1 Validation", "#59A14F"),
    ]:
        ax.bar(results["model"], results[metric], color=color)
        ax.set_title(title)
        ax.set_ylabel("Skor")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        for index, value in enumerate(results[metric]):
            ax.text(index, value + 0.02, f"{value:.3f}", ha="center")

    fig.suptitle("Perbandingan Konfigurasi BPNN", fontsize=16, weight="bold")
    fig.tight_layout()
    save_figure(fig, "model_comparison.png")


def create_all_metrics_comparison():
    results = pd.read_csv(
        RESULTS_PATH / "experiments" / "experiment_results.csv"
    )
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(results))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 6))
    for index, (metric, label) in enumerate(zip(metrics, labels)):
        values = results[metric]
        offset = (index - 1.5) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=label,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=45,
            )

    ax.set_title("Perbandingan Semua Metrik - Lima Model")
    ax.set_xticks(x, results["model"])
    ax.set_ylabel("Skor")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4)
    fig.tight_layout()
    save_figure(fig, "model_all_metrics.png")


def create_convergence_comparison():
    results = pd.read_csv(
        RESULTS_PATH / "experiments" / "experiment_results.csv"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(
        results["model"],
        results["n_iter"],
        color="#4C78A8",
    )
    axes[0].plot(
        results["model"],
        results["max_iter"],
        color="#D62728",
        marker="o",
        linestyle="--",
        label="max_iter",
    )
    axes[0].set_title("Epoch Aktual vs Batas Maksimum")
    axes[0].set_ylabel("Jumlah epoch")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    status = results["converged"].astype(int)
    colors = ["#59A14F" if value else "#D62728" for value in status]
    axes[1].bar(results["model"], status, color=colors)
    axes[1].set_title("Status Konvergensi")
    axes[1].set_ylabel("Konvergen")
    axes[1].set_yticks([0, 1], ["Tidak", "Ya"])
    axes[1].set_ylim(0, 1.15)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Efisiensi dan Konvergensi Lima Model",
        fontsize=16,
        weight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "model_convergence.png")


def create_hyperparameter_table():
    results = pd.read_csv(
        RESULTS_PATH / "experiments" / "experiment_results.csv"
    )
    columns = [
        "model",
        "hidden_layer_sizes",
        "learning_rate_init",
        "alpha",
        "max_iter",
        "n_iter",
        "converged",
    ]
    table_data = results[columns].copy()
    table_data["converged"] = table_data["converged"].map(
        lambda value: "Ya" if value else "Tidak"
    )
    table_data["learning_rate_init"] = table_data[
        "learning_rate_init"
    ].map(lambda value: f"{value:g}")
    table_data["alpha"] = table_data["alpha"].map(
        lambda value: f"{value:g}"
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")
    table = ax.table(
        cellText=table_data.values,
        colLabels=[
            "Model",
            "Hidden layers",
            "Learning rate",
            "Alpha",
            "max_iter",
            "n_iter",
            "Konvergen",
        ],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    ax.set_title(
        "Konfigurasi dan Hasil Training Lima Model",
        fontsize=16,
        weight="bold",
    )
    save_figure(fig, "model_hyperparameter_table.png")


def create_confusion_matrix():
    matrix = pd.read_csv(
        RESULTS_PATH / "metrics" / "confusion_matrix.csv",
        index_col=0,
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix.values, cmap="Blues")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix - Test Set")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                int(matrix.iloc[row, column]),
                ha="center",
                va="center",
                color="white" if matrix.iloc[row, column] > matrix.values.max() / 2 else "black",
            )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    save_figure(fig, "confusion_matrix.png")


def create_test_evaluation():
    metrics = pd.read_csv(
        RESULTS_PATH / "metrics" / "test_metrics.csv"
    ).iloc[0]
    report = pd.read_csv(
        RESULTS_PATH / "metrics" / "classification_report.csv",
        index_col=0,
    )
    rows = [
        ["Model", metrics["model"]],
        ["Arsitektur", metrics["hidden_layer_sizes"]],
        ["Epoch aktual", int(metrics["n_iter"])],
        ["Konvergen", str(bool(metrics["converged"]))],
        ["Accuracy", f"{metrics['accuracy']:.4f}"],
        ["Precision weighted", f"{metrics['precision_weighted']:.4f}"],
        ["Recall weighted", f"{metrics['recall_weighted']:.4f}"],
        ["F1 weighted", f"{metrics['f1_weighted']:.4f}"],
        ["Macro F1", f"{report.loc['macro avg', 'f1-score']:.4f}"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Evaluasi", "Nilai"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)
    ax.set_title("Evaluasi Model Terbaik pada Test Set", fontsize=16, weight="bold")
    save_figure(fig, "test_evaluation.png")


def main():
    create_condition_distribution()
    create_missing_999()
    create_feature_distributions()
    create_feature_boxplots_by_class()
    create_feature_correlation()
    create_standardized_feature_distribution()
    create_train_validation_test_distribution()
    create_preprocessing_pipeline()
    create_outlier_handling()
    create_data_split()
    create_architecture()
    create_model_comparison()
    create_all_metrics_comparison()
    create_convergence_comparison()
    create_hyperparameter_table()
    create_learning_curve()
    create_confusion_matrix()
    create_per_class_metrics()
    create_test_evaluation()
    create_roc_curves()
    create_precision_recall_curves()
    create_probability_distribution()
    print(f"Diagram berhasil disimpan di: {DIAGRAMS_PATH}")


if __name__ == "__main__":
    main()
