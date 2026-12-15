"""
evaluate.py
===========
TAHAP 7 - Evaluasi Model Terbaik pada Data TEST (yang belum pernah dilihat).

Menghasilkan:
  - reports/metrics/test_metrics.json       (semua metrik test)
  - reports/metrics/classification_report.txt
  - reports/figures/fig_15_confusion_matrix.png
  - reports/figures/fig_16_roc_curve.png
  - reports/figures/fig_17_penting_fitur.png (analisis pengaruh fitur)
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)

import config as cfg

SCALED = [c + "_scaled" for c in cfg.FEATURES]


def main():
    print("=" * 70)
    print("TAHAP 7 - EVALUASI MODEL TERBAIK PADA DATA TEST")
    print("=" * 70)

    # muat artifact
    model = tf.keras.models.load_model(cfg.BEST_MODEL_FILE)
    test = pd.read_csv(cfg.SPLITS_DIR / "test.csv")
    X_test = test[SCALED].values
    y_test = test[cfg.TARGET_COL].values

    proba = model.predict(X_test, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "n_test": int(len(y_test)),
        "n_stres": int(y_test.sum()),
        "n_tidak_stres": int(len(y_test) - y_test.sum()),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    with open(cfg.METRICS_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    report = classification_report(y_test, pred, target_names=["Tidak Stres", "Stres"],
                                   digits=4)
    (cfg.METRICS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    print("\nClassification Report:\n", report)

    cm = confusion_matrix(y_test, pred)
    plot_confusion_matrix(cm)
    plot_roc_curve(y_test, proba)
    plot_feature_importance(model, X_test, y_test)
    print("\n[OK] Grafik tersimpan di:", cfg.FIGURES_DIR)


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Tidak Stres", "Stres"],
                yticklabels=["Tidak Stres", "Stres"], ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix - Data Test")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_15_confusion_matrix.png")
    plt.close(fig)


def plot_roc_curve(y_true, proba):
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="#e76f51", label=f"BPNN (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC - Data Test")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_16_roc_curve.png")
    plt.close(fig)


def plot_feature_importance(model, X, y):
    """Pengaruh tiap fitur: penurunan AUC jika fitur diacak (dibarikan nilai mean)."""
    base_auc = roc_auc_score(y, model.predict(X, verbose=0).ravel())
    drops = {}
    for i, feat in enumerate(cfg.FEATURES):
        X2 = X.copy()
        X2[:, i] = X2[:, i].mean()          # netralkan fitur tsb
        auc2 = roc_auc_score(y, model.predict(X2, verbose=0).ravel())
        drops[feat] = round(base_auc - auc2, 4)

    with open(cfg.METRICS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump({"base_auc": base_auc, "auc_drop_if_removed": drops},
                  f, indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(drops.keys())
    vals = list(drops.values())
    colors = ["#e76f51" if v >= 0 else "#8d99ae" for v in vals]
    ax.barh(names, vals, color=colors)
    ax.set_xlabel("Penurunan AUC jika fitur dinetralkan")
    ax.set_title("Pengaruh Setiap Fitur terhadap AUC")
    ax.axvline(0, color="black", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_17_penting_fitur.png")
    plt.close(fig)


if __name__ == "__main__":
    main()