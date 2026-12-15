"""
evaluate_final.py
=================
Evaluasi MODEL FINAL (ensemble 15 BPNN, pipeline V1) pada data TEST:
melengkapi metrik klasifikasi (accuracy, precision, recall, F1, AUC,
confusion matrix) untuk laporan Bab 7.

Output:
  - reports/metrics/classification_report_final.txt
  - reports/metrics/test_metrics_final.json (precision/recall lengkap)
  - reports/figures/fig_18_confusion_final.png
  - reports/figures/fig_19_roc_final.png
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as cfg

FEATURES = ["HR", "RMSSD", "SCL"]
ENS_DIR = cfg.TRAINED_DIR / "ensemble"
ART_DIR = cfg.MODELS_DIR / "artifacts_ensemble"


def build_test():
    df = pd.read_csv(cfg.RAW_FILE)
    df = df[[cfg.COL_PARTICIPANT, cfg.COL_CONDITION] + FEATURES]
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(cfg.MISSING_MARKER, np.nan)
    df = df[df[cfg.COL_CONDITION] != "R"].reset_index(drop=True)
    if cfg.DROP_ALL_MISSING:   # buang baris tanpa fitur terukur (lihat config)
        df = df[~df[FEATURES].isna().all(axis=1)].reset_index(drop=True)
    df["label"] = df[cfg.COL_CONDITION].apply(lambda c: 1 if c in cfg.STRESS_CONDITIONS else 0)
    _, test = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)
    return test


def main():
    print("=" * 70)
    print("EVALUASI FINAL - ENSEMBLE 15 BPNN (data TEST)")
    print("=" * 70)

    test = build_test()
    imp = joblib.load(ART_DIR / "imputer.joblib")
    bounds = joblib.load(ART_DIR / "outlier_bounds.joblib")
    scaler = joblib.load(ART_DIR / "scaler.joblib")
    models = [tf.keras.models.load_model(p) for p in sorted(ENS_DIR.glob("model_*.keras"))]

    X = imp.transform(test[FEATURES].values)
    for i, f in enumerate(FEATURES):
        lo, hi = bounds[f]
        X[:, i] = np.clip(X[:, i], lo, hi)
    X = scaler.transform(X)
    y = test["label"].values
    proba = np.mean([m.predict(X, verbose=0).ravel() for m in models], axis=0)

    # threshold final dari validasi (disimpan di meta)
    meta = json.loads((cfg.METRICS_DIR / "ensemble_final_metrics.json").read_text(encoding="utf-8"))
    t = float(meta["threshold_final"])
    print(f"threshold final (validasi) = {t}")

    # threshold tuned hanya dievaluasi bila berbeda nyata dari 0,5
    thresholds = {"0.5": 0.5}
    if abs(t - 0.5) > 1e-6:
        thresholds[f"{t:.2f}"] = round(t, 2)

    rows = []
    for tag, thr in thresholds.items():
        pc = (proba >= thr).astype(int)
        rows.append({"threshold": thr,
                     "accuracy": round(accuracy_score(y, pc), 4),
                     "precision": round(precision_score(y, pc, zero_division=0), 4),
                     "recall": round(recall_score(y, pc, zero_division=0), 4),
                     "f1": round(f1_score(y, pc, zero_division=0), 4),
                     "auc": round(roc_auc_score(y, proba), 4)})
    print(pd.DataFrame(rows).to_string(index=False))

    # simpan metrik
    with open(cfg.METRICS_DIR / "test_metrics_final.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    # classification report untuk tiap threshold yang dievaluasi
    for tag, thr in thresholds.items():
        pc = (proba >= thr).astype(int)
        rep = classification_report(y, pc, target_names=["Tidak Stres", "Stres"], digits=4)
        (cfg.METRICS_DIR / f"classification_report_final_t{tag}.txt").write_text(rep, encoding="utf-8")
        print(f"\nClassification Report @t={tag}:\n{rep}")
        plot_confusion(y, pc, tag)
    plot_roc(y, proba)
    plot_importance_ensemble(models, X, y)
    print("\n[OK] saved: fig_18_confusion_final_*.png, fig_19_roc_final.png, "
          "fig_17_penting_fitur_ensemble.png, classification_report_final_*.txt, "
          "test_metrics_final.json")


def plot_importance_ensemble(models, X, y):
    """Pengaruh fitur pada ENSEMBLE: penurunan AUC jika fitur dinetralkan."""
    def mean_proba(Xm):
        return np.mean([m.predict(Xm, verbose=0).ravel() for m in models], axis=0)
    base = roc_auc_score(y, mean_proba(X))
    drops = {}
    for i, feat in enumerate(FEATURES):
        Xm = X.copy()
        Xm[:, i] = Xm[:, i].mean()
        drops[feat] = round(float(base - roc_auc_score(y, mean_proba(Xm))), 4)
    with open(cfg.METRICS_DIR / "feature_importance_ensemble.json", "w", encoding="utf-8") as f:
        json.dump({"base_auc_ensemble": base, "auc_drop_if_removed": drops},
                  f, indent=2, ensure_ascii=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    # urutkan menurun: batang terpanjang (pengaruh terbesar) di atas, agar
    # urutan visual konsisten dengan nilainya.
    ordered = sorted(drops.items(), key=lambda kv: kv[1])
    names = [k for k, _ in ordered]
    vals = [v for _, v in ordered]
    ax.barh(names, vals, color=["#e76f51" if v >= 0 else "#8d99ae" for v in vals])
    ax.set_xlabel("Penurunan AUC ensemble jika fitur dinetralkan")
    ax.set_title("Pengaruh Setiap Fitur (Ensemble Final)")
    ax.axvline(0, color="black", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_17_penting_fitur_ensemble.png")
    plt.close(fig)


def plot_confusion(y_true, y_pred, tag):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Tidak Stres", "Stres"],
                yticklabels=["Tidak Stres", "Stres"], ax=ax)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix Ensemble Final (t={tag})")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / f"fig_18_confusion_final_t{tag.replace('.', '')}.png")
    plt.close(fig)


def plot_roc(y_true, proba):
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="#e76f51", label=f"Ensemble BPNN (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random (0.5)")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC - Ensemble Final (Data Test)")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_19_roc_final.png")
    plt.close(fig)


if __name__ == "__main__":
    main()