"""
baseline_linear.py
==================
Model PEMBANDING LINEAR untuk tugas BPNN (bukan model utama).

Dua baseline:
  1. Linear Regression pada label 0/1 -> "linear probability model" (LPM).
  2. Logistic Regression              -> classifier linear standar.

Keduanya memakai pipeline V1 yang sama (split, imputasi KNN, winsorizing,
standardisasi dari data_prep.py) sehingga perbandingan adil / apple-to-apple.

Catatan penting:
  Regresi linear menghasilkan nilai kontinu yang TIDAK terkalibrasi sebagai
  probabilitas. Karena itu metrik utama dilaporkan pada threshold 0,5 (sama
  seperti BPNN), sedangkan threshold "optimal F1" hanya dilaporkan sebagai
  catatan: pada data tidak seimbang (61,7% stres) threshold tsb cenderung
  menurun sangat rendah sehingga hampir semua sampel diprediksi "Stres"
  (F1 mendekati F1 model yang selalu menebak "Stres" = 0,7626).

Output:
  - reports/metrics/baseline_linear_metrics.json
  - reports/figures/fig_20_perbandingan_baseline.png
"""

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

import config as cfg

SCALED = [c + "_scaled" for c in cfg.FEATURES]


def load_splits():
    train = pd.read_csv(cfg.SPLITS_DIR / "train.csv")
    val = pd.read_csv(cfg.SPLITS_DIR / "validation.csv")
    test = pd.read_csv(cfg.SPLITS_DIR / "test.csv")
    return (
        train[SCALED].values, train[cfg.TARGET_COL].values,
        val[SCALED].values, val[cfg.TARGET_COL].values,
        test[SCALED].values, test[cfg.TARGET_COL].values,
    )


def metrics_at(proba, y, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "n_pred_stres": int(pred.sum()),
    }


def best_f1_threshold(proba, y):
    """Threshold pemaksimal F1 pada data VALIDASI (hanya sebagai catatan)."""
    grid = np.arange(0.05, 0.96, 0.01)
    scores = [f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def plot_comparison(rows, n_test):
    """Bar chart Acc/F1/AUC pada threshold 0,5 (apple-to-apple dengan BPNN)."""
    order = ["Linear\nRegression", "Logistic\nRegression",
             "BPNN Model 3\n(tunggal)", "Ensemble 15 BPNN\n(final)"]
    metrics = ["accuracy", "f1", "auc"]
    colors = {"accuracy": "#457b9d", "f1": "#e9c46a", "auc": "#e76f51"}
    x = np.arange(len(order))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, m in enumerate(metrics):
        vals = [r[m] for r in rows]
        bars = ax.bar(x + (i - 1) * width, vals, width,
                      label={"accuracy": "Accuracy", "f1": "F1-Score",
                             "auc": "ROC-AUC"}[m], color=colors[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Skor (data test)")
    ax.set_title(f"Model Linear vs BPNN — Pipeline V1, Data Test (n={n_test}, t=0,5)")
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_20_perbandingan_baseline.png")
    plt.close(fig)


def main():
    print("=" * 70)
    print("MODEL PEMBANDING LINEAR (baseline) - pipeline V1")
    print("=" * 70)

    Xtr, ytr, Xv, yv, Xte, yte = load_splits()
    print(f"train={Xtr.shape}, val={Xv.shape}, test={Xte.shape}")

    results = []

    # ---- 1) Linear Regression pada label 0/1 (linear probability model) ----
    lin = LinearRegression().fit(Xtr, ytr)
    p_lin_test = lin.predict(Xte)           # skor mentah (bisa <0 / >1)
    p_lin_val = lin.predict(Xv)
    results.append({
        "model": "Linear Regression",
        "auc": round(roc_auc_score(yte, p_lin_test), 4),
        "at_0_5": metrics_at(p_lin_test, yte, 0.5),
        "at_best_f1_dari_validasi": metrics_at(p_lin_test, yte,
                                               best_f1_threshold(p_lin_val, yv)),
    })
    coef_lin = {f: round(float(c), 4) for f, c in zip(cfg.FEATURES, lin.coef_)}
    r2_lin = {"train": round(float(lin.score(Xtr, ytr)), 4),
              "test": round(float(lin.score(Xte, yte)), 4)}

    # ---- 2) Logistic Regression (classifier linear standar) ----
    logit = LogisticRegression(max_iter=2000, random_state=cfg.RANDOM_STATE).fit(Xtr, ytr)
    p_log_test = logit.predict_proba(Xte)[:, 1]
    p_log_val = logit.predict_proba(Xv)[:, 1]
    results.append({
        "model": "Logistic Regression",
        "auc": round(roc_auc_score(yte, p_log_test), 4),
        "at_0_5": metrics_at(p_log_test, yte, 0.5),
        "at_best_f1_dari_validasi": metrics_at(p_log_test, yte,
                                               best_f1_threshold(p_log_val, yv)),
    })
    coef_log = {f: round(float(c), 4) for f, c in zip(cfg.FEATURES, logit.coef_[0])}

    # simpan model agar bisa dipakai sebagai pembanding di aplikasi Streamlit
    joblib.dump(lin, cfg.ARTIFACTS_DIR / "linear_regression.joblib")
    joblib.dump(logit, cfg.ARTIFACTS_DIR / "logistic_regression.joblib")

    # ---- 3) Pembanding: BPNN (model tunggal & ensemble final) pada t=0,5 ----
    single = json.loads((cfg.METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    ens = json.loads((cfg.METRICS_DIR / "ensemble_final_metrics.json").read_text(encoding="utf-8"))
    # precision/recall lengkap ensemble ada di test_metrics_final.json
    ens_full = json.loads((cfg.METRICS_DIR / "test_metrics_final.json").read_text(encoding="utf-8"))
    ens_t05 = next((r for r in ens_full if abs(r["threshold"] - 0.5) < 1e-6), ens_full[0])
    results.append({
        "model": "BPNN Model 3 (tunggal)", "auc": single["roc_auc"],
        "at_0_5": {"threshold": 0.5, "accuracy": single["accuracy"],
                   "precision": single["precision"], "recall": single["recall"],
                   "f1": single["f1_score"], "n_pred_stres": None},
    })
    results.append({
        "model": "Ensemble 15 BPNN (final)", "auc": ens["test_default"]["auc"],
        "at_0_5": {"threshold": 0.5, "accuracy": ens["test_default"]["accuracy"],
                   "precision": ens_t05["precision"], "recall": ens_t05["recall"],
                   "f1": ens["test_default"]["f1"], "n_pred_stres": None},
    })

    # ---- tabel ringkas (t = 0,5) ----
    table = []
    for r in results:
        m = r["at_0_5"]
        table.append({"model": r["model"], "accuracy": m["accuracy"],
                      "precision": m["precision"], "recall": m["recall"],
                      "f1": m["f1"], "auc": r["auc"]})
    df = pd.DataFrame(table)
    print("\nData TEST @ threshold 0,5")
    print(df.to_string(index=False))

    print("\nCatatan threshold optimal-F1 (validasi) untuk model linear:")
    for r in results[:2]:
        b = r["at_best_f1_dari_validasi"]
        print(f"  {r['model']}: t={b['threshold']} -> F1={b['f1']} "
              f"(prediksi Stres {b['n_pred_stres']}/{len(yte)} baris)")
    print(f"  (F1 model yang SELALU menebak Stres = "
          f"{round(f1_score(yte, np.ones_like(yte)), 4)})")

    print(f"\nKoefisien Linear Regression  : {coef_lin}")
    print(f"R^2 Linear Regression        : {r2_lin}")
    print(f"Koefisien Logistic Regression: {coef_log}")

    payload = {
        "pipeline": "V1 (buang R) + KNN + global scaler",
        "n_test": int(len(yte)),
        "n_stres_test": int(yte.sum()),
        "nota": "Metrik utama pada threshold 0,5 agar sebanding dengan BPNN. "
                "Regresi linear tidak terkalibrasi sebagai probabilitas.",
        "results": results,
        "linear_regression": {"coefficients": coef_lin, "r2": r2_lin},
        "logistic_regression": {"coefficients": coef_log},
        "f1_all_positive": round(float(f1_score(yte, np.ones_like(yte))), 4),
    }
    with open(cfg.METRICS_DIR / "baseline_linear_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    plot_comparison([{**{"accuracy": r["at_0_5"]["accuracy"], "f1": r["at_0_5"]["f1"]},
                      "auc": r["auc"], "model": r["model"]} for r in results], len(yte))
    print("\n[OK] saved: baseline_linear_metrics.json, fig_20_perbandingan_baseline.png")


if __name__ == "__main__":
    main()
