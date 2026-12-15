"""
evaluate_ensemble_members.py
============================
Evaluasi KINERJA TIAP ANGGOTA ensemble (15 model BPNN) pada data TEST.
Melengkapi grafik: selama ini hanya ada perbandingan 5 model dasar
(fig_14), belum ada grafik 15 anggota ensemble.

Output:
  - reports/metrics/ensemble_members.csv          (metrik 15 model)
  - reports/figures/fig_21_kinerja_15_model.png   (AUC & F1 per model)
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

import config as cfg
from evaluate_final import build_test

ENS_DIR = cfg.TRAINED_DIR / "ensemble"
ART_DIR = cfg.MODELS_DIR / "artifacts_ensemble"

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402

# warna per konfigurasi arsitektur (5 konfigurasi x 3 seed)
CONFIG_COLORS = ["#2a9d8f", "#457b9d", "#e9c46a", "#e76f51", "#8e7dbe"]


def main():
    print("=" * 74)
    print("EVALUASI TIAP ANGGOTA ENSEMBLE (15 MODEL BPNN) - DATA TEST")
    print("=" * 74)

    meta = json.loads((cfg.METRICS_DIR / "ensemble_final_metrics.json")
                      .read_text(encoding="utf-8"))

    # bangun ulang data test persis seperti evaluasi final (anti beda split)
    test = build_test()
    import joblib
    imp = joblib.load(ART_DIR / "imputer.joblib")
    bounds = joblib.load(ART_DIR / "outlier_bounds.joblib")
    scaler = joblib.load(ART_DIR / "scaler.joblib")

    X = imp.transform(test[cfg.FEATURES].values)
    for i, f in enumerate(cfg.FEATURES):
        lo, hi = bounds[f]
        X[:, i] = np.clip(X[:, i], lo, hi)
    X = scaler.transform(X)
    y = test[cfg.TARGET_COL].values

    files = sorted(ENS_DIR.glob("model_*.keras"))
    rows, probas = [], []
    for i, (path, m) in enumerate(zip(files, meta["models"]), start=1):
        model = tf.keras.models.load_model(path)
        p = model.predict(X, verbose=0).ravel()
        probas.append(p)
        pred = (p >= 0.5).astype(int)
        conf = f"{'-'.join(map(str, m['hidden']))} · lr {m['lr']} · b{m['batch']}"
        rows.append({
            "model": f"M{i:02d}",
            "file": path.name,
            "konfigurasi": conf,
            "seed": m["seed"],
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4),
        })
        print(f"  {rows[-1]['model']}  {conf:<34} seed {m['seed']:<4} "
              f"acc {rows[-1]['accuracy']:.3f}  f1 {rows[-1]['f1']:.3f}  "
              f"auc {rows[-1]['auc']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(cfg.METRICS_DIR / "ensemble_members.csv", index=False)

    # ensemble = rata-rata probabilitas 15 model
    p_ens = np.mean(np.array(probas), axis=0)
    ens = {
        "accuracy": round(float(accuracy_score(y, (p_ens >= 0.5).astype(int))), 4),
        "f1": round(float(f1_score(y, (p_ens >= 0.5).astype(int), zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y, p_ens)), 4),
    }

    print("\n" + "-" * 74)
    for k in ("accuracy", "f1", "auc"):
        print(f"  {k:<9} anggota: min {df[k].min():.3f} · rata-rata "
              f"{df[k].mean():.3f} · maks {df[k].max():.3f} | ENSEMBLE {ens[k]:.3f}")

    best = df.loc[df["auc"].idxmax()]
    print(f"\n  Anggota terbaik (AUC): {best['model']} ({best['konfigurasi']}, "
          f"seed {best['seed']}) = {best['auc']:.4f}")
    print(f"  Ensemble (rata-rata 15) = {ens['auc']:.4f}")

    with open(cfg.METRICS_DIR / "ensemble_members.json", "w", encoding="utf-8") as f:
        json.dump({"members": rows, "ensemble": ens,
                   "best_member_by_auc": best["model"]}, f, indent=2,
                  ensure_ascii=False)

    plot(df, ens, len(y))
    print("\n[OK] saved: ensemble_members.csv/.json, "
          "fig_21_kinerja_15_model.png")


def plot(df, ens, n_test):
    n = len(df)
    x = np.arange(n)
    # warna per konfigurasi: 3 seed berurutan memakai warna sama
    colors = [CONFIG_COLORS[i // 3] for i in range(n)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for ax, metric, label, ens_val in (
        (ax1, "auc", "ROC-AUC", ens["auc"]),
        (ax2, "f1", "F1-score (t=0,5)", ens["f1"]),
    ):
        bars = ax.bar(x, df[metric], color=colors, edgecolor="white", linewidth=0.6)
        ax.axhline(ens_val, color="#1d1d1f", ls="--", lw=1.2, alpha=0.8)
        lo = max(0.0, df[metric].min() - 0.02)
        hi = min(1.0, df[metric].max() + 0.035)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x)
        ax.set_xticklabels(df["model"], rotation=0, fontsize=7)
        ax.set_ylabel(label)
        ax.set_title(f"{label} setiap anggota ensemble", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        # label garis ensemble diletakkan di ujung kanan agar tidak menutupi
        # angka di atas batang
        ax.text(n - 0.4, ens_val + (hi - lo) * 0.012, f"ensemble = {ens_val:.3f}",
                ha="right", va="bottom", fontsize=7, style="italic")
        for b, v in zip(bars, df[metric]):
            ax.text(b.get_x() + b.get_width() / 2, v - (hi - lo) * 0.02, f"{v:.2f}",
                    ha="center", va="top", fontsize=6, color="white",
                    fontweight="bold")

    # legenda konfigurasi (5 warna)
    from matplotlib.patches import Patch
    handles = [Patch(color=CONFIG_COLORS[i], label=c)
               for i, c in enumerate(dict.fromkeys(df["konfigurasi"]))]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Kinerja 15 Anggota Ensemble BPNN (data test, n={n_test})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(cfg.FIGURES_DIR / "fig_21_kinerja_15_model.png",
                dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
