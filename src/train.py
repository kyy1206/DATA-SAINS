"""
train.py
========
Tahap 5 & 6: Membangun dan melatih beberapa konfigurasi BPNN
(Backpropagation Neural Network) dengan TensorFlow/Keras, lalu memilih
model terbaik berdasarkan metrik validasi.

Setiap eksperimen menyimpan:
  - model  : models/trained/model_<n>.keras
  - history: reports/metrics/history_<n>.json
Ringkasan semua eksperimen -> reports/metrics/experiments.csv & .json
Model terbaik disalin ke models/trained/best_bpnn_model.keras
"""

import json
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

import config as cfg

SEED = cfg.RANDOM_STATE
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
keras.utils.set_random_seed(SEED)

SCALED = [c + "_scaled" for c in cfg.FEATURES]


def load_splits():
    tr = pd.read_csv(cfg.SPLITS_DIR / "train.csv")
    va = pd.read_csv(cfg.SPLITS_DIR / "validation.csv")
    te = pd.read_csv(cfg.SPLITS_DIR / "test.csv")
    return tr, va, te


def build_model(n_input, hidden, learning_rate, dropout):
    """Bangun arsitektur BPNN: Input -> (Hidden+ReLU)* -> Output(sigmoid)."""
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(n_input,)))
    for units in hidden:
        model.add(keras.layers.Dense(units, activation="relu"))
        if dropout > 0:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    opt = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def evaluate_val(model, X, y):
    proba = model.predict(X, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, proba),
    }


def main():
    print("=" * 70)
    print("TAHAP 6 - EKSPERIMEN & PELATIHAN BPNN")
    print("=" * 70)

    tr, va, te = load_splits()
    X_tr, y_tr = tr[SCALED].values, tr[cfg.TARGET_COL].values
    X_va, y_va = va[SCALED].values, va[cfg.TARGET_COL].values
    print(f"train={X_tr.shape}, val={X_va.shape}, test={te.shape}")

    results = []
    histories = {}

    for i, exp in enumerate(cfg.EXPERIMENTS, start=1):
        print("-" * 70)
        print(f"{exp['name']}: {exp['description']}")
        model = build_model(X_tr.shape[1], exp["hidden"],
                            exp["learning_rate"], exp["dropout"])
        if i == 1:
            model.summary()

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=20, min_delta=1e-4,
                restore_best_weights=True, verbose=0),
        ]
        history = model.fit(
            X_tr, y_tr, validation_data=(X_va, y_va),
            epochs=exp["epochs"], batch_size=exp["batch_size"],
            callbacks=callbacks, verbose=0,
        )

        val_metrics = evaluate_val(model, X_va, y_va)
        results.append({
            "model": exp["name"],
            "hidden_layers": "-".join(map(str, exp["hidden"])),
            "n_hidden": len(exp["hidden"]),
            "learning_rate": exp["learning_rate"],
            "epochs_max": exp["epochs"],
            "epochs_run": len(history.history["loss"]),
            "batch_size": exp["batch_size"],
            "optimizer": exp["optimizer"],
            "dropout": exp["dropout"],
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_precision": round(val_metrics["precision"], 4),
            "val_recall": round(val_metrics["recall"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "val_auc": round(val_metrics["auc"], 4),
        })

        # simpan model & history
        model.save(cfg.TRAINED_DIR / f"model_{i}.keras")
        histories[f"model_{i}"] = {
            k: [float(x) for x in v] for k, v in history.history.items()
        }
        with open(cfg.METRICS_DIR / f"history_model_{i}.json", "w", encoding="utf-8") as f:
            json.dump(histories[f"model_{i}"], f, indent=2)
        print(f"   val_accuracy={val_metrics['accuracy']:.4f} | "
              f"f1={val_metrics['f1']:.4f} | auc={val_metrics['auc']:.4f} "
              f"(epoch berjalan: {len(history.history['loss'])})")

    # Tabel perbandingan
    df_res = pd.DataFrame(results)
    df_res.to_csv(cfg.METRICS_DIR / "experiments.csv", index=False)
    with open(cfg.METRICS_DIR / "experiments.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Pilih model terbaik: prioritas val_auc, tie-break val_f1
    best_row = df_res.sort_values(["val_auc", "val_f1"], ascending=False).iloc[0]
    best_name = best_row["model"]
    best_idx = cfg.EXPERIMENTS[df_res.index[df_res["model"] == best_name][0]]
    best_no = df_res.index[df_res["model"] == best_name][0] + 1

    import shutil
    shutil.copyfile(cfg.TRAINED_DIR / f"model_{best_no}.keras", cfg.BEST_MODEL_FILE)

    with open(cfg.METRICS_DIR / "best_model.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "model_no": int(best_no),
                   "config": best_idx, "val_metrics": best_row.to_dict()},
                  f, indent=2, ensure_ascii=False, default=str)

    print("=" * 70)
    print("RINGKASAN PERBANDINGAN (validasi):")
    print(df_res[["model", "hidden_layers", "learning_rate", "epochs_run",
                  "batch_size", "val_accuracy", "val_f1", "val_auc"]].to_string(index=False))
    print(f"\nModel terbaik: {best_name} (val_auc={best_row['val_auc']}, "
          f"val_f1={best_row['val_f1']}) -> {cfg.BEST_MODEL_FILE.name}")

    plot_training_curves(histories)
    plot_model_comparison(df_res)
    return df_res


def plot_training_curves(histories):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for key, h in histories.items():
        axes[0].plot(h["loss"], label=f"{key} train")
        axes[0].plot(h["val_loss"], "--", label=f"{key} val")
        axes[1].plot(h["accuracy"], label=f"{key} train")
        axes[1].plot(h["val_accuracy"], "--", label=f"{key} val")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Crossentropy")
    axes[1].set_title("Akurasi per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Akurasi")
    for ax in axes:
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_13_kurva_training.png")
    plt.close(fig)


def plot_model_comparison(df_res):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    metrics = ["val_accuracy", "val_f1", "val_auc"]
    x = np.arange(len(df_res))
    width = 0.25
    for j, m in enumerate(metrics):
        ax.bar(x + j * width, df_res[m], width, label=m)
    ax.set_xticks(x + width)
    ax.set_xticklabels(df_res["model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Kinerja Model pada Data Validasi")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_14_perbandingan_model.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
