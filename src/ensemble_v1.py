"""
ensemble_v1.py
==============
Ensemble (bagging sederhana) pada pipeline V1 untuk menembus accuracy/AUC >= 0.70.

- Isi base predictor: 5 konfigurasi terbaik dari tuning_v1, masing-masing
  3 seed -> 15 model.
- Prediksi = rata-rata probabilitas seluruh model.
- Threshold optimal dicari pada validasi; hasil dilaporkan di data TEST.
"""

import json
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as cfg

FEATURES = ["HR", "RMSSD", "SCL"]
CONFIGS = [  # arsitektur, lr, batch (5 terbaik dari tuning_v1.csv)
    ([32, 16, 8], 0.002, 8),
    ([48, 24, 12], 0.002, 8),
    ([32, 16], 0.005, 8),
    ([24, 12], 0.001, 8),
    ([32, 16], 0.002, 8),
]
SEEDS = [42, 7, 123]


def load_v1_data():
    df = pd.read_csv(cfg.RAW_FILE)
    df = df[[cfg.COL_PARTICIPANT, cfg.COL_CONDITION] + FEATURES]
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(cfg.MISSING_MARKER, np.nan)
    df = df[df[cfg.COL_CONDITION] != "R"].reset_index(drop=True)
    if cfg.DROP_ALL_MISSING:   # buang baris tanpa fitur terukur (lihat config)
        df = df[~df[FEATURES].isna().all(axis=1)].reset_index(drop=True)
    df["label"] = df[cfg.COL_CONDITION].apply(lambda c: 1 if c in cfg.STRESS_CONDITIONS else 0)
    return df


def build_model(hidden, lr):
    m = tf.keras.Sequential()
    m.add(tf.keras.layers.Input(shape=(len(FEATURES),)))
    for u in hidden:
        m.add(tf.keras.layers.Dense(u, activation="relu"))
    m.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
              loss="binary_crossentropy", metrics=["accuracy"])
    return m


def main():
    print("=" * 78)
    print("ENSEMBLE PIPELINE V1 (15 model: 5 config x 3 seed)")
    print("=" * 78)

    df = load_v1_data()
    train_full, test = train_test_split(df, test_size=0.15, stratify=df["label"],
                                        random_state=42)
    val_ratio = 0.15 / 0.85
    train, val = train_test_split(train_full, test_size=val_ratio,
                                  stratify=train_full["label"], random_state=42)

    X_tr = train[FEATURES].values; y_tr = train["label"].values
    X_va = val[FEATURES].values;   y_va = val["label"].values
    X_te = test[FEATURES].values;  y_te = test["label"].values

    imp = KNNImputer(n_neighbors=5)
    X_tr = imp.fit_transform(X_tr); X_va = imp.transform(X_va); X_te = imp.transform(X_te)

    bounds = {}
    for i, f in enumerate(FEATURES):
        obs = pd.Series(X_tr[:, i]); q1, q3 = obs.quantile(0.25), obs.quantile(0.75)
        iqr = q3 - q1
        bounds[f] = (q1 - cfg.IQR_FACTOR * iqr, q3 + cfg.IQR_FACTOR * iqr)
    for i, f in enumerate(FEATURES):
        lo, hi = bounds[f]
        X_tr[:, i] = np.clip(X_tr[:, i], lo, hi)
        X_va[:, i] = np.clip(X_va[:, i], lo, hi)
        X_te[:, i] = np.clip(X_te[:, i], lo, hi)

    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr); X_va = scaler.transform(X_va); X_te = scaler.transform(X_te)

    p_va, p_te = [], []
    runs = len(CONFIGS) * len(SEEDS)
    k = 0
    for hidden, lr, batch in CONFIGS:
        for seed in SEEDS:
            k += 1
            tf.keras.backend.clear_session()
            random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
            m = build_model(hidden, lr)
            m.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                  epochs=200, batch_size=batch, verbose=0,
                  callbacks=[tf.keras.callbacks.EarlyStopping(
                      monitor="val_loss", patience=25, restore_best_weights=True, verbose=0)])
            p_va.append(m.predict(X_va, verbose=0).ravel())
            p_te.append(m.predict(X_te, verbose=0).ravel())
            print(f"[{k:02d}/{runs}] {hidden} lr={lr} batch={batch} seed={seed} done")

    pv = np.mean(np.array(p_va), axis=0)
    pt = np.mean(np.array(p_te), axis=0)

    thr = np.arange(0.35, 0.66, 0.01)
    t_f1 = t_acc = 0.5
    vf1 = vac = 0
    for t in thr:
        f1v = f1_score(y_va, (pv >= t).astype(int), zero_division=0)
        acv = accuracy_score(y_va, (pv >= t).astype(int))
        if f1v > vf1: vf1, t_f1 = f1v, t
        if acv > vac: vac, t_acc = acv, t

    print("\n" + "=" * 78)
    print(f"Ensemble val  : AUC={roc_auc_score(y_va, pv):.3f}, "
          f"t_f1={t_f1:.2f} (val_f1={vf1:.3f}), t_acc={t_acc:.2f} (val_acc={vac:.3f})")

    def report(tag, t):
        pc = (pt >= t).astype(int)
        print(f"  TEST @ t={t:.2f}: acc={accuracy_score(y_te, pc):.3f} "
              f"f1={f1_score(y_te, pc, zero_division=0):.3f} "
              f"auc={roc_auc_score(y_te, pt):.3f}")

    print("Evaluasi data TEST (ensamble 15 model):")
    report("default 0.5", 0.5)
    report("t_f1", t_f1)
    report("t_acc", t_acc)

    out = {
        "pipeline": "V1 + ensemble (5 config x 3 seed)",
        "n_models": runs,
        "test_default": {"accuracy": round(float(accuracy_score(y_te, (pt >= 0.5).astype(int))), 4),
                          "f1": round(float(f1_score(y_te, (pt >= 0.5).astype(int), zero_division=0)), 4),
                          "auc": round(float(roc_auc_score(y_te, pt)), 4)},
        "test_at_t_f1": {"accuracy": round(float(accuracy_score(y_te, (pt >= t_f1).astype(int))), 4),
                          "f1": round(float(f1_score(y_te, (pt >= t_f1).astype(int), zero_division=0)), 4)},
        "test_at_t_acc": {"accuracy": round(float(accuracy_score(y_te, (pt >= t_acc).astype(int))), 4),
                          "f1": round(float(f1_score(y_te, (pt >= t_acc).astype(int), zero_division=0)), 4)},
    }
    with open(cfg.METRICS_DIR / "ensemble_v1_best.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n[OK] saved -> reports/metrics/ensemble_v1_best.json")


if __name__ == "__main__":
    main()