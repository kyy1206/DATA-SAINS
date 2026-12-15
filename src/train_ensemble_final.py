"""
train_ensemble_final.py
=======================
PIPELINE FINAL (hasil keputusan): Ensemble BPNN pada dataset V1
(label N vs {T,I} - fase relaksasi R dibuang, imputasi KNN, skala global).

Melatih 15 model (5 konfigurasi terbaik dari tuning x 3 seed), menyimpan:
  - model        : models/trained/ensemble/*.keras
  - preprocessing: models/artifacts_ensemble/{imputer,bounds,scaler}.joblib
  - metrik       : reports/metrics/ensemble_final_metrics.json
Hasil akhir dievaluasi pada data TEST.

Catatan: threshold keputusan optimal (t_f1) dipilih pada data VALIDASI,
bukan test, agar laporan jujur.
"""

import json
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as cfg

FEATURES = ["HR", "RMSSD", "SCL"]
# 5 konfigurasi terbaik hasil tuning_v1.csv (diurutkan val AUC, tanpa duplikat)
CONFIGS = [([32, 16, 8], 0.002, 8), ([48, 24, 12], 0.002, 8), ([32, 16], 0.005, 8),
           ([24, 12], 0.001, 8), ([32, 16], 0.002, 8)]
SEEDS = [42, 7, 123]
ENS_DIR = cfg.TRAINED_DIR / "ensemble"
ART_DIR = cfg.MODELS_DIR / "artifacts_ensemble"
ENS_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)


def load_v1_data():
    df = pd.read_csv(cfg.RAW_FILE)
    df = df[[cfg.COL_PARTICIPANT, cfg.COL_CONDITION] + FEATURES]
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(cfg.MISSING_MARKER, np.nan)
    df = df[df[cfg.COL_CONDITION] != "R"].reset_index(drop=True)   # buang fase R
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
    print("PIPELINE FINAL - ENSEMBLE BPNN (V1: buang R, KNN, global)")
    print("=" * 78)

    df = load_v1_data()
    print(f"Data final: {len(df)} baris (N={int((df['label']==0).sum())}, "
          f"Stres={int(df['label'].sum())})")

    # split tetap (42) sama dengan eksperimen
    train_full, test = train_test_split(df, test_size=0.15, stratify=df["label"],
                                        random_state=42)
    val_ratio = 0.15 / 0.85
    train, val = train_test_split(train_full, test_size=val_ratio,
                                  stratify=train_full["label"], random_state=42)

    X_tr = train[FEATURES].values; y_tr = train["label"].values
    X_va = val[FEATURES].values;   y_va = val["label"].values
    X_te = test[FEATURES].values;  y_te = test["label"].values

    # ---- preprocessing (fit train, disimpan) ----
    imp = KNNImputer(n_neighbors=5)
    X_tr = imp.fit_transform(X_tr); X_va = imp.transform(X_va); X_te = imp.transform(X_te)

    bounds = {}
    for i, f in enumerate(FEATURES):
        s = pd.Series(X_tr[:, i]); q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        bounds[f] = (float(q1 - cfg.IQR_FACTOR * iqr), float(q3 + cfg.IQR_FACTOR * iqr))
    for i, f in enumerate(FEATURES):
        lo, hi = bounds[f]
        X_tr[:, i] = np.clip(X_tr[:, i], lo, hi)
        X_va[:, i] = np.clip(X_va[:, i], lo, hi)
        X_te[:, i] = np.clip(X_te[:, i], lo, hi)

    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr); X_va = scaler.transform(X_va); X_te = scaler.transform(X_te)

    joblib.dump(imp, ART_DIR / "imputer.joblib")
    joblib.dump(bounds, ART_DIR / "outlier_bounds.joblib")
    joblib.dump(scaler, ART_DIR / "scaler.joblib")

    # ---- latih & simpan 15 model ----
    p_va, p_te = [], []
    meta_models = []
    total = len(CONFIGS) * len(SEEDS)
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
                      monitor="val_loss", patience=25, restore_best_weights=True,
                      verbose=0)])
            fname = f"model_{k:02d}_h{'-'.join(map(str, hidden))}_lr{lr}_b{batch}_s{seed}.keras"
            m.save(ENS_DIR / fname)
            meta_models.append({"file": fname, "hidden": hidden,
                                "lr": lr, "batch": batch, "seed": seed})
            p_va.append(m.predict(X_va, verbose=0).ravel())
            p_te.append(m.predict(X_te, verbose=0).ravel())
            print(f"[{k:02d}/{total}] simpan {fname}")
    tf.keras.backend.clear_session()

    pv = np.mean(np.array(p_va), axis=0)
    pt = np.mean(np.array(p_te), axis=0)

    # threshold optimal pada VALIDASI
    thr = np.arange(0.30, 0.71, 0.01)
    t_f1 = 0.5
    vf1 = 0
    for t in thr:
        f1v = f1_score(y_va, (pv >= t).astype(int), zero_division=0)
        if f1v > vf1: vf1, t_f1 = f1v, t

    def ev(t):
        pc = (pt >= t).astype(int)
        return {"accuracy": round(float(accuracy_score(y_te, pc)), 4),
                "f1": round(float(f1_score(y_te, pc, zero_division=0)), 4),
                "auc": round(float(roc_auc_score(y_te, pt)), 4)}

    res_default = ev(0.5)
    res_final = ev(t_f1)

    print("\n" + "=" * 78)
    print(f"Threshold t_f1 (dari VALIDASI) = {t_f1:.2f} (val_f1={vf1:.3f})")
    print(f"TEST @ t=0.50 : acc={res_default['accuracy']} f1={res_default['f1']} "
          f"auc={res_default['auc']}")
    print(f"TEST @ t={t_f1:.2f} : acc={res_final['accuracy']} f1={res_final['f1']} "
          f"auc={res_final['auc']}  << RESULT FINAL")
    print("=" * 78)

    meta = {
        "pipeline": "V1 (buang R) + KNN + global + ENSEMBLE (15 model)",
        "n_rows": int(len(df)),
        "label_mapping": {"1": "Stres (T, I)", "0": "Tidak Stres (N)"},
        "features": FEATURES,
        "configs": CONFIGS,
        "seeds": SEEDS,
        "epochs_max": 200,
        "early_stopping_patience": 25,
        "threshold_default": 0.5,
        "threshold_final": float(t_f1),
        "val_f1_at_tf1": float(vf1),
        "split": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "test_default": res_default,
        "test_final": res_final,   # dipakai laporan & aplikasi
        "models": meta_models,
    }
    (cfg.METRICS_DIR / "ensemble_final_metrics.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(cfg.METRICS_DIR / "test_metrics_final.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": float(t_f1), **res_final}, f, indent=2, ensure_ascii=False)
    print("\n[OK] disimpan: models/trained/ensemble/ (15 model), "
          "models/artifacts_ensemble/, reports/metrics/ensemble_final_metrics.json")


if __name__ == "__main__":
    main()