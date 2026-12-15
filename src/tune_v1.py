"""
tune_v1.py
==========
Hyperparameter tuning pada PIPELINE V1 (label N vs {T,I}, KNN impution,
global scaler) untuk mendorong accuracy & AUC >= 0.70.

Search: 18 kombinasi (hidden, learning_rate, batch_size) secara seeded-random.
Pemilihan model berdasar VALIDASI (bukan test). Threshold optimal juga dicari
pada validasi. Hasil akhir dilaporkan pada data TEST.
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

SEED = cfg.RANDOM_STATE
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

FEATURES = ["HR", "RMSSD", "SCL"]


# ---------------------------------------------------------------------------
def load_v1_data():
    df = pd.read_csv(cfg.RAW_FILE)
    df = df[[cfg.COL_PARTICIPANT, cfg.COL_CONDITION] + FEATURES]
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(cfg.MISSING_MARKER, np.nan)
    df = df[df[cfg.COL_CONDITION] != "R"].reset_index(drop=True)   # V1: buang R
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


def val_metrics(model, X, y):
    p = model.predict(X, verbose=0).ravel()
    pc = (p >= 0.5).astype(int)
    return {"acc": accuracy_score(y, pc), "f1": f1_score(y, pc, zero_division=0),
            "auc": roc_auc_score(y, p)}


def main():
    print("=" * 78)
    print("TUNING HYPERPARAMETER PIPELINE V1 (target acc & auc >= 0.70)")
    print("=" * 78)

    df = load_v1_data()
    print(f"Data (drop R, N vs {{T,I}}): {len(df)} baris | "
          f"Stres={int(df['label'].sum())}, Tidak={int((df['label']==0).sum())}")

    train_full, test = train_test_split(df, test_size=0.15, stratify=df["label"],
                                        random_state=SEED)
    val_ratio = 0.15 / 0.85
    train, val = train_test_split(train_full, test_size=val_ratio,
                                  stratify=train_full["label"], random_state=SEED)
    print(f"split: train={len(train)}, val={len(val)}, test={len(test)}")

    X_tr = train[FEATURES].values;  y_tr = train["label"].values
    X_va = val[FEATURES].values;    y_va = val["label"].values
    X_te = test[FEATURES].values;   y_te = test["label"].values

    # imputasi KNN (fit train)
    imp = KNNImputer(n_neighbors=5)
    X_tr = imp.fit_transform(X_tr); X_va = imp.transform(X_va); X_te = imp.transform(X_te)

    # winsorizing (train teramati)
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

    # standardisasi
    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr); X_va = scaler.transform(X_va); X_te = scaler.transform(X_te)

    # kandidat config (seeded random search)
    archs = [(8,), (16,), (16, 8), (32, 16), (24, 12), (32, 16, 8), (64, 32), (48, 24, 12)]
    lrs = [0.0005, 0.001, 0.002, 0.005]
    batches = [8, 16, 32]
    rng = random.Random(SEED)
    configs = []
    seen = set()
    while len(configs) < 18:
        a = rng.choice(archs); lr = rng.choice(lrs); b = rng.choice(batches)
        key = (a, lr, b)
        if key in seen:
            continue
        seen.add(key)
        configs.append({"hidden": list(a), "lr": lr, "batch": b})

    results = []
    best = None
    for i, cfgm in enumerate(configs, 1):
        tf.keras.backend.clear_session()
        m = build_model(cfgm["hidden"], cfgm["lr"])
        m.fit(X_tr, y_tr, validation_data=(X_va, y_va),
              epochs=200, batch_size=cfgm["batch"], verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=20, restore_best_weights=True, verbose=0)])
        v = val_metrics(m, X_va, y_va)
        results.append({**cfgm, "val_acc": round(v["acc"], 4),
                        "val_f1": round(v["f1"], 4), "val_auc": round(v["auc"], 4)})
        tag = "  *" if (best is None or v["auc"] > best["v"]["auc"]) else ""
        print(f"[{i:02d}] hidden={cfgm['hidden']} lr={cfgm['lr']} batch={cfgm['batch']:2d} "
              f"-> val_acc={v['acc']:.3f} val_f1={v['f1']:.3f} val_auc={v['auc']:.3f}{tag}")
        if best is None or v["auc"] > best["v"]["auc"]:
            best = {"config": cfgm, "v": v, "model": m}

    df_res = pd.DataFrame(results)
    df_res.to_csv(cfg.METRICS_DIR / "tuning_v1.csv", index=False)

    # ===== evaluasi BEST (config terbaik validasi) di TEST =====
    m = best["model"]
    print("\n" + "=" * 78)
    print("KONFIGURASI TERBAIK (by val AUC):", best["config"])

    p_va = m.predict(X_va, verbose=0).ravel()
    p_te = m.predict(X_te, verbose=0).ravel()

    # threshold tuning di validasi: max F1 & max accuracy
    thr = np.arange(0.30, 0.71, 0.01)
    best_t_f1, best_t_acc = 0.5, 0.5
    ibf = iba = 0
    for t in thr:
        f1v = f1_score(y_va, (p_va >= t).astype(int), zero_division=0)
        accv = accuracy_score(y_va, (p_va >= t).astype(int))
        if f1v > best_t_f1: best_t_f1, ibf = f1v, t
        if accv > best_t_acc: best_t_acc, iba = accv, t
    print(f"threshold optimal: t_F1={ibf:.2f} (val_f1={best_t_f1:.3f}), "
          f"t_acc={iba:.2f} (val_acc={best_t_acc:.3f})")

    def report(tag, t):
        pc = (p_te >= t).astype(int)
        print(f"  TEST @ t={t:.2f}: acc={accuracy_score(y_te, pc):.3f} "
              f"f1={f1_score(y_te, pc, zero_division=0):.3f} "
              f"auc={roc_auc_score(y_te, p_te):.3f}")

    print("\nEvaluasi data TEST:")
    report("default 0.5", 0.5)
    report("t_f1", ibf)
    report("t_acc", iba)

    out = {
        "pipeline": "V1 (buang R) + KNN + global",
        "best_config": {k: (list(v) if isinstance(v, (tuple, list)) else v)
                        for k, v in best["config"].items()},
        "val_metrics": best["v"],
        "threshold_tuned": {"t_f1": float(ibf), "t_acc": float(iba)},
        "test_default": {
            "accuracy": round(float(accuracy_score(y_te, (p_te >= 0.5).astype(int))), 4),
            "f1": round(float(f1_score(y_te, (p_te >= 0.5).astype(int), zero_division=0)), 4),
            "auc": round(float(roc_auc_score(y_te, p_te)), 4),
        },
        "test_at_t_f1": {
            "accuracy": round(float(accuracy_score(y_te, (p_te >= ibf).astype(int))), 4),
            "f1": round(float(f1_score(y_te, (p_te >= ibf).astype(int), zero_division=0)), 4),
        },
        "test_at_t_acc": {
            "accuracy": round(float(accuracy_score(y_te, (p_te >= iba).astype(int))), 4),
            "f1": round(float(f1_score(y_te, (p_te >= iba).astype(int), zero_division=0)), 4),
        },
    }
    with open(cfg.METRICS_DIR / "tuning_v1_best.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n[OK] saved: tuning_v1.csv & tuning_v1_best.json, best config ->",
          best["config"])


if __name__ == "__main__":
    main()