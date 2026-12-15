"""
experiments_improved.py
=======================
Eksperimen perbaikan: membandingkan pengaruh penanganan LABEL, IMPUTASI,
FITUR (window), dan NORMALISASI terhadap kinerja BPNN (arsitektur Model 3
dijadikan sama untuk semua varian).

Arsitektur tetap: 3/6 input -> [ReLU] -> Sigmoid ; Adam; early stopping.

Hasil -> reports/metrics/improvement_experiments.csv (+ dicetak).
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

SEED = cfg.RANDOM_STATE
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_FEATURES = ["HR", "RMSSD", "SCL"]
WINDOW = 5  # agregasi per 5 menit


# ---------------------------------------------------------------------------
# Load & bangun data
# ---------------------------------------------------------------------------
def load_raw():
    df = pd.read_csv(cfg.RAW_FILE)
    keep = [cfg.COL_PARTICIPANT, cfg.COL_CONDITION, cfg.COL_TIME] + BASE_FEATURES
    df = df[keep]
    for c in BASE_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(cfg.MISSING_MARKER, np.nan)
    return df


def build_dataset(label_mode, use_window):
    df = load_raw()
    if label_mode == "drop_R":
        df = df[df[cfg.COL_CONDITION] != "R"].reset_index(drop=True)
    if cfg.DROP_ALL_MISSING:   # buang baris tanpa fitur terukur (lihat config)
        df = df[~df[BASE_FEATURES].isna().all(axis=1)].reset_index(drop=True)
    df["label"] = df[cfg.COL_CONDITION].apply(
        lambda c: 1 if c in cfg.STRESS_CONDITIONS else 0)

    if use_window:
        return aggregate_windows(df, BASE_FEATURES)
    return df


def aggregate_windows(df, feats):
    rows = []
    for (pp, cond), g in df.sort_values(cfg.COL_TIME).groupby([cfg.COL_PARTICIPANT,
                                                               cfg.COL_CONDITION]):
        n = len(g)
        for start in range(0, n - n % WINDOW, WINDOW):
            chunk = g.iloc[start:start + WINDOW]
            r = {cfg.COL_PARTICIPANT: pp, cfg.COL_CONDITION: cond, "label": int(chunk["label"].iloc[0])}
            for f in feats:
                v = chunk[f].astype(float)
                r[f + "_mean"] = v.mean() if v.notna().any() else np.nan
                r[f + "_std"] = v.std() if v.notna().sum() >= 2 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def split_data(df):
    train_full, test = train_test_split(df, test_size=cfg.TEST_SIZE,
                                        stratify=df["label"], random_state=SEED)
    val_ratio = cfg.VAL_SIZE / (1.0 - cfg.TEST_SIZE)
    train, val = train_test_split(train_full, test_size=val_ratio,
                                  stratify=train_full["label"], random_state=SEED)
    return train, val, test


def winsorize_bounds(train, features):
    b = {}
    for f in features:
        obs = train[f].dropna()
        q1, q3 = obs.quantile(0.25), obs.quantile(0.75)
        iqr = q3 - q1
        b[f] = (float(q1 - cfg.IQR_FACTOR * iqr), float(q3 + cfg.IQR_FACTOR * iqr))
    return b


def apply_clip(df, bounds, features):
    d = df.copy()
    for f in features:
        lo, hi = bounds[f]
        d[f] = d[f].clip(lo, hi)
    return d


def build_model(n_input):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_input,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def run_variant(name, label_mode, use_window, norm_global):
    df = build_dataset(label_mode, use_window)
    if use_window:
        features = [f + "_mean" for f in BASE_FEATURES] + [f + "_std" for f in BASE_FEATURES]
    else:
        features = list(BASE_FEATURES)

    train, val, test = split_data(df)

    # 1. imputasi KNN (fit di train)
    imp = KNNImputer(n_neighbors=5)
    train[features] = imp.fit_transform(train[features])
    val[features] = imp.transform(val[features])
    test[features] = imp.transform(test[features])

    # 2. winsorizing (bound dari nilai teramati train)
    bounds = winsorize_bounds(train, features)
    train, val, test = (apply_clip(train, bounds, features),
                        apply_clip(val, bounds, features),
                        apply_clip(test, bounds, features))

    # 3. normalisasi: per-participant ATAU global
    if norm_global:
        scaler = StandardScaler().fit(train[features])
        for d in (train, val, test):
            d[features] = scaler.transform(d[features])
    else:
        # normalisasi per partisipan (baseline sendiri; stat dari TRAIN)
        means = train.groupby(cfg.COL_PARTICIPANT)[features].mean()
        stds = train.groupby(cfg.COL_PARTICIPANT)[features].std()
        gmean_global = train[features].mean().values
        gstd_global = train[features].std().values
        stats = {str(pp): (means.loc[pp].values, stds.loc[pp].values)
                 for pp in means.index}
        for d in (train, val, test):
            arr = []
            for _, row in d.iterrows():
                m, s = stats.get(row[cfg.COL_PARTICIPANT], (gmean_global, gstd_global))
                s = np.where(s < 1e-8, 1e-8, s)
                arr.append((row[features].values - m) / s)
            d[features] = np.array(arr)

    X_tr, y_tr = train[features].values.astype(np.float32), train["label"].values
    X_va, _ = val[features].values.astype(np.float32), val["label"].values
    X_te, y_te = test[features].values.astype(np.float32), test["label"].values

    model = build_model(len(features))
    model.fit(X_tr, y_tr, validation_data=(X_va, val["label"].values),
              epochs=150, batch_size=16, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=15, restore_best_weights=True, verbose=0)])

    p = model.predict(X_te, verbose=0).ravel()
    pc = (p >= 0.5).astype(int)
    res = {
        "variant": name,
        "label": label_mode,
        "imputasi": "KNN(5)",
        "fitur": f"{len(features)}",
        "fitur_detail": "+".join(features)[:60],
        "normalisasi": "global" if norm_global else "per_participant",
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_accuracy": round(float(accuracy_score(y_te, pc)), 4),
        "test_f1": round(float(f1_score(y_te, pc, zero_division=0)), 4),
        "test_auc": round(float(roc_auc_score(y_te, p)), 4),
    }
    tf.keras.backend.clear_session()
    return res


def main():
    print("=" * 78)
    print("EKSPERIMEN PERBAIKAN AKURASI (arsitektur Model 3 disamakan)")
    print("=" * 78)

    variants = [
        # (nama, label_mode, window, norm_global)
        ("V0 label {N,R}/{T,I} + KNN + global (cek)",           "current", False, True),
        ("V1 drop_R + KNN + global",                            "drop_R",  False, True),
        ("V2 drop_R + KNN + per-partisipan",               "drop_R", False, False),
        ("V3 drop_R + KNN + window6 + global",             "drop_R", True,  True),
        ("V4 drop_R + KNN + window6 + per-partisipan",     "drop_R", True,  False),
        ("V5 {N,R}/{T,I} + KNN + global (efek KNN saja)",  "current", False, True),
    ]
    results = []
    for name, lm, w, ng in variants:
        print("-" * 78)
        print("MULAI:", name)
        r = run_variant(name, lm, w, ng)
        results.append(r)
        print(f"  -> acc={r['test_accuracy']:.4f} f1={r['test_f1']:.4f} auc={r['test_auc']:.4f} "
              f"(n_train={r['n_train']}, n_test={r['n_test']})")

    df = pd.DataFrame(results)
    df.to_csv(cfg.METRICS_DIR / "improvement_experiments.csv", index=False)
    with open(cfg.METRICS_DIR / "improvement_experiments.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("RINGKASAN PERBANDINGAN (data TEST):")
    print(df[["variant", "n_train", "n_test", "test_accuracy", "test_f1",
              "test_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()