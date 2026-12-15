"""
data_prep.py
============
Tahap Pengumpulan Data (B) dan Data Preprocessing (C) - PIPELINE FINAL (V1).

Perubahan berdasarkan hasil analisis:
  - Fase R (relaksasi) BUKAN kondisi kerja -> DIHAPUS dari dataset.
  - Baris yang KETIGA fiturnya hilang (999) -> DIHAPUS (tidak informatif).
  - Label biner: Stres {T, I} = 1 ; Tidak Stres {N} = 0.
  - Missing value: IMPUTASI KNN (5 tetangga), di-fit pada TRAIN.
  - Outlier: winsorizing batas IQR 1.5 dari TRAIN.
  - Standardisasi: StandardScaler di-fit pada TRAIN.
  - Split 70/15/15 stratified (anti data leakage).

Alur: load -> clean -> buang R -> label -> dedup -> buang baris kosong ->
      split -> imputasi KNN -> winsorizing -> standardisasi -> simpan.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as cfg


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(cfg.RAW_FILE)
    keep = [cfg.COL_PARTICIPANT, cfg.COL_BLOCK, cfg.COL_CONDITION, cfg.COL_TIME] + cfg.FEATURES
    return df[keep].copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    for c in cfg.FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace(cfg.MISSING_MARKER, np.nan)
    return df


def drop_relax(df: pd.DataFrame) -> pd.DataFrame:
    n_before = len(df)
    df = df[df[cfg.COL_CONDITION] != "R"].reset_index(drop=True)
    print(f"3. Buang fase R (relaksasi): {n_before - len(df)} baris -> sisa {len(df)}")
    return df


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    df[cfg.TARGET_COL] = df[cfg.COL_CONDITION].apply(
        lambda c: 1 if c in cfg.STRESS_CONDITIONS else 0
    )
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(
        subset=[cfg.COL_PARTICIPANT, cfg.COL_CONDITION, cfg.COL_TIME] + cfg.FEATURES
    ).reset_index(drop=True)
    print(f"  duplikat dihapus: {before - len(df)}")
    return df


def drop_unmeasurable(df: pd.DataFrame) -> pd.DataFrame:
    """Buang baris yang seluruh fiturnya hilang (tidak ada informasi sama sekali).

    Untuk baris seperti ini KNN tidak punya dasar mengukur kemiripan, sehingga
    scikit-learn mengisinya dengan rata-rata train -> semua baris menjadi
    vektor konstan yang sama. Baris itu hanya menambah noise pada model.
    """
    if not cfg.DROP_ALL_MISSING:
        return df
    n_before = len(df)
    df = df[~df[cfg.FEATURES].isna().all(axis=1)].reset_index(drop=True)
    print(f"3b. Baris tanpa fitur terukur: {n_before - len(df)} dibuang "
          f"-> sisa {len(df)}")
    return df


def main():
    print("=" * 70)
    print("TAHAP PREPROCESSING - PIPELINE FINAL (V1: buang R + KNN)")
    print("=" * 70)

    df = load_raw()
    n_raw_total = len(df)
    print(f"1. Data mentah        : {n_raw_total} baris, {len(cfg.FEATURES)} fitur")

    df = clean(df)
    missing_before = df[cfg.FEATURES].isna().sum().to_dict()
    print(f"2. Missing (999->NaN) : {missing_before}")

    df = drop_relax(df)
    n_after_relax = len(df)
    df = add_label(df)
    df = remove_duplicates(df)
    n_before_unmeasurable = len(df)
    df = drop_unmeasurable(df)
    n_dropped_unmeasurable = n_before_unmeasurable - len(df)
    print(f"4. Label: Stres {{T, I}}=1 ; Tidak Stres N=0 "
          f"-> {int(df[cfg.TARGET_COL].sum())} stres, "
          f"{int((df[cfg.TARGET_COL] == 0).sum())} tidak")

    # 5: split stratified 70/15/15 (SEBELUM imputasi agar adil)
    train_full, test = train_test_split(
        df, test_size=cfg.TEST_SIZE, stratify=df[cfg.TARGET_COL],
        random_state=cfg.RANDOM_STATE,
    )
    val_ratio = cfg.VAL_SIZE / (1.0 - cfg.TEST_SIZE)
    train, val = train_test_split(
        train_full, test_size=val_ratio, stratify=train_full[cfg.TARGET_COL],
        random_state=cfg.RANDOM_STATE,
    )
    print(f"5. Split 70/15/15     : train={len(train)}, val={len(val)}, test={len(test)}")

    # 6: imputasi KNN (fit di TRAIN)
    imputer = KNNImputer(n_neighbors=5)
    train[cfg.FEATURES] = imputer.fit_transform(train[cfg.FEATURES])
    val[cfg.FEATURES] = imputer.transform(val[cfg.FEATURES])
    test[cfg.FEATURES] = imputer.transform(test[cfg.FEATURES])
    print(f"6. Imputasi KNN(5)    : selesai (n_neighbors=5)")

    # 7: winsorizing (bound dari TRAIN - sudah tanpa NaN)
    bounds = {}
    for feat in cfg.FEATURES:
        q1, q3 = train[feat].quantile(0.25), train[feat].quantile(0.75)
        iqr = q3 - q1
        bounds[feat] = (float(q1 - cfg.IQR_FACTOR * iqr), float(q3 + cfg.IQR_FACTOR * iqr))
    for d in (train, val, test):
        for feat in cfg.FEATURES:
            lo, hi = bounds[feat]
            d[feat] = d[feat].clip(lo, hi)
    print(f"7. Batas outlier IQR  : {bounds}")

    # 8: standardisasi (fit di TRAIN)
    scaler = StandardScaler().fit(train[cfg.FEATURES])
    scaled_cols = [c + "_scaled" for c in cfg.FEATURES]
    for d in (train, val, test):
        d[scaled_cols] = scaler.transform(d[cfg.FEATURES])
    print(f"8. Standardisasi      : mean={scaler.mean_.round(3).tolist()}, "
          f"std={scaler.scale_.round(3).tolist()}")

    # 9: simpan
    train.to_csv(cfg.SPLITS_DIR / "train.csv", index=False)
    val.to_csv(cfg.SPLITS_DIR / "validation.csv", index=False)
    test.to_csv(cfg.SPLITS_DIR / "test.csv", index=False)

    clean_all = pd.concat([train, val, test]).sort_index()
    clean_all.to_csv(cfg.PROCESSED_DIR / "physiology_features_clean.csv", index=False)

    joblib.dump(scaler, cfg.SCALER_FILE)
    joblib.dump(imputer, cfg.IMPUTER_FILE)
    joblib.dump(bounds, cfg.OUTLIER_FILE)

    summary = {
        "pipeline": "V1 FINAL (buang R + imputasi KNN + global scaler)",
        "n_raw_total": int(n_raw_total),
        "n_dropped_relax": int(n_raw_total - n_after_relax),
        "n_dropped_unmeasurable": int(n_dropped_unmeasurable),
        "n_used": int(len(df)),
        "features": cfg.FEATURES,
        "missing_before": {k: int(v) for k, v in missing_before.items()},
        "outlier_bounds": {k: list(v) for k, v in bounds.items()},
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "n_neighbors": 5,
        "split_sizes": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "label_mapping": {"1": "Stres (T, I)", "0": "Tidak Stres (N)"},
        "condition_distribution_total": df[cfg.COL_CONDITION].value_counts().to_dict(),
        "class_distribution_total": df[cfg.TARGET_COL].value_counts().to_dict(),
    }
    with open(cfg.METRICS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nDistribusi kondisi (final):", df[cfg.COL_CONDITION].value_counts().to_dict())
    print("Distribusi label  (final):", df[cfg.TARGET_COL].value_counts().to_dict())
    print("\nSelesai. Pipeline V1 tersimpan (processed, splits, artifacts).")


if __name__ == "__main__":
    main()