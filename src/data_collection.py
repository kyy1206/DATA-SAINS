"""
data_collection.py
==================
TAHAP 2 - Pengumpulan Data (Bab 2 & 3.2-3.3 laporan).

Mengekstrak metadata dataset (sumber, jumlah, periode, variabel, target)
dan menyimpannya sebagai data card di reports/metrics/data_collection.md
untuk dilaporkan di Bab 2.5 / 3.2 / 3.3.
"""

import pandas as pd
import numpy as np

import config as cfg


def main():
    raw = pd.read_csv(cfg.RAW_FILE)

    # Periode pengambilan data dari timestamp (YYYYMMDDThhmmss000)
    ts = pd.to_datetime(raw[cfg.COL_TIME].str[:15], format="%Y%m%dT%H%M%S")
    period_start, period_end = ts.min(), ts.max()

    n_rows = len(raw)
    n_pp = raw[cfg.COL_PARTICIPANT].nunique()
    cond_counts = raw[cfg.COL_CONDITION].value_counts()
    missing = {c: int((raw[c] == cfg.MISSING_MARKER).sum()) for c in cfg.FEATURES}

    lines = []
    add = lines.append
    add("# DATA COLLECTION (Tahap 2)\n")
    add("## 1. Sumber Dataset")
    add("- **Nama:** SWELL-KW Physiology Features (HR, HRV/RMSSD, SCL)")
    add("- **File:** `D - Physiology features (HR_HRV_SCL - final).csv`")
    add("- **Peneliti:** Koldijk, Sappelli, Verberne, Neerincx, Kraaij (2014) "
        "- *The SWELL Knowledge Work Dataset for Stress and User Modeling Research*, ICMI 2014")
    add("- **Asal:** Radboud University Nijmegen & TNO (proyek SWELL), Belanda")
    add("- **Situs resmi:** http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html")
    add("- **Kredibilitas:** dataset publik (dipakai luas di riset stres & HRV)\n")

    add("## 2. Jumlah & Periode Data")
    add(f"- Jumlah baris (data per-menit): **{n_rows}**")
    add(f"- Jumlah partisipan: **{n_pp}**")
    add(f"- Periode pengambilan: **{period_start.date()} s/d {period_end.date()}**")
    add("- Satu baris = satu menit pengukuran fisiologis per partisipan\n")

    add("## 3. Variabel yang Tersedia")
    add("| Kolom | Tipe | Keterangan |")
    add("|---|---|---|")
    add("| `PP` | kategorikal | ID partisipan (PP1..PP25) |")
    add("| `C` | numerik | Tipe blok pengukuran (1, 2, 3) |")
    add("| `Condition` | kategorikal | Kondisi kerja: R=relaksasi, N=netral, "
        "T=tekanan waktu, I=interupsi |")
    add("| `timestamp` | datetime | Waktu pengukuran |")
    add("| `HR` | numerik | Heart Rate (bpm) — **fitur input** |")
    add("| `RMSSD` | numerik | HRV domain waktu (s) — **fitur input** |")
    add("| `SCL` | numerik | Skin Conductance Level (uS) — **fitur input** |\n")

    add("## 4. Target / Label")
    add("- **Target utama:** `Condition` (kondisi kerja).")
    add("- **Target biner (proyek ini):**")
    add("  - `Stres = 1` : kondisi T (tekanan waktu) & I (interupsi)")
    add("  - `Tidak Stres = 0` : kondisi N (netral) & R (relaksasi)")
    add("- Distribusi kondisi mentah:")
    for c, n in cond_counts.items():
        add(f"  - {c} ({cfg.CONDITION_NAMES[c]}): {n}")
    add("")

    add("## 5. Data Hilang (Penanda 999)")
    for c in cfg.FEATURES:
        add(f"- `{c}`: {missing[c]} hilang ({100*missing[c]/n_rows:.1f}%) "
            "(nilai `999` = data tidak tercatat)")
    add("")

    add("## 6. Referensi Sumber Data")
    add("1. Koldijk, S., Sappelli, M., Verberne, S., Neerincx, M., & Kraaij, W. (2014). "
        "*The SWELL Knowledge Work Dataset for Stress and User Modeling Research*. "
        "Proceedings of ICMI 2014, 12-16 Nov 2014, Istanbul. ACM. DOI: 10.1145/2663204.2663257")
    add("2. Dataset publik: http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html")
    add("3. DOI dataset: https://doi.org/10.17026/DANS-X55-69ZP")

    text = "\n".join(lines)
    out = cfg.METRICS_DIR / "data_collection.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print("\nTersimpan ->", out)


if __name__ == "__main__":
    main()
