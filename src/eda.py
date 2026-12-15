"""
eda.py
======
TAHAP 3 - Data Understanding (EDA) versi optimal.

Menghasilkan:
  1. Grafik eksplorasi data  -> reports/figures/fig_01..fig_12
  2. Tabel statistik         -> reports/metrics/eda_report.txt
  3. Uji statistik           -> reports/metrics/eda_statistics.csv, eda_tests.csv

Analisis mencakup: distribusi kelas, missing value, statistik deskriptif,
distribusi fitur, korelasi, deret waktu, perbandingan antar kondisi,
uji beda (Mann-Whitney U & Kruskal-Wallis), dan variabilitas antar partisipan.
"""

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

import config as cfg

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

PALETTE_COND = {"R": "#8ecae6", "N": "#adb5bd", "T": "#ffb703", "I": "#e76f51"}


def load_data():
    df = pd.read_csv(cfg.PROCESSED_DIR / "physiology_features_clean.csv")
    raw = pd.read_csv(cfg.RAW_FILE)
    return df, raw


def get_order(df):
    """Urutan kondisi yang benar-benar ada di data (R bisa tidak ada pada versi final)."""
    return [c for c in ["R", "N", "T", "I"] if c in df[cfg.COL_CONDITION].unique()]


# ---------------------------------------------------------------------------
# GRAFIK 01-02: distribusi kelas & missing value
# ---------------------------------------------------------------------------
def fig_condition_distribution(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    order = get_order(df)
    counts = df[cfg.COL_CONDITION].value_counts().reindex(order)
    labels = [f"{c}\n{cfg.CONDITION_NAMES[c]}" for c in order]
    sns.barplot(x=labels, y=counts.values, ax=ax[0], palette=[PALETTE_COND[c] for c in order],
                hue=labels, legend=False)
    ax[0].set_title("Jumlah Data per Kondisi Kerja")
    ax[0].set_ylabel("Jumlah baris")
    for i, v in enumerate(counts.values):
        ax[0].text(i, v + 5, str(int(v)), ha="center")

    lab = df[cfg.TARGET_COL].value_counts().sort_index()
    sns.barplot(x=[cfg.LABEL_NAMES[i] for i in lab.index], y=lab.values,
                ax=ax[1], palette="rocket", hue=[cfg.LABEL_NAMES[i] for i in lab.index],
                legend=False)
    ax[1].set_title("Distribusi Label Biner")
    ax[1].set_ylabel("Jumlah baris")
    for i, v in enumerate(lab.values):
        ax[1].text(i, v + 5, str(int(v)), ha="center")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_01_distribusi_kondisi.png")
    plt.close(fig)


def fig_missing(raw):
    sub = raw[cfg.FEATURES].replace(cfg.MISSING_MARKER, np.nan)
    pct = sub.isna().mean() * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(pct.index, pct.values, color=["#e76f51", "#e9c46a", "#2a9d8f"])
    ax.set_ylabel("Data hilang (%)")
    ax.set_title("Persentase Missing Value per Fitur (999 = hilang)")
    for b, v in zip(bars, pct.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center")
    ax.set_ylim(0, max(pct.values) * 1.2)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_02_missing_values.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 03: distribusi fitur per kelas biner (boxplot + swarm kecil)
# ---------------------------------------------------------------------------
def fig_feature_distribution(df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, feat in zip(axes, cfg.FEATURES):
        sns.boxplot(data=df, x=cfg.TARGET_COL, y=feat, ax=ax, palette="Set2",
                    hue=cfg.TARGET_COL, legend=False, width=0.55, fliersize=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([cfg.LABEL_NAMES[0], cfg.LABEL_NAMES[1]], fontsize=8)
        ax.set_title(f"Distribusi {feat} per Kelas")
        ax.set_xlabel("")
    fig.suptitle("Distribusi Fitur per Kelas Biner (Tidak Stres vs Stres)")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_03_boxplot_per_kelas.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 04: korelasi
# ---------------------------------------------------------------------------
def fig_correlation(df):
    corr = df[cfg.FEATURES + [cfg.TARGET_COL]].corr()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Korelasi antar Fitur & Label")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_04_korelasi.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 05: contoh deret waktu partisipan
# ---------------------------------------------------------------------------
def fig_timeseries(df):
    pp = "PP2"
    sub = df[df[cfg.COL_PARTICIPANT] == pp].head(400)
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for ax, feat in zip(axes, cfg.FEATURES):
        ax.plot(range(len(sub)), sub[feat].values, lw=1, color="#264653")
        ax.set_ylabel(feat)
        for i in range(1, len(sub)):
            c = sub[cfg.COL_CONDITION].iloc[i]
            ax.axvspan(i - 1, i, color=PALETTE_COND[c], alpha=0.45, lw=0)
    axes[0].set_title(f"Contoh Deret Waktu Fitur - Partisipan {pp} "
                      "(warna latar = kondisi)")
    axes[-1].set_xlabel("Menit")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE_COND[c], alpha=0.45)
               for c in get_order(df)]
    axes[0].legend(handles, [cfg.CONDITION_NAMES[c] for c in get_order(df)],
                   ncol=4, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_05_contoh_time_series.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 06: rata-rata fitur per kondisi
# ---------------------------------------------------------------------------
def fig_mean_per_condition(df):
    order = get_order(df)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, feat in zip(axes, cfg.FEATURES):
        means = df.groupby(cfg.COL_CONDITION)[feat].mean().reindex(order)
        errs = df.groupby(cfg.COL_CONDITION)[feat].std().reindex(order)
        sns.barplot(x=[cfg.CONDITION_NAMES[c] for c in order], y=means.values,
                    ax=ax, palette=[PALETTE_COND[c] for c in order],
                    hue=[cfg.CONDITION_NAMES[c] for c in order], legend=False)
        ax.errorbar(x=np.arange(len(order)), y=means.values, yerr=errs.values,
                    fmt="none", ecolor="black", capsize=3)
        ax.set_title(f"Rata-rata {feat} per Kondisi (± SD)")
        ax.set_xlabel("")
        for i, v in enumerate(means.values):
            ax.text(i, v + errs.values[i], f"{v:.1f}" if feat != "RMSSD" else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8)
    fig.suptitle("Profil Rata-rata (± SD) Fitur Fisiologis pada Tiap Kondisi Kerja")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_06_rata_rata_per_kondisi.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 07: histogram per fitur per kondisi
# ---------------------------------------------------------------------------
def fig_histogram(df):
    order = get_order(df)
    # sharex harus False: skala HR (~60-90), RMSSD (~0,01-0,09), dan SCL (~50-370)
    # sangat berbeda. Dengan sharex="col" sumbu-x satu kolom disamakan sehingga
    # histogram HR & RMSSD mengecil jadi satu garis di kiri (bug tampilan).
    fig, axes = plt.subplots(len(cfg.FEATURES), len(order), figsize=(13, 8))
    for r, feat in enumerate(cfg.FEATURES):
        for c, cond in enumerate(order):
            ax = axes[r, c]
            vals = df[df[cfg.COL_CONDITION] == cond][feat]
            ax.hist(vals, bins=25, color=PALETTE_COND[cond], alpha=0.85, edgecolor="white")
            if r == 0:
                ax.set_title(cfg.CONDITION_NAMES[cond], fontsize=10)
            ax.set_ylabel(feat, fontsize=9)
    fig.suptitle("Distribusi (Histogram) Fitur pada Tiap Kondisi Kerja")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_07_histogram_per_kondisi.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 08: KDE per kelas biner
# ---------------------------------------------------------------------------
def fig_kde(df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, feat in zip(axes, cfg.FEATURES):
        for lab, color in [(0, "#2a9d8f"), (1, "#e76f51")]:
            sns.kdeplot(data=df[df[cfg.TARGET_COL] == lab][feat], ax=ax,
                        label=cfg.LABEL_NAMES[lab], color=color, fill=True, alpha=0.35)
        ax.set_title(f"Kepadatan {feat} per Kelas")
        ax.set_xlabel(feat)
        ax.legend(fontsize=8)
    fig.suptitle("Kurva Kepadatan (KDE) Fitur: Tidak Stres vs Stres")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_08_kde_per_kelas.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 09: pairplot (scatter antar fitur, warna kondisi)
# ---------------------------------------------------------------------------
def fig_pairplot(df):
    g = sns.pairplot(
        df, vars=cfg.FEATURES, hue=cfg.COL_CONDITION,
        palette=[PALETTE_COND[c] for c in get_order(df)],
        diag_kind="kde", corner=True, plot_kws={"s": 8, "alpha": 0.4},
    )
    g.fig.suptitle("Hubungan Antar Fitur Berdasarkan Kondisi Kerja", y=1.02)
    g.savefig(cfg.FIGURES_DIR / "fig_09_scatter_pairs.png")
    plt.close(g.fig)


# ---------------------------------------------------------------------------
# GRAFIK 10: boxplot per kondisi
# ---------------------------------------------------------------------------
def fig_boxplot_condition(df):
    order = get_order(df)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, feat in zip(axes, cfg.FEATURES):
        sns.boxplot(data=df, x=cfg.COL_CONDITION, y=feat, order=order, ax=ax,
                    palette=[PALETTE_COND[c] for c in order],
                    hue=cfg.COL_CONDITION, hue_order=order, legend=False,
                    width=0.55, fliersize=3)
        ax.set_xticklabels([cfg.CONDITION_NAMES[c].split(" (")[0] for c in order], fontsize=8)
        ax.set_title(f"Boxplot {feat} per Kondisi")
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_10_boxplot_per_kondisi.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GRAFIK 11: variabilitas antar partisipan
# ---------------------------------------------------------------------------
def fig_participant_variability(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, feat in zip(axes, ["SCL", "HR"]):
        g = df.groupby(cfg.COL_PARTICIPANT)[feat].agg(["mean", "std"])
        g = g.sort_values("mean")
        ax.errorbar(x=np.arange(len(g)), y=g["mean"], yerr=g["std"],
                    fmt="o", color="#264653", ecolor="#8d99ae", capsize=2, ms=4)
        ax.set_xticks(np.arange(len(g)))
        ax.set_xticklabels(g.index, rotation=90, fontsize=6)
        ax.set_ylabel(feat)
        ax.set_xlabel("Partisipan")
        ax.set_title(f"Rata-rata (± SD) {feat} per Partisipan")
    fig.suptitle("Variabilitas Antar-Partisipan")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "fig_11_variabilitas_partisipan.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# TABEL & UJI STATISTIK
# ---------------------------------------------------------------------------
def statistical_report(df):
    lines = []
    add = lines.append
    add("=" * 72)
    add("RINGKASAN DATA UNDERSTANDING (EDA) - VERSI OPTIMAL")
    add("=" * 72)

    add(f"\nJumlah baris (data bersih) : {len(df)}")
    add(f"Jumlah partisipan          : {df[cfg.COL_PARTICIPANT].nunique()}")
    add(f"Fitur input                : {', '.join(cfg.FEATURES)}")

    add("\n[1] Distribusi Kondisi Kerja")
    for c, n in df[cfg.COL_CONDITION].value_counts().items():
        add(f"  {c} ({cfg.CONDITION_NAMES[c]:<22}) : {n:5d}  ({100*n/len(df):5.1f}%)")

    add("\n[2] Distribusi Label Biner")
    for k, n in df[cfg.TARGET_COL].value_counts().sort_index().items():
        add(f"  {cfg.LABEL_NAMES[k]:<14} : {n:5d}  ({100*n/len(df):5.1f}%)")

    add("\n[3] Statistik Deskriptif Fitur")
    add(df[cfg.FEATURES].describe().round(4).to_string())

    add("\n[4] Rata-rata Fitur per Kelas Biner")
    grp = df.groupby(cfg.TARGET_COL)[cfg.FEATURES].mean().round(4)
    grp.index = [cfg.LABEL_NAMES[i] for i in grp.index]
    add(grp.to_string())

    add("\n[5] Rata-rata Fitur per Kondisi Kerja")
    cond_mean = df.groupby(cfg.COL_CONDITION)[cfg.FEATURES].mean().round(4)
    add(cond_mean.to_string())

    add("\n[6] Korelasi antar Fitur & dengan Label")
    add(df[cfg.FEATURES].corr().round(4).to_string())
    corr = df[cfg.FEATURES + [cfg.TARGET_COL]].corr()[cfg.TARGET_COL].round(4)
    add("Korelasi dgn label:\n" + corr.to_string())

    # Uji statistik: Mann-Whitney U (biner) & Kruskal-Wallis (4 kondisi)
    add("\n[7] Uji Beda Fitur antar Kelas Biner (Mann-Whitney U)")
    add("     H0: tidak ada beda antara Tidak Stres dan Stres")
    mw_rows = []
    for feat in cfg.FEATURES:
        g0 = df[df[cfg.TARGET_COL] == 0][feat]
        g1 = df[df[cfg.TARGET_COL] == 1][feat]
        u, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        mw_rows.append({"fitur": feat, "median_0": g0.median(), "median_1": g1.median(),
                        "u_stat": u, "p_value": p, "signifikan": p < 0.05})
        add(f"  {feat:<7} median 0={g0.median():.4f} | median 1={g1.median():.4f} "
            f"| U={u:.1f} | p={p:.2e} | {'SIGNIFIKAN' if p < 0.05 else 'tidak signifikan'}")

    add("\n[8] Uji Beda Fitur antar 4 Kondisi (Kruskal-Wallis)")
    add("     H0: semua kondisi memiliki distribusi yang sama")
    kw_rows = []
    groups = [df[df[cfg.COL_CONDITION] == c][feat] for c in get_order(df)]
    for feat in cfg.FEATURES:
        groups = [df[df[cfg.COL_CONDITION] == c][feat] for c in get_order(df)]
        h, p = stats.kruskal(*groups)
        kw_rows.append({"fitur": feat, "h_stat": h, "p_value": p,
                        "signifikan": p < 0.05})
        add(f"  {feat:<7} H={h:.2f} | p={p:.2e} | "
            f"{'SIGNIFIKAN' if p < 0.05 else 'tidak signifikan'}")

    pd.DataFrame(mw_rows).to_csv(cfg.METRICS_DIR / "eda_statistics.csv", index=False)
    pd.DataFrame(kw_rows).to_csv(cfg.METRICS_DIR / "eda_tests.csv", index=False)

    # Efek ukuran Cohen's d (biner). Arah: Stres (1) - Tidak Stres (0),
    # supaya tandanya sejalan dengan korelasi terhadap label.
    add("\n[9] Efek Ukuran Cohen's d (arah: Stres - Tidak Stres)")
    for feat in cfg.FEATURES:
        g0 = df[df[cfg.TARGET_COL] == 0][feat]
        g1 = df[df[cfg.TARGET_COL] == 1][feat]
        n0, n1 = len(g0), len(g1)
        sp = np.sqrt(((n0 - 1) * g0.std(ddof=1) ** 2 + (n1 - 1) * g1.std(ddof=1) ** 2) / (n0 + n1 - 2))
        d = (g1.mean() - g0.mean()) / sp if sp > 0 else 0
        add(f"  {feat:<7} d={d:+.3f} "
            f"({'besar' if abs(d)>=0.8 else 'sedang' if abs(d)>=0.5 else 'kecil' if abs(d)>=0.2 else 'sangat kecil'})")

    add("\n[10] Interpretasi Singkat (label final N vs {T,I})")
    m0 = df[df[cfg.TARGET_COL] == 0]
    m1 = df[df[cfg.TARGET_COL] == 1]
    for feat in cfg.FEATURES:
        add(f"- {feat:<7} rata-rata Tidak Stres {m0[feat].mean():.3f} "
            f"vs Stres {m1[feat].mean():.3f}")
    add("- SCL naik saat stres (satu-satunya fitur yang searah teori umum).")
    add("- HR justru sedikit LEBIH RENDAH pada kondisi stres (efek kecil).")
    add("- RMSSD sedikit lebih tinggi saat stres - berlawanan dengan asumsi")
    add("  umum HRV turun, tetapi efeknya sangat kecil.")
    add("- Korelasi antar fitur rendah -> tidak ada masalah multikolinearitas.")
    add("- Variabilitas antar partisipan besar -> normalisasi personal dapat membantu.")
    add("- Fase R (relaksasi) sudah dikeluarkan karena bukan kondisi kerja.")
    add("- Baris yang ketiga fiturnya hilang sudah dibuang (lihat config.DROP_ALL_MISSING).")

    text = "\n".join(lines)
    (cfg.METRICS_DIR / "eda_report.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    df, raw = load_data()
    fig_condition_distribution(df)
    fig_missing(raw)
    fig_feature_distribution(df)
    fig_correlation(df)
    fig_timeseries(df)
    fig_mean_per_condition(df)
    fig_histogram(df)
    fig_kde(df)
    fig_pairplot(df)
    fig_boxplot_condition(df)
    fig_participant_variability(df)
    statistical_report(df)
    print("\n[OK] Grafik EDA tersimpan di:", cfg.FIGURES_DIR)


if __name__ == "__main__":
    main()
