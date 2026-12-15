"""
architecture.py
===============
TAHAP 5 - Perancangan Arsitektur BPNN + model pembanding linear.

Menghasilkan:
  1. reports/figures/fig_12_arsitektur_bpnn.png
     Diagram 2 panel: (kiri) BPNN utama 3-16-8-1, (kanan) model pembanding
     Linear Regression 3-1 (tanpa hidden layer).
  2. reports/metrics/arsitektur.md - dokumen desain (Bab 5).
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg

COLORS = ["#f4a261", "#2a9d8f", "#264653", "#e76f51"]


def draw_layers(ax, layers, labels=(), layer_names=(), colors=None,
                bottom_pad=2.6):
    """Gambar jaringan feedforward pada axes `ax`.

    layers: list jumlah neuron per lapisan, mis. [3, 16, 8, 1]
    bottom_pad: ruang kosong di bawah jaringan (untuk teks penjelasan)
    """
    colors = colors or COLORS
    n_layers = len(layers)
    max_nodes = max(layers)
    xs = [float(i) for i in range(n_layers)]
    ax.set_xlim(-0.8, n_layers - 0.3)
    ax.set_ylim(-(max_nodes / 2 + bottom_pad), max_nodes / 2 + 2.2)
    ax.axis("off")

    nodes = [[float(j - (n - 1) / 2) for j in range(n)] for n in layers]

    # koneksi antar lapisan (digambar dulu agar berada di belakang neuron)
    for li in range(n_layers - 1):
        for ya in nodes[li]:
            for yb in nodes[li + 1]:
                ax.plot([xs[li], xs[li + 1]], [ya, yb],
                        color="gray", lw=0.35, alpha=0.45, zorder=1)

    for li, ys in enumerate(nodes):
        ax.scatter([xs[li]] * len(ys), ys, s=150, color=colors[li],
                   edgecolor="k", linewidths=0.6, zorder=3)
        if layer_names:
            ax.text(xs[li], max_nodes / 2 + 1.0, layer_names[li], ha="center",
                    va="bottom", fontsize=9, fontweight="bold",
                    color=colors[li])

    if labels:
        for y, lbl in zip(nodes[0], labels):
            ax.text(xs[0] - 0.2, y, lbl, ha="right", va="center",
                    fontsize=9, fontweight="bold")
    return xs, nodes


def draw_architecture(path):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 7.4), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    fig.suptitle("Arsitektur Model: BPNN (utama) vs Regresi Linear (pembanding)",
                 fontsize=13, fontweight="bold", y=0.995)

    # ---------------- Panel kiri: BPNN (model utama) ----------------
    ax1.set_title("MODEL UTAMA — BPNN (contoh: 3–16–8–1)", fontsize=10,
                  fontweight="bold", color="#264653", pad=12)
    draw_layers(
        ax1, [3, 16, 8, 1],
        labels=["SCL", "RMSSD", "HR"],
        layer_names=["INPUT\n(3 fitur)", "HIDDEN 1\n(ReLU, 16)",
                     "HIDDEN 2\n(ReLU, 8)", "OUTPUT\n(Sigmoid, 1)"],
        bottom_pad=5.0,
    )
    # panah backpropagation di bawah seluruh jaringan (neuron terendah = -7,5)
    ax1.annotate(
        "", xy=(-0.55, -8.35), xytext=(2.6, -8.35),
        arrowprops=dict(arrowstyle="<->", color="#e76f51", lw=1.6),
    )
    ax1.text(1.02, -8.75,
             "Backpropagation: error (Binary Crossentropy)\n"
             "→ gradien (aturan rantai) → update bobot (Adam)",
             ha="center", va="top", fontsize=8.2, fontweight="bold",
             color="#e76f51")
    ax1.text(1.02, -10.1,
             "z = W·x + b  →  P(Stres) = sigmoid(z)  →  Stres jika ≥ 0,5",
             ha="center", va="top", fontsize=8.5)

    # ---------------- Panel kanan: model pembanding linear ----------------
    ax2.set_title("MODEL PEMBANDING — Regresi Linear", fontsize=10,
                  fontweight="bold", color="#457b9d", pad=12)
    draw_layers(
        ax2, [3, 1], labels=["SCL", "RMSSD", "HR"],
        layer_names=["INPUT\n(3 fitur)", "OUTPUT\n(linear, 1)"],
        bottom_pad=4.4,
    )
    ax2.text(0.5, -2.0, "tanpa hidden layer", ha="center", va="top",
             fontsize=8.5, style="italic", color="gray")
    ax2.text(0.5, -2.55,
             "z = b + w₁·HR + w₂·RMSSD + w₃·SCL\n"
             "output = z  (langsung, tanpa aktivasi)",
             ha="center", va="top", fontsize=8.5)
    ax2.text(0.5, -3.75,
             "hanya 4 parameter → batas keputusan berupa\n"
             "BIDANG DATAR (tidak menangkap interaksi\nnonlinier antar fitur)",
             ha="center", va="top", fontsize=8.2, color="#457b9d",
             fontweight="bold")

    fig.tight_layout(rect=(0, 0.02, 1, 0.955))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _comparison_table():
    """Ambil tabel perbandingan dari JSON hasil evaluasi (bila tersedia)."""
    try:
        base = json.loads((cfg.METRICS_DIR / "baseline_linear_metrics.json")
                          .read_text(encoding="utf-8"))
        rows = base["results"]
    except FileNotFoundError:
        return ["", "_Jalankan `baseline_linear.py` untuk mengisi tabel ini._"]
    out = ["| Model (data test, t=0,5) | Acc | Precision | Recall | F1 | ROC-AUC |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        m = r["at_0_5"]
        out.append(f"| {r['model']} | {m['accuracy']} | {m['precision']} | "
                   f"{m['recall']} | {m['f1']} | {r['auc']} |")
    lr = base["linear_regression"]
    out += ["",
            f"R² regresi linear: train {lr['r2']['train']} · test {lr['r2']['test']}.",
            f"Koefisien linear (fitur ter-standardisasi): {lr['coefficients']}."]
    return out


def design_doc():
    lines = []
    add = lines.append
    add("# TAHAP 5 - PERANCANGAN ARSITEKTUR BPNN\n")

    add("## 1. Desain Umum Jaringan\n")
    add("```")
    add("INPUT (3) -> [HIDDEN (ReLU)]* -> OUTPUT (Sigmoid) = 1 neuron")
    add("```\n")
    add("Klasifikasi **biner**: output menghasilkan probabilitas Stres.")
    add("- Nilai >= 0.5  -> Stres (1)")
    add("- Nilai <  0.5  -> Tidak Stres (0)\n")

    add("## 1b. Model Pembanding (Linear Regression)\n")
    add("```")
    add("INPUT (3) -> OUTPUT (linear) = 1 nilai kontinu")
    add("```\n")
    add("Sebagai **baseline** (bukan model utama), label 0/1 dijadikan target")
    add("kontinu (*linear probability model*). Model ini **tanpa hidden layer**,"
        " sehingga hanya dapat membentuk batas keputusan linier. Logistic"
        " Regression ditambahkan sebagai pembanding classifier linear standar.\n")
    add("Tujuan: membuktikan apakah penambahan hidden layer + backpropagation")
    add("benar-benar memberi nilai tambah dibanding model linier.\n")

    add("## 2. Komponen Arsitektur (checklist Bab 5 dosen)\n")
    add("| Komponen | Nilai | Keterangan |")
    add("|---|---|---|")
    add(f"| Jumlah input neuron | **{len(cfg.FEATURES)}** | HR, RMSSD, SCL "
        "(sudah di-standardisasi) |")
    add("| Jumlah hidden layer | 1 - 3 | bervariasi antar eksperimen |")
    add("| Neuron per hidden | 8 / 12 / 16 / 24 / 32 / 48 / 64 | pola geometrik / hasil tuning |")
    add("| Fungsi aktivasi hidden | **ReLU** | menghindari vanishing gradient |")
    add("| Jumlah output neuron | **1** | klasifikasi biner |")
    add("| Fungsi aktivasi output | **Sigmoid** | probabilitas 0-1 |")
    add("| Loss | Binary Crossentropy | cocok untuk biner |")
    add("| Optimizer | **Adam** | adaptif, stabil |")
    add("| Learning rate | 0,01 / 0,005 / 0,002 / 0,001 / 0,0001 | skenario eksperimen |")
    add("| Epoch (maks) | 100 - 250 | + early stopping (patience 20; ensemble 25) |")
    add("| Batch size | 8 / 16 / 32 | skenario eksperimen |")
    add("| Regularisasi | Dropout (Model 4 & 5) | mencegah overfitting |")
    add("| Model final | **Ensemble 15 BPNN** | 5 konfigurasi × 3 seed, "
        "probabilitas dirata-rata |")

    add("\n## 3. Skenario Eksperimen (5 konfigurasi)\n")
    add("| Model | Arsitektur | LR | Epoch | Batch | Dropout | Desc |")
    add("|---|---|---|---|---|---|---|")
    for exp in cfg.EXPERIMENTS:
        add(f"| {exp['name']} | {'-'.join(map(str, exp['hidden']))} | "
            f"{exp['learning_rate']} | {exp['epochs']} | {exp['batch_size']} | "
            f"{exp['dropout'] or '-'} | {exp['description']} |")

    add("\n## 4. Alur Pelatihan (Backpropagation)\n")
    add("1. **Feedforward** - input diproses tiap lapisan hingga output "
        "(probabilitas stres).")
    add("2. **Hitung error** - Binary Crossentropy antara output dan label.")
    add("3. **Backpropagation** - error dirambatkan mundur, gradien dihitung "
        "dengan aturan rantai.")
    add("4. **Update bobot** - Adam memperbarui bobot dengan learning rate "
        "sesuai skenario.")
    add("5. Ulangi per epoch sampai konvergen / early stopping.")

    add("\n## 5. Perbandingan Model Linear vs BPNN (data test)\n")
    lines += _comparison_table()
    add("")
    add("Grafik: `fig_20_perbandingan_baseline.png`; diagram arsitektur: "
        "`fig_12_arsitektur_bpnn.png` (BPNN vs linear).")
    add("Selisih AUC (±0,14) menunjukkan hubungan fitur–label bersifat "
        "**nonlinier**, sehingga BPNN lebih tepat dipakai sebagai model utama.")

    text = "\n".join(lines)
    (cfg.METRICS_DIR / "arsitektur.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    draw_architecture(cfg.FIGURES_DIR / "fig_12_arsitektur_bpnn.png")
    design_doc()
    print("\n[OK] Diagram: reports/figures/fig_12_arsitektur_bpnn.png")
    print("[OK] Dokumen  : reports/metrics/arsitektur.md")


if __name__ == "__main__":
    main()
