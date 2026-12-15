# TAHAP 5 - PERANCANGAN ARSITEKTUR BPNN

## 1. Desain Umum Jaringan

```
INPUT (3) -> [HIDDEN (ReLU)]* -> OUTPUT (Sigmoid) = 1 neuron
```

Klasifikasi **biner**: output menghasilkan probabilitas Stres.
- Nilai >= 0.5  -> Stres (1)
- Nilai <  0.5  -> Tidak Stres (0)

## 1b. Model Pembanding (Linear Regression)

```
INPUT (3) -> OUTPUT (linear) = 1 nilai kontinu
```

Sebagai **baseline** (bukan model utama), label 0/1 dijadikan target
kontinu (*linear probability model*). Model ini **tanpa hidden layer**, sehingga hanya dapat membentuk batas keputusan linier. Logistic Regression ditambahkan sebagai pembanding classifier linear standar.

Tujuan: membuktikan apakah penambahan hidden layer + backpropagation
benar-benar memberi nilai tambah dibanding model linier.

## 2. Komponen Arsitektur (checklist Bab 5 dosen)

| Komponen | Nilai | Keterangan |
|---|---|---|
| Jumlah input neuron | **3** | HR, RMSSD, SCL (sudah di-standardisasi) |
| Jumlah hidden layer | 1 - 3 | bervariasi antar eksperimen |
| Neuron per hidden | 8 / 12 / 16 / 24 / 32 / 48 / 64 | pola geometrik / hasil tuning |
| Fungsi aktivasi hidden | **ReLU** | menghindari vanishing gradient |
| Jumlah output neuron | **1** | klasifikasi biner |
| Fungsi aktivasi output | **Sigmoid** | probabilitas 0-1 |
| Loss | Binary Crossentropy | cocok untuk biner |
| Optimizer | **Adam** | adaptif, stabil |
| Learning rate | 0,01 / 0,005 / 0,002 / 0,001 / 0,0001 | skenario eksperimen |
| Epoch (maks) | 100 - 250 | + early stopping (patience 20; ensemble 25) |
| Batch size | 8 / 16 / 32 | skenario eksperimen |
| Regularisasi | Dropout (Model 4 & 5) | mencegah overfitting |
| Model final | **Ensemble 15 BPNN** | 5 konfigurasi × 3 seed, probabilitas dirata-rata |

## 3. Skenario Eksperimen (5 konfigurasi)

| Model | Arsitektur | LR | Epoch | Batch | Dropout | Desc |
|---|---|---|---|---|---|---|
| Model 1 | 8 | 0.01 | 100 | 16 | - | 1 hidden layer (8 neuron), lr=0.01, epoch=100, batch=16 |
| Model 2 | 16-8 | 0.01 | 100 | 16 | - | 2 hidden layer (16-8), lr=0.01, epoch=100, batch=16 |
| Model 3 | 32-16-8 | 0.001 | 200 | 16 | - | 3 hidden layer (32-16-8), lr=0.001, epoch=200, batch=16 |
| Model 4 | 16-8 | 0.001 | 200 | 32 | 0.2 | 2 hidden layer (16-8) + dropout 0.2, lr=0.001, epoch=200, batch=32 |
| Model 5 | 64-32-16 | 0.0001 | 250 | 32 | 0.2 | 3 hidden layer (64-32-16) + dropout 0.2, lr=0.0001, epoch=250, batch=32 |

## 4. Alur Pelatihan (Backpropagation)

1. **Feedforward** - input diproses tiap lapisan hingga output (probabilitas stres).
2. **Hitung error** - Binary Crossentropy antara output dan label.
3. **Backpropagation** - error dirambatkan mundur, gradien dihitung dengan aturan rantai.
4. **Update bobot** - Adam memperbarui bobot dengan learning rate sesuai skenario.
5. Ulangi per epoch sampai konvergen / early stopping.

## 5. Perbandingan Model Linear vs BPNN (data test)

| Model (data test, t=0,5) | Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Linear Regression | 0.6333 | 0.6418 | 0.9005 | 0.7495 | 0.5863 |
| Logistic Regression | 0.6303 | 0.6447 | 0.8756 | 0.7426 | 0.588 |
| BPNN Model 3 (tunggal) | 0.6939 | 0.7252 | 0.801 | 0.7612 | 0.704 |
| Ensemble 15 BPNN (final) | 0.7182 | 0.7231 | 0.8706 | 0.7901 | 0.724 |

R² regresi linear: train 0.0539 · test 0.0156.
Koefisien linear (fitur ter-standardisasi): {'HR': -0.0704, 'RMSSD': 0.0237, 'SCL': 0.0734}.

Grafik: `fig_20_perbandingan_baseline.png`; diagram arsitektur: `fig_12_arsitektur_bpnn.png` (BPNN vs linear).
Selisih AUC (±0,14) menunjukkan hubungan fitur–label bersifat **nonlinier**, sehingga BPNN lebih tepat dipakai sebagai model utama.