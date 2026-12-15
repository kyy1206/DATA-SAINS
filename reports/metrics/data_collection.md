# DATA COLLECTION (Tahap 2)

## 1. Sumber Dataset
- **Nama:** SWELL-KW Physiology Features (HR, HRV/RMSSD, SCL)
- **File:** `D - Physiology features (HR_HRV_SCL - final).csv`
- **Peneliti:** Koldijk, Sappelli, Verberne, Neerincx, Kraaij (2014) - *The SWELL Knowledge Work Dataset for Stress and User Modeling Research*, ICMI 2014
- **Asal:** Radboud University Nijmegen & TNO (proyek SWELL), Belanda
- **Situs resmi:** http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html
- **Kredibilitas:** dataset publik (dipakai luas di riset stres & HRV)

## 2. Jumlah & Periode Data
- Jumlah baris (data per-menit): **3140**
- Jumlah partisipan: **25**
- Periode pengambilan: **2012-09-18 s/d 2012-11-07**
- Satu baris = satu menit pengukuran fisiologis per partisipan

## 3. Variabel yang Tersedia
| Kolom | Tipe | Keterangan |
|---|---|---|
| `PP` | kategorikal | ID partisipan (PP1..PP25) |
| `C` | numerik | Tipe blok pengukuran (1, 2, 3) |
| `Condition` | kategorikal | Kondisi kerja: R=relaksasi, N=netral, T=tekanan waktu, I=interupsi |
| `timestamp` | datetime | Waktu pengukuran |
| `HR` | numerik | Heart Rate (bpm) — **fitur input** |
| `RMSSD` | numerik | HRV domain waktu (s) — **fitur input** |
| `SCL` | numerik | Skin Conductance Level (uS) — **fitur input** |

## 4. Target / Label
- **Target utama:** `Condition` (kondisi kerja).
- **Target biner (proyek ini):**
  - `Stres = 1` : kondisi T (tekanan waktu) & I (interupsi)
  - `Tidak Stres = 0` : kondisi N (netral) & R (relaksasi)
- Distribusi kondisi mentah:
  - N (Netral (tanpa stres)): 1029
  - I (Interupsi): 996
  - T (Tekanan Waktu): 664
  - R (Relaksasi): 451

## 5. Data Hilang (Penanda 999)
- `HR`: 1650 hilang (52.5%) (nilai `999` = data tidak tercatat)
- `RMSSD`: 1650 hilang (52.5%) (nilai `999` = data tidak tercatat)
- `SCL`: 562 hilang (17.9%) (nilai `999` = data tidak tercatat)

## 6. Referensi Sumber Data
1. Koldijk, S., Sappelli, M., Verberne, S., Neerincx, M., & Kraaij, W. (2014). *The SWELL Knowledge Work Dataset for Stress and User Modeling Research*. Proceedings of ICMI 2014, 12-16 Nov 2014, Istanbul. ACM. DOI: 10.1145/2663204.2663257
2. Dataset publik: http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html
3. DOI dataset: https://doi.org/10.17026/DANS-X55-69ZP