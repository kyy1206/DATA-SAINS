"""
app.py
======
TAHAP 8 - Aplikasi klasifikasi stres (Streamlit), tampilan minimalis.

Model: PIPELINE FINAL V1 - Ensemble 15 BPNN
(label N vs {T,I}; fase relaksasi R dibuang; imputasi KNN; skala global).

Alur: INPUT (HR, RMSSD, SCL) -> winsorizing -> scaler -> rata-rata probabilitas
      15 model BPNN -> OUTPUT (Stres / Tidak stres) + probabilitas.

Jalankan:  streamlit run app/app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# ---------------------------------------------------------------------------
# Path & konfigurasi
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
ENS_DIR = ROOT / "models" / "trained" / "ensemble"
ART_DIR = ROOT / "models" / "artifacts_ensemble"
BASE_DIR = ROOT / "models" / "artifacts"

FEATURES = ["HR", "RMSSD", "SCL"]
THRESHOLD = 0.5

# Nilai awal & dua contoh nyata dari data test (dipakai tombol "isi cepat").
DEFAULTS = {"hr": 75.0, "rmssd": 0.045, "scl": 160.0}
EXAMPLES = {
    "tenang": {"hr": 87.0, "rmssd": 0.036, "scl": 66.0},
    "stres": {"hr": 74.0, "rmssd": 0.021, "scl": 434.0},
}

st.set_page_config(
    page_title="Deteksi stres kerja · BPNN",
    page_icon=":material/monitor_heart:",
    layout="centered",
)


def preprocess_input(values, bounds, scaler):
    x = np.array([values[f] for f in FEATURES], dtype=float)
    for i, f in enumerate(FEATURES):
        lo, hi = bounds[f]
        x[i] = np.clip(x[i], lo, hi)      # winsorizing, sama seperti saat training
    return scaler.transform(x.reshape(1, -1))


@st.cache_resource
def load_artifacts():
    """Muat ensemble (15 model), scaler, dan batas outlier (sekali saja)."""
    models = [tf.keras.models.load_model(p)
              for p in sorted(ENS_DIR.glob("model_*.keras"))]
    scaler = joblib.load(ART_DIR / "scaler.joblib")
    bounds = joblib.load(ART_DIR / "outlier_bounds.joblib")
    return models, scaler, bounds


@st.cache_resource
def load_baselines():
    """Model pembanding linear (baseline). None bila artifact belum dibuat."""
    lin_file = BASE_DIR / "linear_regression.joblib"
    log_file = BASE_DIR / "logistic_regression.joblib"
    if not (lin_file.exists() and log_file.exists()):
        return None
    return joblib.load(lin_file), joblib.load(log_file)


def fill_example(values):
    """Callback tombol contoh: isi ketiga input sekaligus."""
    st.session_state.update(values)


for _key, _value in DEFAULTS.items():
    st.session_state.setdefault(_key, _value)


def main():
    # ---------------------------- Judul ----------------------------
    st.caption("Project 3 · Data Sains · Backpropagation neural network")
    st.title("Deteksi stres kerja")
    st.markdown(
        "Klasifikasi kondisi kerja sebagai indikator stres dari **heart rate**, "
        "**RMSSD (HRV)**, dan **skin conductance level**."
    )
    st.caption("Ensemble 15 model BPNN · data uji 330 sampel · akurasi 71,8% · AUC 0,724")

    # --------------------------- Input -----------------------------
    with st.container(border=True):
        st.subheader("Data fisiologis")
        st.caption("Masukkan tiga parameter dari satu sesi pengukuran.")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("Heart rate (bpm)", min_value=40.0, max_value=180.0,
                            step=1.0, key="hr")
        with c2:
            st.number_input("RMSSD (detik)", min_value=0.005, max_value=0.500,
                            step=0.001, format="%.3f", key="rmssd")
        with c3:
            st.number_input("SCL (µS)", min_value=40.0, max_value=900.0,
                            step=1.0, key="scl")

        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("Isi cepat:")
            st.button("Contoh: tenang", icon=":material/spa:",
                      on_click=fill_example, args=(EXAMPLES["tenang"],))
            st.button("Contoh: stres", icon=":material/bolt:",
                      on_click=fill_example, args=(EXAMPLES["stres"],))

        predict = st.button("Analisis sekarang", type="primary",
                            icon=":material/arrow_forward:", width="stretch")

    # --------------------------- Hasil -----------------------------
    if predict:
        values = {"HR": st.session_state["hr"],
                  "RMSSD": st.session_state["rmssd"],
                  "SCL": st.session_state["scl"]}

        with st.spinner("Menjalankan 15 model BPNN…"):
            models, scaler, bounds = load_artifacts()
            X = preprocess_input(values, bounds, scaler)
            probs = np.array([m.predict(X, verbose=0).ravel()[0] for m in models])
            proba = float(probs.mean())

        is_stress = proba >= THRESHOLD
        pc = int(round(proba * 100))

        st.subheader("Hasil")
        left, right = st.columns(2)
        left.metric("Status", "Stres" if is_stress else "Tidak stres", border=True)
        right.metric("Probabilitas stres", f"{pc}%", border=True)

        st.progress(proba,
                    text=f"Rata-rata probabilitas dari {len(models)} model BPNN")

        if is_stress:
            st.badge("Terindikasi stres", icon=":material/priority_high:", color="red")
        else:
            st.badge("Tidak terindikasi stres", icon=":material/check:", color="green")

        st.caption(
            f"Input HR {values['HR']:g} bpm · RMSSD {values['RMSSD']:.3f} s · "
            f"SCL {values['SCL']:g} µS · ambang keputusan {THRESHOLD:.2f} "
            "(dipilih pada data validasi)."
        )

        # ---------- pembanding: model linear pada input yang sama ----------
        baselines = load_baselines()
        if baselines is not None:
            lin, logit = baselines
            p_lin = float(np.clip(lin.predict(X)[0], 0.0, 1.0))
            p_log = float(logit.predict_proba(X)[0, 1])

            def _verdict(p):
                return "Stres" if p >= THRESHOLD else "Tidak stres"

            st.space("medium")
            with st.container(border=True):
                st.markdown("**Bagaimana model linear melihat input ini?**")
                st.dataframe(
                    pd.DataFrame({
                        "Model": ["Linear regression", "Logistic regression",
                                  f"Ensemble BPNN ({len(models)} model)"],
                        "Probabilitas stres": [f"{p_lin * 100:.0f}%",
                                               f"{p_log * 100:.0f}%",
                                               f"{pc}%"],
                        "Keputusan": [_verdict(p_lin), _verdict(p_log),
                                      "Stres" if is_stress else "Tidak stres"],
                    }),
                    hide_index=True,
                    width="stretch",
                    alt="Perbandingan probabilitas stres dari regresi linear, "
                        "regresi logistik, dan ensemble BPNN untuk input saat ini",
                )
                st.caption(
                    "Model linear hanya bisa membuat batas keputusan lurus. "
                    "Pada data uji, AUC-nya 0,586 versus 0,724 milik ensemble BPNN — "
                    "selisih inilah yang menunjukkan pola nonlinier pada HR, RMSSD, dan SCL."
                )

    # ---------------------------- Info -----------------------------
    with st.expander("Metode & model", icon=":material/science:"):
        st.markdown("""
**Pipeline final**
- Label: **stres {T, I}** vs **tidak stres {N}** — fase relaksasi (R) dikeluarkan
  karena bukan kondisi kerja.
- Imputasi **KNN (k=5)** · winsorizing batas IQR · **StandardScaler** ·
  split 70/15/15 secara stratified.
- Model: **ensemble 15 BPNN** — rata-rata probabilitas 5 konfigurasi terbaik
  ({32-16-8, 48-24-12, 32-16, 24-12} × 3 seed), TensorFlow/Keras, optimizer
  Adam, loss binary crossentropy.

**Kinerja data uji (330 sampel)**
| Metrik | Nilai |
|---|---|
| Akurasi | 71,8% |
| F1-score (stres) | 79,0% |
| ROC-AUC | 0,724 |
| Recall stres | 87,1% |

**Model pembanding (bukan model utama)**
- Regresi linear & regresi logistik dilatih pada data dan pipeline yang sama,
  tetapi hanya sebagai **baseline** untuk membuktikan perlunya hidden layer.
- Kinerja uji: akurasi 63% · AUC 0,586 (jauh di bawah ensemble BPNN).
- Nilainya ditampilkan di panel pembanding setelah Anda menekan "Analisis sekarang".

Sumber angka: `reports/metrics/ensemble_final_metrics.json`,
`reports/metrics/baseline_linear_metrics.json`.

**Dataset:** SWELL-KW Physiology Features (Koldijk et al., 2014, ICMI) —
http://cs.ru.nl/~skoldijk/SWELL-KW/Dataset.html
        """)

    with st.expander("Referensi fitur", icon=":material/menu_book:"):
        st.markdown("""
- **HR & SCL sebagai indikator stres:** Healey & Picard (2005), *IEEE Transactions
  on Intelligent Transportation Systems*.
- **RMSSD (HRV) & stres:** Shaffer & Ginsberg (2017), *Frontiers in Public Health*.
- **SCL & aktivitas elektrodermal:** Boucsein (2012), *Electrodermal Activity*, Springer.
- **Dataset & desain eksperimen:** Koldijk et al. (2014), ICMI 2014.
        """)

    st.caption("Aplikasi untuk tujuan edukasi dan penelitian, bukan alat diagnosis medis.")


if __name__ == "__main__":
    main()
