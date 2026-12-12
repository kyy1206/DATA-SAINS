from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "trained" / "best_bpnn_model.pkl"
ARTIFACTS_PATH = PROJECT_ROOT / "models" / "artifacts"
FEATURES = ["HR", "RMSSD", "SCL"]


@st.cache_resource
def load_artifacts():
    return (
        joblib.load(MODEL_PATH),
        joblib.load(ARTIFACTS_PATH / "imputer.pkl"),
        joblib.load(ARTIFACTS_PATH / "scaler.pkl"),
        joblib.load(ARTIFACTS_PATH / "label_encoder.pkl"),
    )


model, imputer, scaler, encoder = load_artifacts()

st.set_page_config(page_title="Prediksi Tingkat Stres", layout="wide")
st.title("Klasifikasi Tingkat Stres Manusia")
st.write(
    "Aplikasi sederhana menggunakan BPNN dengan fitur HR, RMSSD, dan SCL."
)

st.subheader("Masukkan fitur fisiologis")
hr = st.number_input("HR (detak jantung)", min_value=0.0, value=75.0)
rmssd = st.number_input("RMSSD", min_value=0.0, value=0.05)
scl = st.number_input("SCL", min_value=0.0, value=120.0)

if st.button("Prediksi", type="primary"):
    raw = pd.DataFrame([[hr, rmssd, scl]], columns=FEATURES)
    imputed = imputer.transform(raw)
    scaled = scaler.transform(imputed)

    prediction = model.predict(scaled)[0]
    label = encoder.inverse_transform([prediction])[0]
    probabilities = model.predict_proba(scaled)[0]

    st.success(f"Hasil klasifikasi: **{label}**")
    st.warning(
        "Makna label I, N, R, dan T belum dikonfirmasi dari sumber/codebook dataset."
    )

    probability_table = pd.DataFrame({
        "Kelas": encoder.classes_,
        "Probabilitas": probabilities,
    }).sort_values("Probabilitas", ascending=False)
    st.dataframe(probability_table, hide_index=True)

st.divider()
st.caption(
    "Model: Model 5 | Arsitektur: 3 → 32 → 16 → 8 → 4 | "
    "Optimizer: Adam | Aktivasi hidden: ReLU"
)
