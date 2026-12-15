from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "trained" / "best_bpnn_model.pkl"
ARTIFACTS_PATH = PROJECT_ROOT / "models" / "artifacts"
OUTLIER_BOUNDS_PATH = ARTIFACTS_PATH / "outlier_bounds.pkl"
FEATURES = ["HR", "RMSSD", "SCL"]


@st.cache_resource(max_entries=1)
def load_artifacts():
    required_paths = [
        MODEL_PATH,
        ARTIFACTS_PATH / "imputer.pkl",
        ARTIFACTS_PATH / "scaler.pkl",
        ARTIFACTS_PATH / "label_encoder.pkl",
        OUTLIER_BOUNDS_PATH,
    ]
    missing_paths = [path for path in required_paths if not path.exists()]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Artefak aplikasi tidak ditemukan: {missing}")

    return (
        joblib.load(MODEL_PATH),
        joblib.load(ARTIFACTS_PATH / "imputer.pkl"),
        joblib.load(ARTIFACTS_PATH / "scaler.pkl"),
        joblib.load(ARTIFACTS_PATH / "label_encoder.pkl"),
        joblib.load(OUTLIER_BOUNDS_PATH),
    )


st.set_page_config(page_title="Prediksi Tingkat Stres", layout="wide")
model, imputer, scaler, encoder, outlier_bounds = load_artifacts()

st.title("Klasifikasi Tingkat Stres Manusia")
st.write(
    "Aplikasi sederhana menggunakan BPNN dengan fitur HR, RMSSD, dan SCL."
)

with st.form("prediction_form"):
    st.subheader("Masukkan fitur fisiologis")
    hr = st.number_input(
        "HR (detak jantung)",
        min_value=0.0,
        value=75.0,
        step=1.0,
    )
    rmssd = st.number_input(
        "RMSSD",
        min_value=0.0,
        value=0.05,
        step=0.001,
        format="%.3f",
    )
    scl = st.number_input(
        "SCL",
        min_value=0.0,
        value=120.0,
        step=1.0,
    )
    submitted = st.form_submit_button("Prediksi", type="primary")

if submitted:
    raw = pd.DataFrame([[hr, rmssd, scl]], columns=FEATURES)
    imputed = imputer.transform(raw)
    clipped = pd.DataFrame(imputed, columns=FEATURES).clip(
        lower=outlier_bounds["lower"],
        upper=outlier_bounds["upper"],
        axis=1,
    )
    scaled = pd.DataFrame(
        scaler.transform(clipped),
        columns=FEATURES,
    )

    probabilities = model.predict_proba(scaled)[0]
    prediction = probabilities.argmax()
    label = encoder.inverse_transform([prediction])[0]

    st.success(f"Hasil klasifikasi: **{label}**")
    st.warning(
        "Makna label I, N, R, dan T belum dikonfirmasi dari sumber/codebook dataset."
    )

    probability_table = pd.DataFrame(
        {
            "Kelas": encoder.classes_,
            "Probabilitas": probabilities,
        }
    ).sort_values("Probabilitas", ascending=False)
    probability_table["Probabilitas"] = probability_table[
        "Probabilitas"
    ].map(lambda value: f"{value:.2%}")
    st.dataframe(
        probability_table,
        hide_index=True,
        alt="Probabilitas prediksi untuk setiap kelas",
    )

st.divider()
st.caption(
    "Model: Model 2 | Arsitektur: 3 → 16 → 8 → 4 | "
    "Optimizer: Adam | Aktivasi hidden: ReLU"
)
