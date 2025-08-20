import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt # Import matplotlib
import seaborn as sns # Import seaborn

# Load model dan fitur
@st.cache_data
def load_model():
    model = joblib.load("dropout_rf_model.pkl")
    features = joblib.load("dropout_features.pkl")
    return model, features

model, feature_names = load_model()

# Konfigurasi halaman
st.set_page_config(page_title="Prediksi Dropout Mahasiswa", layout="centered")

st.title("🎓 Sistem Prediksi Risiko Dropout Mahasiswa")
st.markdown("""
Aplikasi ini membantu memprediksi apakah seorang mahasiswa berisiko mengalami **Dropout (DO)** atau memiliki **peluang Lulus** berdasarkan data akademik dan non-akademik.
""")

# Fungsi konversi dari teks ke angka (sesuai pelatihan model)
def encode_input(user_input):
    mappings = {
        "Gender": {"Laki-laki": 0, "Perempuan": 1},
        "Daytime/evening attendance": {"Pagi": 1, "Sore/Malam": 0},
        "Scholarship holder": {"Ya": 1, "Tidak": 0},
        "International": {"Ya": 1, "Tidak": 0},
        "Displaced": {"Ya": 1, "Tidak": 0},
        "Debtor": {"Ya": 1, "Tidak": 0},
        "Tuition fees up to date": {"Ya": 1, "Tidak": 0},
        # Tambahkan mapping lain jika ada fitur kategorikal lain yang Anda gunakan
        "Course": {
            "Biofuel Production Technologies": 0,
            "Animation and Multimedia Design": 1,
            "Social Service": 2,
            "Agronomy": 3,
            "Communication Design": 4,
            "Veterinary Nursing": 5,
            "Informatics Engineering": 6,
            "Equinculture": 7,
            "Management": 8,
            "Tourism": 9,
            "Nursing": 10,
            "Oral Hygiene": 11,
            "Advertising and Marketing": 12,
            "Journalism and Communication": 13,
            "Basic Education": 14,
            "Management (post-labor system)": 15,
            "Road Traffic and Safety": 16,
            "Design": 17,
            "Technologies of Production of Coffee": 18,
            "Product Ecology": 19,
            "Sport and Physical Education": 20,
            "Tourism Business Management": 21,
            "Management of Organizations": 22,
            "Digital Games Development": 23,
            "Restaurant Business": 24,
            "Social Work": 25,
            "Arts and Trades": 26,
            "Management of Leisure and Business": 27
        }
    }

    for key, value_map in mappings.items():
        if key in user_input and user_input[key] in value_map:
            user_input[key] = value_map[user_input[key]]
    return user_input

# ======================
# Input Fitur
# ======================
st.header("📝 Masukkan Data Mahasiswa")

# Mengatur tata letak input menjadi dua kolom
col1, col2 = st.columns(2)

with col1:
    user_input = {}
    user_input["Gender"] = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
    user_input["Age at enrollment"] = st.number_input("Usia Saat Pendaftaran", min_value=17, max_value=90, value=20)
    user_input["Scholarship holder"] = st.selectbox("Penerima Beasiswa", ["Ya", "Tidak"])
    user_input["International"] = st.selectbox("Mahasiswa Internasional", ["Ya", "Tidak"])
    user_input["Displaced"] = st.selectbox("Mengungsi (Terdampak Bencana/Konflik)", ["Ya", "Tidak"])
    user_input["Debtor"] = st.selectbox("Memiliki Tunggakan Biaya", ["Ya", "Tidak"])
    user_input["Tuition fees up to date"] = st.selectbox("Pembayaran SPP Lancar", ["Ya", "Tidak"])
    user_input["Daytime/evening attendance"] = st.selectbox("Waktu Kuliah", ["Pagi", "Sore/Malam"])
    user_input["Previous qualification (grade)"] = st.number_input("Nilai Kualifikasi Sebelumnya (SMA/SMK/D3)", min_value=0.0, max_value=200.0, value=150.0)
    user_input["Nacionality"] = st.number_input("Kode Nasionalitas", min_value=1, value=1) # Asumsi ini sudah numerik
    user_input["Admission grade"] = st.number_input("Nilai Ujian Masuk", min_value=0.0, max_value=200.0, value=130.0)
    user_input["Curricular units 1st sem (credited)"] = st.number_input("1st Semester - Kredit yang Diakui", step=1.0)
    user_input["Curricular units 1st sem (enrolled)"] = st.number_input("1st Semester - Kredit yang Diambil", step=1.0)
    user_input["Curricular units 1st sem (evaluations)"] = st.number_input("1st Semester - Jumlah Evaluasi", step=1.0)
    user_input["Curricular units 1st sem (approved)"] = st.number_input("1st Semester - Kredit yang Lulus", step=1.0)
    user_input["Curricular units 1st sem (grade)"] = st.number_input("1st Semester - Rata-rata Nilai")

with col2:
    input_data = user_input # Gunakan user_input yang sudah ada
    input_data["Curricular units 2nd sem (credited)"] = st.number_input("2nd Semester - Kredit yang Diakui", step=1.0)
    input_data["Curricular units 2nd sem (enrolled)"] = st.number_input("2nd Semester - Kredit yang Diambil", step=1.0)
    input_data["Curricular units 2nd sem (evaluations)"] = st.number_input("2nd Semester - Jumlah Evaluasi", step=1.0)
    input_data["Curricular units 2nd sem (approved)"] = st.number_input("2nd Semester - Lulus", step=1.0)
    input_data["Curricular units 2nd sem (grade)"] = st.number_input("2nd Semester - Rata-rata Nilai")
    input_data["Unemployment rate"] = st.number_input("Tingkat Pengangguran (%)")
    input_data["Inflation rate"] = st.number_input("Tingkat Inflasi (%)")
    input_data["GDP"] = st.number_input("Pertumbuhan GDP")
    input_data["Course"] = st.selectbox("Program Studi", [
        "Biofuel Production Technologies", "Animation and Multimedia Design",
        "Social Service", "Agronomy", "Communication Design",
        "Veterinary Nursing", "Informatics Engineering", "Equinculture",
        "Management", "Tourism", "Nursing", "Oral Hygiene",
        "Advertising and Marketing", "Journalism and Communication",
        "Basic Education", "Management (post-labor system)",
        "Road Traffic and Safety", "Design", "Technologies of Production of Coffee",
        "Product Ecology", "Sport and Physical Education", "Tourism Business Management",
        "Management of Organizations", "Digital Games Development",
        "Restaurant Business", "Social Work", "Arts and Trades",
        "Management of Leisure and Business"
    ])
    # Tambahkan fitur lainnya yang mungkin ada di model Anda tetapi tidak di snippet asli app.py
    # Pastikan semua fitur yang digunakan dalam `feature_names` ada di `input_data` atau diatur defaultnya.
    # Contoh:
    # input_data["Mother's qualification"] = st.number_input("Kualifikasi Ibu", value=1)
    # input_data["Father's qualification"] = st.number_input("Kualifikasi Ayah", value=1)
    # ...dan fitur lainnya jika ada


# ======================
# Prediksi
# ======================
st.markdown("---")
if st.button("🔍 Prediksi Sekarang"):
    # Encode dulu input teks ke angka
    input_encoded = encode_input(input_data.copy())

    # Tambahkan nilai default untuk fitur lain yang tidak ditampilkan atau tidak diisi
    # Pastikan semua fitur yang diharapkan oleh model ada di df_input
    all_features = dict.fromkeys(feature_names, 0)
    all_features.update(input_encoded)

    df_input = pd.DataFrame([all_features])

    # Pastikan urutan kolom sesuai dengan feature_names dari model yang diload
    df_input = df_input[feature_names]

    # Prediksi
    prediction = model.predict(df_input)[0]
    proba = model.predict_proba(df_input)[0]

    # Tampilkan hasil
    st.header("📊 Hasil Prediksi")
    if prediction == 1:
        st.error(f"💀 Mahasiswa diprediksi **BERISIKO DROP OUT** dengan probabilitas: **{proba[1]*100:.2f}%**")
        st.progress(int(proba[1] * 100))
    else:
        st.success(f"🎉 Mahasiswa diprediksi **LULUS** dengan probabilitas: **{proba[0]*100:.2f}%**")
        st.progress(int(proba[0] * 100))


# ======================
# Visualisasi SHAP dan Kinerja Model
# ======================
st.markdown("---")
st.header("📈 Analisis Model dan Kinerja")

st.subheader("📊 Kinerja Model Random Forest")
try:
    st.image("model_performance.png", caption="Grafik Kinerja Model Random Forest", use_column_width=True)
except FileNotFoundError:
    st.warning("File 'model_performance.png' tidak ditemukan. Pastikan Anda telah menjalankan `train_model_dropout.py` untuk menghasilkannya.")

st.subheader("💡 Penjelasan Prediksi dengan SHAP Values")
st.markdown("""
Grafik SHAP di bawah menunjukkan fitur-fitur mana yang paling berpengaruh dalam prediksi model.
* **SHAP Summary Bar Plot**: Menunjukkan rata-rata magnitudo pengaruh setiap fitur terhadap output model. Fitur di bagian atas adalah yang paling penting.
* **SHAP Summary Dots Plot**: Setiap titik mewakili satu observasi. Warna menunjukkan nilai fitur (merah tinggi, biru rendah), dan posisi horizontal menunjukkan pengaruh fitur terhadap prediksi (ke kanan = meningkatkan probabilitas dropout, ke kiri = menurunkan probabilitas dropout).
""")

try:
    st.image("shap_summary_barplot.png", caption="SHAP Feature Importance (Bar Plot)", use_column_width=True)
except FileNotFoundError:
    st.warning("File 'shap_summary_barplot.png' tidak ditemukan. Pastikan Anda telah menjalankan `train_model_dropout.py` untuk menghasilkannya.")

try:
    st.image("shap_summary_dots.png", caption="SHAP Summary Plot (Dots)", use_column_width=True)
except FileNotFoundError:
    st.warning("File 'shap_summary_dots.png' tidak ditemukan. Pastikan Anda telah menjalankan `train_model_dropout.py` untuk menghasilkannya.")

st.markdown("---")
st.info("Aplikasi ini dibuat untuk tujuan edukasi dan demonstrasi. Keputusan akhir tetap ada pada pihak yang berwenang.")