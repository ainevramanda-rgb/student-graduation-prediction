
import streamlit as st
import pandas as pd
import joblib
import time
from pathlib import Path

# ==================================================
# 1. KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="Student Graduation Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_kelulusan.pkl"
DATA_PATH = BASE_DIR / "dataset_mahasiswa_200_tanpa_nim.csv"

FEATURES = [
    "ips_semester_1",
    "ips_semester_2",
    "ips_semester_3",
    "ips_semester_4",
    "kehadiran_semester_1",
    "kehadiran_semester_2",
    "kehadiran_semester_3",
    "kehadiran_semester_4"
]

IPS_COLUMNS = FEATURES[:4]
ATTENDANCE_COLUMNS = FEATURES[4:]
REQUIRED_COLUMNS = FEATURES + ["tahun_kelulusan"]


# ==================================================
# 2. DESAIN CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

[data-testid="stSidebar"] {
    background-color: #102542;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

h1, h2, h3 {
    color: #163a63;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

.stButton > button {
    background-color: #1769aa;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #0d4778;
    color: white;
}

.stFormSubmitButton > button {
    background-color: #1769aa;
    color: white;
    border-radius: 8px;
    font-weight: bold;
}

.custom-header {
    background: linear-gradient(120deg, #102542, #1769aa);
    padding: 28px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}

.custom-header h1 {
    color: white;
}

.custom-header p {
    color: #e5efff;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 20px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. MEMUAT MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "File model_kelulusan.pkl tidak ditemukan."
        )

    return joblib.load(MODEL_PATH)


# ==================================================
# 4. MEMUAT DATASET
# ==================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "File dataset_mahasiswa_200_tanpa_nim.csv "
            "tidak ditemukan."
        )

    return pd.read_csv(DATA_PATH)


# ==================================================
# 5. MEMUAT MODEL DAN DATASET
# ==================================================

try:

    bundle = load_model()
    data = load_dataset()

    if isinstance(bundle, dict):

        model = bundle.get("model")

        if model is None:
            raise ValueError(
                "Model tidak ditemukan dalam file bundle."
            )

        metadata = bundle

    else:

        model = bundle
        metadata = {}

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Kolom dataset tidak ditemukan: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Dataset kosong.")

    # Memastikan kolom dataset berbentuk angka
    for col in REQUIRED_COLUMNS:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    if data[REQUIRED_COLUMNS].isnull().any().any():

        raise ValueError(
            "Dataset memiliki data kosong atau bukan angka."
        )

except Exception as error:

    st.error("Gagal memuat aplikasi.")

    st.exception(error)

    st.stop()


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        "<h2 style='text-align:center;'>🎓 Student Prediction</h2>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### MENU NAVIGASI")

    menu = st.radio(
        "Pilih halaman:",
        [
            "🏠 Beranda",
            "🔍 Prediksi",
            "📊 Analisis Data",
            "ℹ️ Tentang Model"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    ### Informasi

    Aplikasi ini digunakan untuk
    memprediksi tahun kelulusan
    mahasiswa menggunakan
    Machine Learning.

    Data yang digunakan berupa
    nilai IPS dan kehadiran
    semester 1 sampai 4.
    """)

    st.markdown("---")

    st.caption("Student Graduation Prediction")
    st.caption("Python | Streamlit | Scikit-learn")
    st.caption("Versi Aplikasi 1.0")


# ==================================================
# 7. HEADER
# ==================================================

st.markdown("""
<div class="custom-header">
    <h1>🎓 Student Graduation Prediction</h1>
    <p>
        Sistem Prediksi Tahun Kelulusan Mahasiswa
        Menggunakan Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 8. HALAMAN BERANDA
# ==================================================

if menu == "🏠 Beranda":

    st.header("Dashboard Utama")

    st.write(
        "Selamat datang di sistem prediksi "
        "tahun kelulusan mahasiswa."
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "👨‍🎓 Jumlah Mahasiswa",
            len(data)
        )

    with col2:
        st.metric(
            "📚 Jumlah Fitur",
            len(FEATURES)
        )

    with col3:
        st.metric(
            "🎓 Kategori Kelulusan",
            data["tahun_kelulusan"].nunique()
        )

    st.markdown("---")

    st.subheader("📋 Gambaran Dataset")

    st.dataframe(
        data.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.header("📊 Visualisasi Data Mahasiswa")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Distribusi Tahun Kelulusan")

        distribusi = (
            data["tahun_kelulusan"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(distribusi)

    with col2:

        st.subheader("Rata-rata IPS")

        rata_ips = data[IPS_COLUMNS].mean()

        rata_ips.index = [
            "Semester 1",
            "Semester 2",
            "Semester 3",
            "Semester 4"
        ]

        st.bar_chart(rata_ips)

    st.subheader("Rata-rata Kehadiran")

    rata_hadir = data[ATTENDANCE_COLUMNS].mean()

    rata_hadir.index = [
        "Semester 1",
        "Semester 2",
        "Semester 3",
        "Semester 4"
    ]

    st.bar_chart(rata_hadir)

    st.info(
        "Dataset merupakan data contoh "
        "untuk keperluan pembelajaran."
    )


# ==================================================
# 9. HALAMAN PREDIKSI
# ==================================================

elif menu == "🔍 Prediksi":

    st.header("🔍 Prediksi Tahun Kelulusan")

    st.write(
        "Masukkan nilai IPS dan kehadiran "
        "mahasiswa untuk memperoleh hasil prediksi."
    )

    st.markdown("---")

    with st.form("form_prediksi"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("📚 Data IPS")

            ips1 = st.number_input(
                "IPS Semester 1",
                min_value=0.0,
                max_value=4.0,
                value=3.0,
                step=0.01
            )

            ips2 = st.number_input(
                "IPS Semester 2",
                min_value=0.0,
                max_value=4.0,
                value=3.0,
                step=0.01
            )

            ips3 = st.number_input(
                "IPS Semester 3",
                min_value=0.0,
                max_value=4.0,
                value=3.0,
                step=0.01
            )

            ips4 = st.number_input(
                "IPS Semester 4",
                min_value=0.0,
                max_value=4.0,
                value=3.0,
                step=0.01
            )

        with col2:

            st.subheader("📅 Data Kehadiran")

            hadir1 = st.slider(
                "Kehadiran Semester 1 (%)",
                0, 100, 85
            )

            hadir2 = st.slider(
                "Kehadiran Semester 2 (%)",
                0, 100, 85
            )

            hadir3 = st.slider(
                "Kehadiran Semester 3 (%)",
                0, 100, 85
            )

            hadir4 = st.slider(
                "Kehadiran Semester 4 (%)",
                0, 100, 85
            )

        submit = st.form_submit_button(
            "🔍 Proses Prediksi",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame(
            [[
                ips1, ips2, ips3, ips4,
                hadir1, hadir2, hadir3, hadir4
            ]],
            columns=FEATURES
        )

        try:

            with st.spinner(
                "Sedang memproses prediksi..."
            ):

                start = time.perf_counter()

                hasil = model.predict(input_data)[0]

                elapsed = (
                    time.perf_counter() - start
                )

                probabilitas = None

                if hasattr(model, "predict_proba"):

                    probabilitas = model.predict_proba(
                        input_data
                    )[0]

            st.markdown("---")

            st.subheader("📌 Hasil Prediksi")

            st.success(
                f"Prediksi Tahun Kelulusan: {hasil}"
            )

            col1, col2 = st.columns(2)

            confidence = None

            with col1:

                if probabilitas is not None:

                    confidence = (
                        max(probabilitas) * 100
                    )

                    st.metric(
                        "Skor Keyakinan Model",
                        f"{confidence:.2f}%"
                    )

                else:

                    st.metric(
                        "Skor Keyakinan Model",
                        "Tidak tersedia"
                    )

            with col2:

                st.metric(
                    "Waktu Proses",
                    f"{elapsed:.4f} detik"
                )

            if probabilitas is not None:

                classes = getattr(
                    model,
                    "classes_",
                    metadata.get("classes", [])
                )

                st.caption(
                    "Probabilitas merupakan keluaran model, "
                    "bukan jaminan kebenaran prediksi."
                )

                st.subheader(
                    "📊 Probabilitas Prediksi"
                )

                hasil_prob = pd.DataFrame({
                    "Tahun Kelulusan": [
                        str(tahun) for tahun in classes
                    ],
                    "Probabilitas (%)": [
                        float(p) * 100
                        for p in probabilitas
                    ]
                })

                hasil_prob = hasil_prob.set_index(
                    "Tahun Kelulusan"
                )

                st.bar_chart(hasil_prob)

                st.dataframe(
                    hasil_prob,
                    use_container_width=True
                )

            # Menyimpan riwayat prediksi

            if "history" not in st.session_state:

                st.session_state.history = []

            st.session_state.history.append({

                "Prediksi Tahun": str(hasil),

                "IPS Semester 1": ips1,
                "IPS Semester 2": ips2,
                "IPS Semester 3": ips3,
                "IPS Semester 4": ips4,

                "Kehadiran Semester 1": hadir1,
                "Kehadiran Semester 2": hadir2,
                "Kehadiran Semester 3": hadir3,
                "Kehadiran Semester 4": hadir4,

                "Keyakinan (%)": (
                    round(confidence, 2)
                    if confidence is not None
                    else "Tidak tersedia"
                ),

                "Waktu (detik)": round(elapsed, 4)

            })

        except Exception as error:

            st.error(
                f"Prediksi gagal diproses: {error}"
            )

    # Riwayat prediksi

    if st.session_state.get("history"):

        st.markdown("---")

        st.subheader("📋 Riwayat Prediksi")

        st.dataframe(
            pd.DataFrame(st.session_state.history),
            use_container_width=True,
            hide_index=True
        )

        if st.button("🗑️ Hapus Riwayat"):

            st.session_state.history = []

            st.rerun()


# ==================================================
# 10. HALAMAN ANALISIS DATA
# ==================================================

elif menu == "📊 Analisis Data":

    st.header("📊 Analisis Data Mahasiswa")

    st.write(
        "Halaman ini menampilkan ringkasan statistik "
        "data akademik mahasiswa."
    )

    st.markdown("---")

    st.subheader("📚 Statistik IPS")

    st.dataframe(
        data[IPS_COLUMNS].describe(),
        use_container_width=True
    )

    st.subheader("📅 Statistik Kehadiran")

    st.dataframe(
        data[ATTENDANCE_COLUMNS].describe(),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("🎓 Distribusi Tahun Kelulusan")

    distribusi = (
        data["tahun_kelulusan"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(distribusi)

    st.markdown("---")

    st.subheader("📥 Download Dataset Utama")

    csv = data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Dataset CSV",
        data=csv,
        file_name="dataset_mahasiswa.csv",
        mime="text/csv"
    )

    # Upload dataset

    st.markdown("---")

    st.header("📂 Upload Dataset Mahasiswa")

    st.write(
        "Unggah dataset mahasiswa dalam format CSV."
    )

    uploaded_file = st.file_uploader(
        "Pilih file dataset CSV",
        type=["csv"],
        key="upload_dataset"
    )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(
                uploaded_file
            )

            missing_columns = [
                col for col in REQUIRED_COLUMNS
                if col not in uploaded_data.columns
            ]

            if uploaded_data.empty:

                st.warning(
                    "Dataset masih kosong."
                )

            elif missing_columns:

                st.error(
                    "Kolom tidak ditemukan: "
                    + ", ".join(missing_columns)
                )

            else:

                for col in REQUIRED_COLUMNS:

                    uploaded_data[col] = pd.to_numeric(
                        uploaded_data[col],
                        errors="coerce"
                    )

                if uploaded_data[REQUIRED_COLUMNS].isnull().any().any():

                    st.error(
                        "Dataset mengandung nilai kosong "
                        "atau data yang bukan angka."
                    )

                elif (
                    (uploaded_data[IPS_COLUMNS] < 0).any().any()
                    or
                    (uploaded_data[IPS_COLUMNS] > 4).any().any()
                ):

                    st.error(
                        "Nilai IPS harus antara 0 sampai 4."
                    )

                elif (
                    (uploaded_data[ATTENDANCE_COLUMNS] < 0).any().any()
                    or
                    (uploaded_data[ATTENDANCE_COLUMNS] > 100).any().any()
                ):

                    st.error(
                        "Kehadiran harus antara 0 sampai 100."
                    )

                else:

                    st.success(
                        "Dataset berhasil diunggah!"
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Jumlah Data",
                            len(uploaded_data)
                        )

                    with col2:

                        st.metric(
                            "Jumlah Fitur",
                            len(FEATURES)
                        )

                    with col3:

                        st.metric(
                            "Kategori Kelulusan",
                            uploaded_data[
                                "tahun_kelulusan"
                            ].nunique()
                        )

                    st.markdown("---")

                    st.subheader("📋 Preview Dataset")

                    st.dataframe(
                        uploaded_data.head(20),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("---")

                    st.subheader(
                        "📊 Visualisasi Dataset Upload"
                    )

                    col1, col2 = st.columns(2)

                    with col1:

                        st.write(
                            "Distribusi Tahun Kelulusan"
                        )

                        st.bar_chart(
                            uploaded_data[
                                "tahun_kelulusan"
                            ].value_counts().sort_index()
                        )

                    with col2:

                        st.write("Rata-rata IPS")

                        rata_ips_upload = (
                            uploaded_data[IPS_COLUMNS].mean()
                        )

                        rata_ips_upload.index = [
                            "Semester 1",
                            "Semester 2",
                            "Semester 3",
                            "Semester 4"
                        ]

                        st.bar_chart(rata_ips_upload)

                    st.subheader(
                        "Rata-rata Kehadiran"
                    )

                    rata_hadir_upload = (
                        uploaded_data[ATTENDANCE_COLUMNS].mean()
                    )

                    rata_hadir_upload.index = [
                        "Semester 1",
                        "Semester 2",
                        "Semester 3",
                        "Semester 4"
                    ]

                    st.bar_chart(rata_hadir_upload)

                    st.markdown("---")

                    st.subheader(
                        "📥 Download Dataset Upload"
                    )

                    csv_upload = uploaded_data.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Dataset Hasil Upload",
                        data=csv_upload,
                        file_name="dataset_hasil_upload.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(
                f"Gagal membaca dataset: {error}"
            )


# ==================================================
# 11. HALAMAN TENTANG MODEL
# ==================================================

elif menu == "ℹ️ Tentang Model":

    st.header(
        "ℹ️ Informasi Model Machine Learning"
    )

    st.write(
        "Aplikasi menggunakan algoritma Random Forest "
        "Classifier untuk memprediksi tahun kelulusan."
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Algoritma",
            "Random Forest"
        )

    with col2:

        st.metric(
            "Data Training",
            metadata.get("train_rows", 0)
        )

    with col3:

        st.metric(
            "Data Testing",
            metadata.get("test_rows", 0)
        )

    st.markdown("---")

    st.subheader("📊 Hasil Evaluasi Model")

    accuracy = metadata.get("accuracy", 0)

    st.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.progress(
        max(0.0, min(1.0, float(accuracy)))
    )

    st.caption(
        "Akurasi menunjukkan persentase prediksi "
        "yang benar pada data pengujian."
    )

    # Classification report

    report = metadata.get(
        "classification_report",
        {}
    )

    if report:

        st.subheader("📋 Classification Report")

        report_df = pd.DataFrame(report).T

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

        class_names = [
            str(c)
            for c in metadata.get("classes", [])
        ]

        valid_classes = [
            c for c in class_names
            if c in report_df.index
        ]

        metric_columns = [
            "precision",
            "recall",
            "f1-score"
        ]

        if (
            valid_classes
            and all(
                col in report_df.columns
                for col in metric_columns
            )
        ):

            class_metrics = report_df.loc[
                valid_classes,
                metric_columns
            ]

            st.subheader(
                "📈 Visualisasi Evaluasi"
            )

            st.bar_chart(class_metrics)

    # Confusion matrix

    matrix = metadata.get("confusion_matrix")

    if matrix is not None:

        st.markdown("---")

        st.subheader("Confusion Matrix")

        classes = metadata.get(
            "classes",
            []
        )

        if len(classes) == len(matrix):

            cm = pd.DataFrame(
                matrix,
                index=[
                    f"Aktual {c}" for c in classes
                ],
                columns=[
                    f"Prediksi {c}" for c in classes
                ]
            )

            st.dataframe(
                cm,
                use_container_width=True
            )

            st.caption(
                "Baris menunjukkan kelas sebenarnya, "
                "sedangkan kolom menunjukkan hasil prediksi."
            )

    st.markdown("---")

    st.subheader("📚 Fitur yang Digunakan")

    for fitur in FEATURES:

        st.write(f"✓ {fitur}")

    st.markdown("---")

    st.subheader("⚙️ Cara Kerja Sistem")

    st.write("""
    1. Pengguna memasukkan nilai IPS semester 1–4.
    2. Pengguna memasukkan persentase kehadiran.
    3. Sistem menerima data yang dimasukkan.
    4. Model Random Forest memproses data.
    5. Sistem menghasilkan prediksi tahun kelulusan.
    6. Hasil prediksi ditampilkan kepada pengguna.
    """)

    st.warning(
        "Akurasi model saat ini masih 25%. "
        "Dataset merupakan data contoh untuk pembelajaran. "
        "Model belum layak digunakan sebagai dasar "
        "keputusan kelulusan nyata."
    )


# ==================================================
# 12. FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <b>Student Graduation Prediction</b><br>
    Developed with Python, Streamlit,
    Pandas and Scikit-learn<br>
    © 2026 Student Graduation Prediction
</div>
""", unsafe_allow_html=True)
