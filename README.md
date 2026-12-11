# Student Graduation Prediction

Prototipe pembelajaran untuk memprediksi kategori tahun kelulusan dari data IPS dan kehadiran semester 1–4.

## Catatan penting
Dataset yang disertakan adalah data contoh/sintetis. Hasil model hanya untuk demonstrasi pembelajaran, bukan keputusan akademik nyata.

## Menjalankan secara lokal

1. Pastikan Python sudah terpasang.
2. Buka folder proyek di VS Code.
3. Buat virtual environment (opsional tetapi disarankan):
   `python -m venv .venv`
4. Aktifkan environment:
   - Windows PowerShell: `.venv\Scripts\Activate.ps1`
5. Instal library:
   `pip install -r requirements.txt`
6. Latih model:
   `python train_model.py`
7. Jalankan aplikasi:
   `streamlit run app.py`

## Deployment
Unggah seluruh file proyek ke repositori GitHub. Pada Streamlit Community Cloud, pilih repositori tersebut dan tetapkan `app.py` sebagai Main file path.
