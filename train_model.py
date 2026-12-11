
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ==========================================
# 1. KONFIGURASI
# ==========================================

DATA_PATH = "dataset_mahasiswa_200_tanpa_nim.csv"
MODEL_PATH = "model_kelulusan.pkl"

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

TARGET = "tahun_kelulusan"


# ==========================================
# 2. FUNGSI UTAMA
# ==========================================

def main():

    print("Memuat dataset...")

    data = pd.read_csv(DATA_PATH)

    # Memeriksa kolom
    required_columns = FEATURES + [TARGET]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom tidak ditemukan: {missing}"
        )

    X = data[FEATURES]
    y = data[TARGET]

    # ======================================
    # 3. PEMBAGIAN DATA
    # ======================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ======================================
    # 4. MEMBUAT MODEL RANDOM FOREST
    # ======================================

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            )
        )
    ])

    # ======================================
    # 5. TRAINING MODEL
    # ======================================

    print("Melatih model...")

    model.fit(X_train, y_train)

    # ======================================
    # 6. PREDIKSI DATA UJI
    # ======================================

    predictions = model.predict(X_test)

    # ======================================
    # 7. EVALUASI MODEL
    # ======================================

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )

    # ======================================
    # 8. MENYIMPAN MODEL
    # ======================================

    bundle = {
        "model": model,
        "features": FEATURES,
        "target": TARGET,
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "classes": model.classes_.tolist(),
        "dataset_rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test))
    }

    joblib.dump(bundle, MODEL_PATH)

    # ======================================
    # 9. MENAMPILKAN HASIL
    # ======================================

    print("\n=== HASIL PELATIHAN MODEL ===")

    print(f"Jumlah data: {len(data)}")
    print(f"Data latih: {len(X_train)}")
    print(f"Data uji: {len(X_test)}")

    print(f"Akurasi: {accuracy:.3f}")

    print("\n=== CLASSIFICATION REPORT ===")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\n=== CONFUSION MATRIX ===")

    print(matrix)

    print(f"\nModel disimpan ke: {MODEL_PATH}")


if __name__ == "__main__":
    main()
