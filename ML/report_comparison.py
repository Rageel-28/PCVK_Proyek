"""Membandingkan algoritma klasifikasi pada fitur TF-IDF yang identik.

Dipakai untuk menjawab poin revisi "coba SVM RBF dan bandingkan dengan
percobaan lain, terutama SVM Linear". Seluruh model memakai split, aturan
preprocessing, dan vektor TF-IDF yang sama (`uts/pipeline_utils.py`), jadi
satu-satunya yang berbeda adalah algoritmanya.

Catatan penting soal `uts/hasil_perbandingan.csv`: berkas itu adalah catatan
eksperimen tim (notebook UTS masing-masing anggota) dan **tidak boleh ditimpa**
oleh skrip ini, karena konfigurasi tiap notebook berbeda. Baris SVM RBF yang
dulu hilang dari CSV sudah dipulihkan dari keluaran `uts/rijal_svm_rbf.ipynb`.

Skrip ini menjalankan ulang seluruh algoritma dengan konfigurasi seragam dan
menulis hasilnya ke `report_comparison.csv` sebagai pembanding independen.

Jalankan dari folder ML:

    .venv/Scripts/python report_comparison.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "uts"))

import pipeline_utils as P  # noqa: E402

OUTPUT = HERE / "report_comparison.csv"


def evaluate(name: str, model, x_test, y_test, seconds: float) -> dict:
    prediction = model.predict(x_test)
    return {
        "Model": name,
        "Akurasi": accuracy_score(y_test, prediction),
        "Presisi (macro)": precision_score(
            y_test, prediction, average="macro", zero_division=0
        ),
        "Recall (macro)": recall_score(
            y_test, prediction, average="macro", zero_division=0
        ),
        "F1-Score (macro)": f1_score(
            y_test, prediction, average="macro", zero_division=0
        ),
        "F1-Score (weighted)": f1_score(
            y_test, prediction, average="weighted", zero_division=0
        ),
        "Waktu Latih (detik)": round(seconds, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="lewati Random Forest (paling lambat) untuk uji cepat",
    )
    args = parser.parse_args()

    train, val, test = P.load_splits()
    vectorizer, x_train = P.fit_features(train)
    x_test = vectorizer.transform(test["text"])
    y_train, y_test = train["kategori"], test["kategori"]

    print(
        f"latih={len(train)} uji={len(test)} fitur={x_train.shape[1]} "
        f"kelas={y_train.nunique()}"
    )

    candidates: list[tuple[str, object]] = [
        (
            "Multinomial Naive Bayes",
            MultinomialNB(alpha=0.01, fit_prior=False),
        ),
        (
            "Support Vector Machine (Linear SVM)",
            SVC(kernel="linear", C=1.0, cache_size=2000),
        ),
        (
            "Support Vector Machine (RBF)",
            SVC(kernel="rbf", C=100, gamma=0.5, cache_size=2000),
        ),
        (
            "k-Nearest Neighbors (kNN)",
            KNeighborsClassifier(n_neighbors=5, metric="cosine"),
        ),
    ]
    if not args.skip_slow:
        candidates.append(
            (
                "Random Forest",
                RandomForestClassifier(n_estimators=200, random_state=P.SEED),
            )
        )

    rows: list[dict] = []
    for name, model in candidates:
        started = time.perf_counter()
        model.fit(x_train, y_train)
        elapsed = time.perf_counter() - started
        row = evaluate(name, model, x_test, y_test, elapsed)
        rows.append(row)
        print(
            f"{name:40} acc={row['Akurasi']:.4f} "
            f"macroF1={row['F1-Score (macro)']:.4f} "
            f"latih={row['Waktu Latih (detik)']:.2f}s"
        )

    table = pd.DataFrame(rows).sort_values("Akurasi", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format="%.6f")
    print(f"\nditulis: {args.output}")

    rbf = table[table["Model"].str.contains("RBF")].iloc[0]
    linear = table[table["Model"].str.contains("Linear")].iloc[0]
    print(
        f"\nRBF vs Linear: akurasi {rbf['Akurasi'] - linear['Akurasi']:+.4f}, "
        f"macro-F1 {rbf['F1-Score (macro)'] - linear['F1-Score (macro)']:+.4f}, "
        f"waktu {rbf['Waktu Latih (detik)']:.2f}s vs "
        f"{linear['Waktu Latih (detik)']:.2f}s"
    )


if __name__ == "__main__":
    main()
