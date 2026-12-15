"""Menghitung seluruh metrik yang dipakai laporan revisi dosen.

Skrip ini adalah sumber angka tunggal untuk laporan: setiap tabel di
`Document/Laporan_Revisi_Dosen_Kelompok_1.docx` berasal dari
`report_metrics.json` yang dihasilkan di sini. Protokolnya sama dengan
`train_real_model.py`:

* split per produk, duplikat verbatim lintas split dibuang,
* model evaluasi dilatih pada `train` saja (+ katalog + CORD validation),
* data uji tidak pernah dilihat model.

Keluaran:

    report_metrics.json   semua angka (metrik, confusion matrix, ranking)
    report_confusion_15.png   heatmap confusion matrix 15 kelas
    report_confusion_9.png    heatmap confusion matrix 9 kategori aplikasi

Jalankan dari folder ML:

    .venv/Scripts/python report_metrics.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import training as T
from preprocessing import TextPreprocessor

HERE = Path(__file__).resolve().parent
MODEL_JSON = HERE / "model_kategori_produk.json"


# ---------------------------------------------------------------------------
def _frame(texts, labels) -> pd.DataFrame:
    return pd.DataFrame({"text": list(texts), "kategori": list(labels)})


def _metrics(truth, prediction) -> dict:
    return {
        "n": int(len(truth)),
        "accuracy": float(accuracy_score(truth, prediction)),
        "precision_macro": float(
            precision_score(truth, prediction, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(truth, prediction, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(truth, prediction, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(truth, prediction, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(truth, prediction, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(truth, prediction, average="weighted", zero_division=0)
        ),
    }


def _per_class(truth, prediction, labels: list[str]) -> list[dict]:
    """Precision/recall/F1/support plus miss rate per kelas."""
    report = classification_report(
        truth, prediction, labels=labels, output_dict=True, zero_division=0
    )
    rows: list[dict] = []
    for label in labels:
        row = report.get(label, {})
        recall = float(row.get("recall", 0.0))
        rows.append(
            {
                "label": label,
                "precision": float(row.get("precision", 0.0)),
                "recall": recall,
                "f1": float(row.get("f1-score", 0.0)),
                "support": int(row.get("support", 0)),
                "miss_rate": 1.0 - recall,
            }
        )
    return rows


def _confusions(truth, prediction, labels: list[str], limit: int = 20) -> list[dict]:
    """Pasangan aktual -> prediksi dengan hitungan, diurutkan menurun."""
    matrix = confusion_matrix(truth, prediction, labels=labels)
    pairs = [
        {
            "actual": labels[i],
            "predicted": labels[j],
            "count": int(matrix[i, j]),
            "share_of_actual": float(matrix[i, j] / matrix[i].sum())
            if matrix[i].sum()
            else 0.0,
        }
        for i in range(len(labels))
        for j in range(len(labels))
        if i != j and matrix[i, j] > 0
    ]
    pairs.sort(key=lambda row: -row["count"])
    return pairs[:limit]


def _matrix(truth, prediction, labels: list[str]) -> dict:
    raw = confusion_matrix(truth, prediction, labels=labels)
    row_sums = raw.sum(axis=1, keepdims=True)
    normalised = np.divide(
        raw, row_sums, out=np.zeros_like(raw, dtype=float), where=row_sums != 0
    )
    return {
        "labels": labels,
        "raw": raw.tolist(),
        "normalised": np.round(normalised, 4).tolist(),
    }


def _category_ranking(per_class: list[dict], matrix: dict) -> dict:
    """Kategori terbanyak, paling banyak salah, dan paling sering jadi target.

    * `most_frequent`  — support terbesar (kategori yang paling banyak datanya).
    * `most_errors`    — jumlah item salah terbanyak (support x miss rate).
    * `most_targeted`  — false positive terbanyak: kategori yang paling sering
      menerima item dari kategori lain, dihitung dari kolom confusion matrix.
    """
    by_support = sorted(per_class, key=lambda r: -r["support"])
    by_error = sorted(
        per_class,
        key=lambda r: -(r["support"] * (1 - r["recall"])),
    )

    labels = matrix["labels"]
    raw = matrix["raw"]
    false_positives: list[dict] = []
    for column, label in enumerate(labels):
        fp = sum(raw[row][column] for row in range(len(labels)) if row != column)
        if fp:
            false_positives.append({"label": label, "false_positives": fp})
    false_positives.sort(key=lambda row: -row["false_positives"])

    return {
        "most_frequent": [
            {"label": r["label"], "support": r["support"]} for r in by_support[:5]
        ],
        "most_errors": [
            {
                "label": r["label"],
                "support": r["support"],
                "errors": round(r["support"] * (1 - r["recall"]), 1),
                "miss_rate": r["miss_rate"],
            }
            for r in by_error[:5]
        ],
        "most_targeted": false_positives[:5],
    }


# ---------------------------------------------------------------------------
def top_ngrams_per_class(payload: dict, top_k: int = 8) -> dict:
    """n-gram paling menandai tiap kelas, diurutkan menurut kontras.

    Nilai mentah `feature_log_prob` didominasi n-gram yang umum di semua kelas
    (`" s"`, `"ng"`), sehingga tidak informatif untuk laporan. Kontras adalah
    `feature_log_prob` kelas itu dikurangi rata-rata seluruh kelas pada kolom
    yang sama; nilai tinggi berarti n-gram itu khas untuk kategori tersebut.
    """
    classes = payload["classes"]
    vocabulary = payload["vocabulary"]
    inverse = {int(index): term for term, index in vocabulary.items()}
    matrix = np.array(payload["feature_log_prob"], dtype=float)
    column_mean = matrix.mean(axis=0)

    out: dict[str, list[dict]] = {}
    for row_index, label in enumerate(classes):
        contrast = matrix[row_index] - column_mean
        # Fragmen 2-3 karakter sulit dibaca manusia; dahulukan n-gram yang
        # panjangnya minimal 4 karakter agar tabel bisa ditafsirkan.
        readable = [
            index
            for index in np.argsort(-contrast)
            if len(inverse[int(index)].strip()) >= 4
        ]
        best = readable[:top_k]
        out[label] = [
            {
                "term": inverse[int(index)],
                "log_prob": round(float(matrix[row_index][index]), 4),
                "contrast": round(float(contrast[index]), 4),
            }
            for index in best
        ]
    return out


def weight_summary(payload: dict) -> dict:
    idf = payload["idf"]
    prior = payload["class_log_prior"]
    return {
        "classes": len(payload["classes"]),
        "vocabulary": len(payload["vocabulary"]),
        "idf_min": min(idf),
        "idf_max": max(idf),
        "idf_mean": round(sum(idf) / len(idf), 4),
        "prior_unique": sorted({round(value, 5) for value in prior}),
        "prior_ln_classes": round(float(np.log(len(payload["classes"]))), 5),
        "feature_log_prob_shape": [
            len(payload["feature_log_prob"]),
            len(payload["feature_log_prob"][0]),
        ],
        "review_margin": payload.get("review_margin"),
        "preprocessing": payload.get("preprocessing"),
        "analyzer": payload.get("analyzer"),
        "ngram_range": payload.get("ngram_range"),
        "sublinear_tf": payload.get("sublinear_tf"),
    }


def plot_confusion(matrix: dict, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    labels = matrix["labels"]
    data = np.array(matrix["normalised"])
    size = max(6.0, len(labels) * 0.62)
    plt.figure(figsize=(size, size * 0.92))
    sns.heatmap(
        data,
        annot=True,
        fmt=".0%",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        annot_kws={"size": 6.5},
    )
    plt.title(title, fontsize=9)
    plt.xlabel("Prediksi", fontsize=8)
    plt.ylabel("Aktual", fontsize=8)
    plt.xticks(rotation=45, ha="right", fontsize=6.5)
    plt.yticks(rotation=0, fontsize=6.5)
    plt.tight_layout()
    plt.savefig(path, dpi=190, bbox_inches="tight", pad_inches=0.25)
    plt.close()


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "report_metrics.json")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    pre = TextPreprocessor()
    base = pd.read_csv(HERE / "Dataset_SmartReceipt_Sintetis.csv")
    catalog = pd.read_csv(HERE / "Dataset_Katalog_Indonesia_Sintetis_v1.csv")

    train, val, test = T.split_dataset(base, pre)

    real_train = pd.read_csv(HERE / "real_struk_train.csv").dropna(
        subset=["receipt_text", "kategori"]
    )
    real_test_raw = pd.read_csv(HERE / "real_struk_indonesia.csv").dropna(
        subset=["receipt_text", "kategori"]
    )
    real_test = T.prepare(real_test_raw, pre)

    held_out = set(val["nama_produk"]) | set(test["nama_produk"])
    model = T.fit_eval_model(
        train,
        catalog,
        pre,
        held_out_products=held_out,
        n_noisy=T.DEFAULT_NOISE_COPIES,
        seed=1,
        real_train=real_train,
    )

    # --- Data uji ---------------------------------------------------------
    clean = _frame(test["text"], test["kategori"])
    noisy = T.prepare(T.versi_noise(test, seed=8), pre)
    noisy = _frame(noisy["text"], noisy["kategori"])

    labels15 = sorted(base["kategori"].dropna().unique().tolist())
    labels9 = sorted({T.to_app_categories([label])[0] for label in labels15})

    scenarios: dict[str, dict] = {}
    for name, frame in (("test_clean", clean), ("test_noise", noisy)):
        prediction = model.predict(frame["text"])
        truth = frame["kategori"]
        scenarios[name] = {
            "fifteen": _metrics(truth, prediction),
            "nine": _metrics(
                T.to_app_categories(truth), T.to_app_categories(prediction)
            ),
            "per_class_15": _per_class(truth, prediction, labels15),
            "per_class_9": _per_class(
                T.to_app_categories(truth),
                T.to_app_categories(prediction),
                labels9,
            ),
            "matrix_15": _matrix(truth, prediction, labels15),
            "matrix_9": _matrix(
                T.to_app_categories(truth),
                T.to_app_categories(prediction),
                labels9,
            ),
            "top_confusions": _confusions(truth, prediction, labels15),
            "category_ranking": _category_ranking(
                _per_class(truth, prediction, labels15),
                _matrix(truth, prediction, labels15),
            ),
        }

    # --- Struk asli CORD --------------------------------------------------
    real_prediction = model.predict(real_test["text"])
    scenarios["real_cord"] = {
        "fifteen": _metrics(real_test["kategori"], real_prediction),
        "nine": _metrics(
            T.to_app_categories(real_test["kategori"]),
            T.to_app_categories(real_prediction),
        ),
        "per_class_15": _per_class(
            real_test["kategori"], real_prediction, labels15
        ),
        "matrix_15": _matrix(real_test["kategori"], real_prediction, labels15),
        "top_confusions": _confusions(
            real_test["kategori"], real_prediction, labels15
        ),
        "classes_present": sorted(real_test["kategori"].unique().tolist()),
    }

    # --- Gerbang review ---------------------------------------------------
    review_margin = 4.0
    review: dict[str, dict] = {}
    for name, frame in (
        ("test_clean", clean),
        ("test_noise", noisy),
        ("real_cord", _frame(real_test["text"], real_test["kategori"])),
    ):
        coverage, accuracy = T.review_report(model, frame, review_margin)
        review[name] = {
            "margin": review_margin,
            "coverage": coverage,
            "accuracy_accepted": accuracy,
        }

    # --- Bobot ------------------------------------------------------------
    payload = json.loads(MODEL_JSON.read_text(encoding="utf-8"))

    result = {
        "_comment": (
            "Dihasilkan ML/report_metrics.py. Model evaluasi dilatih pada train "
            "+ katalog + CORD validation; data uji tidak pernah dilihat."
        ),
        "protocol": {
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "catalog_rows": int(len(catalog)),
            "real_train_rows": int(len(real_train)),
            "real_test_rows": int(len(real_test)),
            "noise_copies": T.DEFAULT_NOISE_COPIES,
            "real_noise_copies": T.DEFAULT_REAL_NOISE_COPIES,
            "params": {k: str(v) for k, v in T.DEFAULT_PARAMS.items()},
        },
        "scenarios": scenarios,
        "review": review,
        "weights": weight_summary(payload),
        "top_ngrams": top_ngrams_per_class(payload),
    }

    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"ditulis: {args.output}")

    if not args.skip_plots:
        plot_confusion(
            scenarios["test_clean"]["matrix_15"],
            "Confusion matrix 15 kelas (uji bersih, baris = aktual)",
            HERE / "report_confusion_15.png",
        )
        plot_confusion(
            scenarios["test_clean"]["matrix_9"],
            "Confusion matrix 9 kategori aplikasi (uji bersih)",
            HERE / "report_confusion_9.png",
        )
        print("ditulis: report_confusion_15.png, report_confusion_9.png")

    for name, data in scenarios.items():
        f = data["fifteen"]
        n = data["nine"]
        print(
            f"{name:12} n={f['n']:5d}  acc15={f['accuracy']:.3f} "
            f"macroF1_15={f['f1_macro']:.3f}  acc9={n['accuracy']:.3f} "
            f"macroF1_9={n['f1_macro']:.3f}"
        )


if __name__ == "__main__":
    main()
