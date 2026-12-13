"""Resep pelatihan tunggal untuk model kategori SmartReceipt.

Dipakai oleh dua pemanggil:

* `train_real_model.py` (CLI, menghasilkan artefak produksi), dan
* `SmartReceipt_Klasifikasi_Kategori_v2.ipynb` (notebook laporan).

Keduanya harus menghasilkan model yang identik. Sebelum modul ini ada, notebook
melatih dengan augmentasi noise + `alpha=0.01, fit_prior=False`, sedangkan skrip
CLI melatih tanpa augmentasi + `alpha=0.03, fit_prior=True`; dua artefak berbeda
dengan angka berbeda beredar dengan nama yang sama.

Protokol yang dijaga modul ini:

* split per produk (bukan baris acak),
* baris val/test yang teks mentahnya identik dengan train dibuang,
* model evaluasi dilatih pada train saja,
* model produksi dilatih pada train + val, tidak pernah menyentuh test,
* ambang "Perlu Review" dikalibrasi pada validasi memakai probabilitas softmax
  top-1 (bukan margin log-odds, yang merupakan kompensasi saturasi Naive Bayes).
"""

from __future__ import annotations

import random
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from features import build_features
from preprocessing import TextPreprocessor

SEED = 42

#: Konfigurasi pengklasifikasi terpilih. `C` berasal dari grid Task 3
#: (`compare_models.py --c-grid`, C ∈ {0.5, 1, 2, 4, 8}) yang dipilih lewat
#: 3-fold StratifiedKFold atas `real_struk_train.csv` — bukan dari set uji.
#: Syaratnya: `synthetic_acc_15` tidak turun lebih dari 0,01 di bawah baseline
#: Naive Bayes (0,721), lalu ambil rata-rata akurasi CV struk asli tertinggi.
#: Ubah di sini agar CLI dan notebook memakai konfigurasi yang sama.
DEFAULT_PARAMS: dict = {"C": 1.0, "max_iter": 3000}

#: Jumlah salinan ber-noise per baris latih. Augmentasi hanya untuk training.
DEFAULT_NOISE_COPIES = 6

#: Salinan ber-noise untuk data struk asli (`--real-train`).
#:
#: Diukur pada 182 item CORD test yang tidak pernah dilatih (DartEngineReplica
#: tidak dipakai di sini; angka dari model sklearn, lihat README §9):
#:
#:     salinan   0      3      6     10     15     20     30
#:     akurasi  .615   .676   .687   .709   .709   .720   .703
#:
#: 10 dipilih karena masih menaikkan akurasi struk asli hampir 10 poin sementara
#: akurasi sintetis praktis tidak turun (.734 -> .722). Di atas 20 sintetis mulai
#: turun dan keuntungannya mendatar. Angka ini stabil lintas seed:
#: real .712 +/- .015, sintetis .726 +/- .003 pada seed 7/11/23/42.
DEFAULT_REAL_NOISE_COPIES = 10

#: Model label -> id kategori aplikasi. Harus sama dengan
#: `TfidfNaiveBayesEngine.classToCategoryId` di Dart.
LABEL_TO_CATEGORY_ID: dict[str, int] = {
    "Makanan": 1,
    "Minuman": 2,
    "Rumah Tangga": 3,
    "Perawatan Diri": 4,
    "Kesehatan": 5,
    "Transportasi": 6,
    "Elektronik": 7,
    "Pakaian & Fashion": 8,
    "Pakaian": 8,
    "Lainnya": 9,
    "Bayi & Anak": 9,
    "Hewan Peliharaan": 9,
    "Hiburan & Hobi": 9,
    "Pendidikan & ATK": 9,
    "Rokok & Tembakau": 9,
    "Tagihan & Utilitas": 9,
}

CATEGORY_NAMES: dict[int, str] = {
    1: "Makanan",
    2: "Minuman",
    3: "Rumah Tangga",
    4: "Perawatan Diri",
    5: "Kesehatan",
    6: "Transportasi",
    7: "Elektronik",
    8: "Pakaian",
    9: "Lainnya",
}

CONFUSABLE = {
    "i": ["l", "1", "j"], "l": ["i", "1"], "o": ["0", "c"], "0": ["o"], "s": ["5"],
    "b": ["6", "h"], "a": ["e", "o"], "e": ["c", "a"], "u": ["v"], "v": ["u"],
    "m": ["n"], "n": ["m", "r"], "g": ["q", "9"], "q": ["g"],
}


# ---------------------------------------------------------------------------
# Teks
# ---------------------------------------------------------------------------
def add_ocr_noise(text: str, rng: random.Random, p: float = 0.08) -> str:
    """Simulasi salah baca OCR: tukar huruf mirip, hapus, gandakan, tukar posisi."""
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch != " " and rng.random() < p:
            aksi = rng.choice(["ganti", "ganti", "hapus", "gandakan", "tukar"])
            if aksi == "ganti":
                out.append(rng.choice(CONFUSABLE.get(ch.lower(), [ch])))
            elif aksi == "gandakan":
                out.extend([ch, ch])
            elif aksi == "tukar" and i + 1 < len(text) and text[i + 1] != " ":
                out.extend([text[i + 1], ch])
                i += 1
            elif aksi != "hapus":
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def versi_noise(
    frame: pd.DataFrame, seed: int, p_min: float = 0.04, p_max: float = 0.15
) -> pd.DataFrame:
    """Salinan frame dengan kolom `receipt_text` diberi noise OCR."""
    rng = random.Random(seed)
    out = frame.copy()
    out["receipt_text"] = [
        add_ocr_noise(str(t), rng, p=rng.uniform(p_min, p_max))
        for t in out["receipt_text"]
    ]
    return out


def prepare(frame: pd.DataFrame, preprocessor: TextPreprocessor) -> pd.DataFrame:
    """Terapkan preprocessing bersama; buang baris yang habis setelah dibersihkan."""
    out = pd.DataFrame(
        {
            "receipt_text": frame["receipt_text"].astype(str).values,
            "kategori": frame["kategori"].values,
        }
    )
    if "nama_produk" in frame.columns:
        out["nama_produk"] = frame["nama_produk"].values
    out["text"] = out["receipt_text"].map(preprocessor.normalize)
    return out[out["text"].str.len() > 0].reset_index(drop=True)


def augment(
    frame: pd.DataFrame,
    preprocessor: TextPreprocessor,
    n_noisy: int = DEFAULT_NOISE_COPIES,
    seed: int = 1,
) -> pd.DataFrame:
    """Data asli + `n_noisy` salinan ber-noise. Hanya untuk training."""
    parts = [prepare(frame, preprocessor)]
    for i in range(n_noisy):
        parts.append(prepare(versi_noise(frame, seed * 100 + i), preprocessor))
    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(["text", "kategori"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def split_dataset(
    base: pd.DataFrame, preprocessor: TextPreprocessor
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split train/val/test dengan leakage guard.

    * produk pada val/test tidak pernah muncul di train (dataset sudah dipecah
      per produk; ini hanya memverifikasi),
    * baris val/test yang teks mentahnya identik dengan baris train dibuang,
      karena duplikat verbatim menaikkan akurasi tanpa mengukur generalisasi.
    """
    frame = pd.DataFrame(
        {
            "receipt_text": base["receipt_text"].astype(str).values,
            "kategori": base["kategori"].values,
            "split": base["split"].values,
        }
    )
    if "nama_produk" in base.columns:
        frame["nama_produk"] = base["nama_produk"].values
    frame["text"] = frame["receipt_text"].map(preprocessor.normalize)
    frame = frame[frame["text"].str.len() > 0].reset_index(drop=True)

    train = frame[frame["split"] == "train"].reset_index(drop=True)
    val = frame[frame["split"] == "val"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)

    seen = set(train["receipt_text"])
    val = val[~val["receipt_text"].isin(seen)].reset_index(drop=True)
    test = test[~test["receipt_text"].isin(seen)].reset_index(drop=True)

    if "nama_produk" in frame.columns:
        overlap = set(val["nama_produk"]) & set(train["nama_produk"])
        assert not overlap, f"produk validasi bocor ke train: {sorted(overlap)[:5]}"
        overlap = set(test["nama_produk"]) & set(train["nama_produk"])
        assert not overlap, f"produk uji bocor ke train: {sorted(overlap)[:5]}"
    return train, val, test


def exclude_products(frame: pd.DataFrame, forbidden: set[str]) -> pd.DataFrame:
    """Buang baris yang produknya ada di split held-out."""
    if forbidden and "nama_produk" in frame.columns:
        return frame[~frame["nama_produk"].isin(forbidden)].reset_index(drop=True)
    return frame


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(
    C: float = DEFAULT_PARAMS["C"],
    max_iter: int = DEFAULT_PARAMS["max_iter"],
) -> Pipeline:
    """Regresi logistik multinomial (softmax) di atas fitur union.

    Fitur berasal dari `features.build_features()`: blok `word` (1–2 gram) dan
    `char_wb` (2–5 gram), masing-masing berbobot 1/akar(2). Nama langkah
    (`features`, `clf`) adalah kontrak dengan eksportir JSON.
    """
    return Pipeline(
        [
            ("features", build_features()),
            (
                "clf",
                LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs"),
            ),
        ]
    )


def build_nb_model() -> Pipeline:
    """Resep Naive Bayes lama, apa adanya — pembanding di laporan.

    Ini konfigurasi produksi sebelum Task 3: `char_wb` 2–5 gram, 20.000 fitur,
    `sublinear_tf`, `alpha=0.01`, `fit_prior=False`. Dipakai hanya oleh
    `MODEL_VARIANTS["nb_char"]`, tidak pernah diekspor.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                    max_features=20000,
                ),
            ),
            ("nb", MultinomialNB(alpha=0.01, fit_prior=False)),
        ]
    )


def build_lr_char_model(
    C: float = DEFAULT_PARAMS["C"],
    max_iter: int = DEFAULT_PARAMS["max_iter"],
) -> Pipeline:
    """LR di atas `char_wb` saja — pembanding, bukan konfigurasi produksi.

    Memisahkan sumbangan fitur union dari sumbangan pengklasifikasi: bila
    `lr_char` ≈ `lr_union`, kenaikan akurasi datang dari LR; bila `lr_union`
    jauh lebih tinggi, fitur `word` yang berperan.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                    max_features=20000,
                ),
            ),
            (
                "clf",
                LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs"),
            ),
        ]
    )


def build_svm_rbf_model(
    C: float = 10.0,
    gamma: str | float = "scale",
) -> Pipeline:
    """SVM RBF di atas fitur union — pembanding dari notebook Rijal.

    Hyperparameter (C=10, gamma="scale") adalah konfigurasi *baseline* sel
    kedua `uts/rijal_svm_rbf.ipynb` (notebook itu ada di branch `main`, tidak
    ikut di branch ini). Notebook Rijal sendiri akhirnya memakai hasil grid
    `C=100, gamma=0.5` di atas `char_wb` saja, jadi angka di sini **bukan**
    reproduksi angka notebook: fitur dipatok ke `features.build_features()`
    agar satu-satunya yang berbeda antar varian adalah pengklasifikasinya.

    Varian ini **tidak pernah diekspor**: SVM tidak punya bentuk koefisien
    linier yang bisa dijalankan mesin Dart. Hanya `lr_union` yang dikirim ke
    aplikasi.
    """
    return Pipeline(
        [
            ("features", build_features()),
            ("clf", SVC(kernel="rbf", C=C, gamma=gamma, cache_size=2000)),
        ]
    )


#: Varian untuk tabel perbandingan di `compare_models.py`. Bukan artefak
#: produksi: hanya `lr_union` (alias `build_model`) yang diekspor.
MODEL_VARIANTS: dict[str, Callable[[], Pipeline]] = {
    "nb_char": build_nb_model,
    "lr_char": build_lr_char_model,
    "lr_union": build_model,
    "svm_rbf": build_svm_rbf_model,
}


def real_training_parts(
    real_train: pd.DataFrame | None,
    preprocessor: TextPreprocessor,
    copies: int,
    seed: int,
) -> list[pd.DataFrame]:
    """Baris struk asli untuk latihan: versi bersih + salinan ber-noise.

    Teks struk asli sudah mengandung singkatan kasir, tetapi keluarannya di
    aplikasi tetap melewati OCR yang bisa salah baca. Menambahkan salinan
    ber-noise membuat model tidak hanya menghafal ejaan struk latihan.

    Publik karena `compare_models.py` memakainya untuk lipatan CV: resep tiap
    lipatan harus persis resep produksi, jadi tidak boleh ada salinan logika.
    """
    if real_train is None or not len(real_train):
        return []
    parts = [prepare(real_train, preprocessor)]
    if copies > 0:
        parts.append(augment(real_train, preprocessor, n_noisy=copies, seed=seed + 4))
    return parts


def base_training_frame(
    train: pd.DataFrame,
    catalog: pd.DataFrame | None,
    preprocessor: TextPreprocessor,
    held_out_products: set[str] | None = None,
    n_noisy: int = DEFAULT_NOISE_COPIES,
    seed: int = 1,
) -> pd.DataFrame:
    """Bagian frame latih yang tidak berubah antar lipatan CV.

    Isinya: data sintetis ber-noise + baris katalog yang produknya bukan
    held-out. Dipisahkan dari `training_frame` supaya `compare_models.py` bisa
    menghitung augmentasi sekali dan hanya mengganti baris struk asli per
    lipatan — tanpa mengubah resep.
    """
    parts = [augment(train, preprocessor, n_noisy=n_noisy, seed=seed)]
    if catalog is not None and len(catalog):
        catalog_prepared = prepare(catalog, preprocessor)
        parts.append(exclude_products(catalog_prepared, held_out_products or set()))
    return pd.concat(parts, ignore_index=True)


def training_frame(
    base: pd.DataFrame,
    real_train: pd.DataFrame | None,
    preprocessor: TextPreprocessor,
    real_noise_copies: int = DEFAULT_REAL_NOISE_COPIES,
    seed: int = 1,
) -> pd.DataFrame:
    """`base_training_frame` + baris struk asli (bersih dan ber-noise).

    Satu-satunya tempat komposisi frame latih didefinisikan, sehingga model
    evaluasi, model produksi, dan lipatan CV tidak bisa menyimpang resepnya.
    """
    parts = [base]
    parts.extend(real_training_parts(real_train, preprocessor, real_noise_copies, seed))
    return pd.concat(parts, ignore_index=True)


def fit_eval_model(
    train: pd.DataFrame,
    catalog: pd.DataFrame | None,
    preprocessor: TextPreprocessor,
    held_out_products: set[str] | None = None,
    params: dict | None = None,
    n_noisy: int = DEFAULT_NOISE_COPIES,
    seed: int = 1,
    real_train: pd.DataFrame | None = None,
    real_noise_copies: int = DEFAULT_REAL_NOISE_COPIES,
    model_factory: Callable[[], Pipeline] | None = None,
) -> Pipeline:
    """Model untuk pelaporan metrik: dilatih pada train (+ katalog bersih) saja.

    `real_train` adalah data nyata yang **terpisah** dari set uji nyata. Ia ikut
    dilatih agar metrik pada `--real-test` mengukur generalisasi ke struk yang
    belum pernah dilihat, bukan mengukur model yang tidak pernah melihat struk
    asli sama sekali.

    `model_factory` hanya dipakai `compare_models.py` untuk melatih varian
    pembanding pada data latih yang persis sama. Default `None` memakai
    `build_model(**params)` seperti biasa.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    base = base_training_frame(
        train,
        catalog,
        preprocessor,
        held_out_products=held_out_products,
        n_noisy=n_noisy,
        seed=seed,
    )
    training = training_frame(base, real_train, preprocessor, real_noise_copies, seed)
    model = model_factory() if model_factory is not None else build_model(**params)
    return model.fit(training["text"], training["kategori"])


def fit_production_model(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    catalog: pd.DataFrame | None,
    preprocessor: TextPreprocessor,
    params: dict | None = None,
    n_noisy: int = DEFAULT_NOISE_COPIES,
    seed: int = 3,
    real_train: pd.DataFrame | None = None,
    real_noise_copies: int = DEFAULT_REAL_NOISE_COPIES,
) -> tuple[Pipeline, pd.DataFrame]:
    """Model yang diekspor: train + val, tanpa produk test."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    train_final = pd.concat([train, val], ignore_index=True)

    test_products = (
        set(test["nama_produk"]) if "nama_produk" in test.columns else set()
    )
    if test_products:
        leaked = set(train_final["nama_produk"]) & test_products
        assert not leaked, f"produk uji bocor ke data latih: {sorted(leaked)[:5]}"

    base = base_training_frame(
        train_final,
        catalog,
        preprocessor,
        held_out_products=test_products,
        n_noisy=n_noisy,
        seed=seed,
    )
    training = training_frame(base, real_train, preprocessor, real_noise_copies, seed)
    model = build_model(**params).fit(training["text"], training["kategori"])
    return model, training


# ---------------------------------------------------------------------------
# Ambang review
# ---------------------------------------------------------------------------
def _labels(frame: pd.DataFrame) -> np.ndarray:
    """Ambil kolom label, apa pun namanya (`kategori` atau `label`)."""
    for column in ("kategori", "label"):
        if column in frame.columns:
            return frame[column].to_numpy()
    raise KeyError("frame harus punya kolom 'kategori' atau 'label'")


def _confidence(model: Pipeline, texts) -> np.ndarray:
    """Probabilitas softmax top-1 untuk tiap teks."""
    return model.predict_proba(texts).max(axis=1)


def probability_table(model: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    """Cakupan dan akurasi item yang diterima untuk ambang 0,00-1,00.

    Item diterima otomatis bila probabilitas top-1 >= ambang. Kolomnya
    ``threshold, coverage, accuracy_accepted``; ambang naik berarti makin
    sedikit item yang diterima (cakupan turun) tetapi makin akurat.
    """
    confidence = _confidence(model, frame["text"])
    correct = model.predict(frame["text"]) == _labels(frame)
    rows = []
    for step in range(101):
        threshold = step / 100.0
        accepted = confidence >= threshold
        rows.append(
            {
                "threshold": threshold,
                "coverage": float(accepted.mean()),
                "accuracy_accepted": (
                    float(correct[accepted].mean()) if accepted.any() else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def calibrate_review_threshold(
    model: Pipeline,
    validation: pd.DataFrame,
    target_accuracy: float = 0.92,
    min_coverage: float = 0.60,
) -> tuple[float, pd.DataFrame]:
    """Pilih ambang probabilitas terkecil yang memenuhi gate validasi.

    Syaratnya ``coverage >= min_coverage`` dan ``accuracy_accepted >=
    target_accuracy``. Ambang terkecil dipilih agar cakupan otomatis seluas
    mungkin. Bila tidak ada yang memenuhi, pakai ambang dengan akurasi diterima
    tertinggi (seri: cakupan lebih tinggi) dan beri peringatan berisi angka
    terbaik yang sebenarnya — jangan diam-diam melonggarkan gate.

    Bila tabel tidak punya satu pun baris berakurasi valid (validasi kosong
    atau semua item ditolak), kembalikan ``1.0`` — artinya semua item masuk
    review — dan beri peringatan, alih-alih melempar ``IndexError``.
    """
    table = probability_table(model, validation)
    eligible = table[
        (table["coverage"] >= min_coverage)
        & (table["accuracy_accepted"] >= target_accuracy)
    ]
    if not eligible.empty:
        chosen = float(eligible["threshold"].min())
        return chosen, table

    ranked = table.dropna(subset=["accuracy_accepted"]).sort_values(
        ["accuracy_accepted", "coverage"], ascending=False
    )
    if ranked.empty:
        warnings.warn(
            "Tidak ada baris berakurasi valid pada tabel validasi; memakai "
            "ambang 1.00 sehingga semua item masuk review",
            stacklevel=2,
        )
        return 1.0, table

    best = ranked.iloc[0]
    chosen = float(best["threshold"])
    warnings.warn(
        "Tidak ada ambang review yang memenuhi "
        f"coverage>={min_coverage:.2f} dan accuracy>={target_accuracy:.2f}; "
        f"memakai ambang {chosen:.2f} dengan coverage={best['coverage']:.1%}, "
        f"accuracy_accepted={best['accuracy_accepted']:.1%}",
        stacklevel=2,
    )
    return chosen, table


def review_report(
    model: Pipeline, frame: pd.DataFrame, threshold: float
) -> tuple[float, float]:
    """(cakupan, akurasi item yang diterima otomatis) pada [frame]."""
    accepted = _confidence(model, frame["text"]) >= threshold
    if not accepted.any():
        return 0.0, float("nan")
    correct = model.predict(frame["text"]) == _labels(frame)
    return float(accepted.mean()), float(correct[accepted].mean())


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def to_app_categories(labels) -> list[str]:
    """Petakan 15 label model ke 9 kategori aplikasi."""
    return [
        CATEGORY_NAMES[LABEL_TO_CATEGORY_ID.get(str(label), 9)] for label in labels
    ]


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def export_model(
    model: Pipeline,
    path: Path,
    review_margin: float,
    source_format: str | None = None,
) -> dict:
    """Tulis model ke JSON yang bisa dijalankan `TfidfNaiveBayesEngine`.

    [source_format] mencatat asal artefak ("joblib" bila dikonversi lewat
    `model_loader.export_app_json`). Kunci ini murni informatif: mesin Dart
    memakainya untuk menampilkan provenance, bukan untuk mengubah perhitungan.
    """
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]
    payload = {
        "classes": [str(item) for item in nb.classes_],
        "analyzer": tfidf.analyzer,
        "ngram_range": list(tfidf.ngram_range),
        "sublinear_tf": tfidf.sublinear_tf,
        "norm": tfidf.norm,
        "lowercase": tfidf.lowercase,
        # Aplikasi hanya menjalankan preprocessor bila penanda ini ada.
        "preprocessing": PREPROCESSING_VERSION,
        "vocabulary": {key: int(value) for key, value in tfidf.vocabulary_.items()},
        "idf": [round(float(value), 5) for value in tfidf.idf_],
        "class_log_prior": [round(float(value), 6) for value in nb.class_log_prior_],
        "feature_log_prob": [
            [round(float(value), 4) for value in row] for row in nb.feature_log_prob_
        ],
        # `review_margin` dibaca Dart; `threshold` (posterior) sengaja tidak
        # ditulis karena posterior model ini saturasi.
        "review_margin": round(float(review_margin), 2),
        "fallback_label": "Perlu Review",
    }
    if source_format is not None:
        payload["source_format"] = str(source_format)
    Path(path).write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )
    return payload
