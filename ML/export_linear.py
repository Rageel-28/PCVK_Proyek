"""Ekspor model linear (TF-IDF union + softmax) ke JSON untuk inferensi Dart.

Artefak yang dihasilkan modul ini harus bisa dijalankan **tanpa Python dan tanpa
scikit-learn**: semua parameter yang dibutuhkan mesin Dart ikut ditulis.

Bentuk payload::

    {
      "model_type": "linear_softmax",
      "classes": ["Makanan", ...],          # urutan clf.classes_
      "label_to_category_id": {             # satu entri per kelas
        "Makanan": 1, ...                   # id kategori aplikasi 1..9
      },
      "blocks": {
        "word":    {"analyzer", "ngram_range", "sublinear_tf", "lowercase",
                    "norm", "token_pattern", "vocabulary", "idf", "weight"},
        "char_wb": {... tanpa token_pattern ...}
      },
      "coef": [[...], ...],                 # len(classes) x D
      "intercept": [...],                   # len(classes)
      "preprocessing": "flutter_id_v1",
      "review_threshold": 0.0-1.0,
      "fallback_label": "Perlu Review"
    }

**Urutan blok adalah kontrak.** Vektor fitur adalah konkatenasi `word` lebih
dulu, baru `char_wb`; offset indeks koefisien dihitung dari urutan itu. Setiap
blok sudah dinormalkan L2 oleh `TfidfVectorizer`, lalu dikalikan `weight`
(1/akar(2)) sebelum digabung — sama seperti `FeatureUnion.transformer_weights`
saat latihan.

`replay()` adalah implementasi referensi Python dari inferensi on-device dan
menjadi oracle paritas Python<->Dart (Task 11). Ia sengaja tidak memanggil
scikit-learn: seluruh perhitungan dibangun ulang dari isi JSON saja. Modul ini
sendiri bisa diimpor tanpa scikit-learn terpasang — `features` (yang menarik
sklearn) hanya diimpor di dalam `export_linear_model`.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from preprocessing import PREPROCESSING_VERSION, TextPreprocessor

#: Penanda format artefak; dibaca mesin Dart untuk memilih implementasi.
MODEL_TYPE = "linear_softmax"

#: Label yang dipakai saat model tidak cukup yakin (lihat `review_threshold`).
FALLBACK_LABEL = "Perlu Review"

#: Presisi pembulatan. `coef` menentukan skor; 6 desimal menjaga selisih
#: probabilitas jauh di bawah `atol=1e-4`. `idf`/`intercept` diberi 8 desimal.
COEF_DECIMALS = 6
IDF_DECIMALS = 8
INTERCEPT_DECIMALS = 8
THRESHOLD_DECIMALS = 6

#: Spasi berlebih, sama dengan `TfidfVectorizer._white_spaces` untuk `char_wb`.
_WHITE_SPACES = re.compile(r"\s\s+")


def export_linear_model(
    model, path: Path, review_threshold: float
) -> dict:
    """Tulis pipeline linear terlatih ke JSON dan kembalikan payload-nya.

    ``model`` harus punya langkah ``features`` (FeatureUnion word + char_wb)
    dan ``clf`` (LogisticRegression multinomial). ``review_threshold`` adalah
    probabilitas top-1 di bawahnya item ditandai ``Perlu Review``.
    """
    union = model.named_steps["features"]
    clf = model.named_steps["clf"]

    # Diimpor di sini, bukan di tingkat modul: `features` menarik scikit-learn,
    # sementara `replay()` harus bisa diimpor dan dipakai tanpa sklearn terpasang
    # (ia oracle paritas yang dibangun ulang dari JSON saja).
    from features import BLOCK_NAMES, export_feature_config

    # Satu sumber kebenaran pemetaan label -> id kategori aplikasi ada di
    # `training.LABEL_TO_CATEGORY_ID`; artefak hanya menyalinnya per kelas agar
    # mesin Dart tidak perlu menebak (lihat Task 10/11). Label di luar tabel
    # jatuh ke 9 (Lainnya), sama seperti `training.to_app_categories`.
    from training import LABEL_TO_CATEGORY_ID

    # Artefak ini adalah softmax multinomial: satu baris koefisien per kelas.
    # LogisticRegression dengan 2 kelas memakai sigmoid dan hanya memberi satu
    # baris, sehingga softmax atas satu baris akan salah secara diam-diam.
    if len(clf.coef_) != len(clf.classes_):
        raise ValueError(
            "export_linear_model is multiclass only; binary fit gives one "
            f"coefficient row for {len(clf.classes_)} classes "
            "(use >= 3 classes or a one-vs-rest model)"
        )

    config = export_feature_config(union)
    vectorizers = dict(union.transformer_list)

    blocks: dict[str, dict] = {}
    for name in BLOCK_NAMES:
        vectorizer = vectorizers[name]
        block = {
            "analyzer": vectorizer.analyzer,
            "ngram_range": [int(value) for value in vectorizer.ngram_range],
            "sublinear_tf": bool(vectorizer.sublinear_tf),
            "lowercase": bool(vectorizer.lowercase),
            "norm": vectorizer.norm,
            "vocabulary": config[name]["vocabulary"],
            "idf": [round(float(value), IDF_DECIMALS) for value in config[name]["idf"]],
            "weight": float(config[name]["weight"]),
        }
        # `token_pattern` hanya bermakna untuk blok kata. Blok `char_wb`
        # memakai aturan padding spasi yang di-hardcode di `replay`.
        if vectorizer.analyzer == "word":
            block["token_pattern"] = vectorizer.token_pattern
        blocks[name] = block

    classes = [str(label) for label in clf.classes_]
    label_to_category_id = {
        label: int(LABEL_TO_CATEGORY_ID.get(label, 9)) for label in classes
    }

    payload = {
        "model_type": MODEL_TYPE,
        "classes": classes,
        "label_to_category_id": label_to_category_id,
        "blocks": blocks,
        "coef": [
            [round(float(value), COEF_DECIMALS) for value in row]
            for row in clf.coef_
        ],
        "intercept": [
            round(float(value), INTERCEPT_DECIMALS) for value in clf.intercept_
        ],
        "preprocessing": PREPROCESSING_VERSION,
        "review_threshold": round(float(review_threshold), THRESHOLD_DECIMALS),
        "fallback_label": FALLBACK_LABEL,
    }
    Path(path).write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )
    return payload


# ---------------------------------------------------------------------------
# Oracle paritas: implementasi referensi inferensi on-device
# ---------------------------------------------------------------------------
def replay(payload: dict, text: str) -> np.ndarray:
    """Hitung probabilitas softmax dari ``payload`` saja (oracle paritas).

    Ini **bukan** pembungkus sklearn. Ia mengulang langkah yang harus
    dilakukan mesin Dart, satu per satu:

    1. normalisasi teks dengan :class:`preprocessing.TextPreprocessor`
       (versi ``flutter_id_v1`` yang tercatat di payload),
    2. blok ``word``: lowercase -> tokenisasi ``token_pattern`` -> 1-2 gram,
    3. blok ``char_wb``: lowercase -> padding spasi per kata -> 2-5 gram,
    4. tiap blok: sublinear tf, kali idf, normalkan L2, kali ``weight``,
    5. konkatenasi ``word`` lalu ``char_wb`` (urutan ini = offset koefisien),
    6. ``softmax(coef @ x + intercept)``.

    Dipakai Task 11 untuk membuktikan mesin Dart menghasilkan angka yang sama.
    """
    preprocessor = TextPreprocessor()
    return _replay_normalized(payload, preprocessor.normalize(text))


def _replay_normalized(payload: dict, normalized: str) -> np.ndarray:
    """`replay` tanpa langkah normalisasi, untuk teks yang sudah dinormalkan.

    Dipakai pemanggil yang sudah menjalankan `TextPreprocessor` sendiri (mis.
    skrip diagnostik yang memberi teks ternormalisasi ke pipeline sklearn).
    Jangan memberinya teks mentah, dan jangan menormalkan dua kali.
    """
    word_block = payload["blocks"]["word"]
    char_block = payload["blocks"]["char_wb"]

    word_vector = _tfidf_word(word_block, normalized)
    char_vector = _tfidf_char_wb(char_block, normalized)

    word_size = len(word_block["idf"])
    x = np.zeros(word_size + len(char_block["idf"]), dtype=np.float64)
    for index, value in word_vector.items():
        x[index] = value * word_block["weight"]
    for index, value in char_vector.items():
        x[word_size + index] = value * char_block["weight"]

    coef = np.asarray(payload["coef"], dtype=np.float64)
    intercept = np.asarray(payload["intercept"], dtype=np.float64)
    return _softmax(coef @ x + intercept)


def _tfidf_word(block: dict, text: str) -> dict[int, float]:
    """Vektor TF-IDF blok kata, L2-normal, sebagai ``{index: value}``."""
    if block["lowercase"]:
        text = text.lower()
    tokens = re.findall(block["token_pattern"], text)
    ngrams = _word_ngrams(tokens, *block["ngram_range"])
    return _tfidf_from_ngrams(ngrams, block)


def _tfidf_char_wb(block: dict, text: str) -> dict[int, float]:
    """Vektor TF-IDF blok ``char_wb``, L2-normal, sebagai ``{index: value}``."""
    if block["lowercase"]:
        text = text.lower()
    ngrams = _char_wb_ngrams(text, *block["ngram_range"])
    return _tfidf_from_ngrams(ngrams, block)


def _word_ngrams(tokens: list[str], min_n: int, max_n: int) -> list[str]:
    """1-2 gram kata; urutan token dipertahankan (sama dengan sklearn)."""
    if max_n == 1:
        return list(tokens)
    ngrams: list[str] = []
    if min_n == 1:
        ngrams.extend(tokens)
        start = 2
    else:
        start = min_n
    for n in range(start, max_n + 1):
        for i in range(len(tokens) - n + 1):
            ngrams.append(" ".join(tokens[i : i + n]))
    return ngrams


def _char_wb_ngrams(text: str, min_n: int, max_n: int) -> list[str]:
    """N-gram karakter di dalam batas kata, dengan padding spasi.

    Menyalin `TfidfVectorizer._char_wb_ngrams` baris per baris. Aturan
    ``offset == 0`` (kata lebih pendek dari n) penting: kata pendek hanya
    disumbangkan sekali lalu loop n berhenti, bukan diulang untuk n lebih besar.
    """
    text = _WHITE_SPACES.sub(" ", text)
    ngrams: list[str] = []
    for word in text.split():
        padded = " " + word + " "
        length = len(padded)
        for n in range(min_n, max_n + 1):
            offset = 0
            ngrams.append(padded[offset : offset + n])
            while offset + n < length:
                offset += 1
                ngrams.append(padded[offset : offset + n])
            if offset == 0:  # kata pendek: hitung sekali, jangan lanjut ke n+1
                break
    return ngrams


def _tfidf_from_ngrams(ngrams: list[str], block: dict) -> dict[int, float]:
    """Hitung tf-idf (sublinear bila diminta) lalu normalkan L2."""
    vocabulary = block["vocabulary"]
    idf = block["idf"]
    counts: dict[int, int] = {}
    for term in ngrams:
        index = vocabulary.get(term)
        if index is not None:
            counts[index] = counts.get(index, 0) + 1

    vector: dict[int, float] = {}
    for index, count in counts.items():
        tf = 1.0 + math.log(count) if block["sublinear_tf"] else float(count)
        vector[index] = tf * float(idf[index])

    norm_name = block["norm"]
    if norm_name is None:
        return vector
    if norm_name != "l2":
        raise ValueError(f"norm tidak didukung: {norm_name!r}")
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0.0:
        return {}
    return {index: value / norm for index, value in vector.items()}


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax stabil terhadap pergeseran (kurangi maksimum)."""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()
