"""Ekstraktor fitur teks untuk model kategori SmartReceipt.

Model memakai dua pandangan atas teks yang sama:

* blok ``word`` — unigram + bigram kata, menangkap frasa seperti
  "mie instan" atau "sabun mandi";
* blok ``char_wb`` — n-gram karakter 2-5 di dalam batas kata, tahan terhadap
  salah baca OCR ("l1febuoy", "aquaa") yang merusak token kata.

Keduanya digabung dengan :class:`~sklearn.pipeline.FeatureUnion`, sehingga satu
vektor fitur berisi konkatenasi kedua blok. **Urutan blok adalah kontrak**:
``word`` lebih dulu, baru ``char_wb``. Eksportir JSON dan ekstraktor di Dart
menghitung offset indeks dari urutan ini, jadi mengubahnya akan menggeser semua
indeks fitur dan membuat model salah membaca bobot.

Modul ini tidak mengubah aturan teks. Preprocessing tetap milik
`preprocessing.py`, yang harus identik dengan `IndonesianTextPreprocessor` di
aplikasi Flutter.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

#: Batas jumlah fitur per blok. Dipilih agar ukuran JSON model tetap wajar
#: untuk aset aplikasi; dimensi total tidak pernah melebihi jumlah keduanya.
WORD_MAX_FEATURES = 10000
CHAR_MAX_FEATURES = 20000

#: Rentang n-gram tiap blok.
WORD_NGRAM_RANGE = (1, 2)
CHAR_NGRAM_RANGE = (2, 5)

#: Nama blok sesuai urutan konkatenasi fitur. Jangan diubah (lihat docstring).
BLOCK_NAMES = ("word", "char_wb")

#: Bobot tiap blok di dalam union. Tiap `TfidfVectorizer` sudah menormalkan
#: vektornya ke L2 = 1, sehingga konkatenasi dua blok bernorma akar 2. Bobot
#: 1/akar(2) per blok membuat vektor gabungan kembali bernorma 1 — sama dengan
#: menormalkan hasil konkatenasi. Ini menjaga invarian yang dipegang aplikasi:
#: satu item selalu diwakili satu vektor satuan. Ekstraktor di Dart harus
#: melakukan hal yang sama (normalkan vektor gabungan, atau kalikan tiap blok
#: dengan bobot ini) agar skor model sama dengan saat latihan.
BLOCK_WEIGHT = 0.5**0.5


def build_features() -> FeatureUnion:
    """Bangun ekstraktor fitur union yang belum dilatih.

    ``min_df=1`` dipakai sengaja: dataset latih kecil dan n-gram hasil salah
    baca OCR yang muncul sekali pun berguna, jadi menyaringnya justru membuang
    sinyal yang dibutuhkan model.
    """
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=WORD_NGRAM_RANGE,
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=1,
                    max_features=WORD_MAX_FEATURES,
                ),
            ),
            (
                "char_wb",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=CHAR_NGRAM_RANGE,
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=1,
                    max_features=CHAR_MAX_FEATURES,
                ),
            ),
        ],
        transformer_weights={name: BLOCK_WEIGHT for name in BLOCK_NAMES},
    )


def export_feature_config(vectorizer: FeatureUnion) -> dict:
    """Ambil kosakata, IDF, dan bobot tiap blok dari union yang sudah dilatih.

    Hasilnya siap ditulis ke JSON model::

        {"word": {"vocabulary": {"mie": 0, ...}, "idf": [...], "weight": 0.707...},
         "char_wb": {"vocabulary": {" mi": 0, ...}, "idf": [...], "weight": 0.707...}}

    Nilai ``vocabulary`` sengaja dikonversi ke ``int`` Python (bukan ``int``
    numpy) agar bisa diserialisasi JSON, dan indeksnya selalu menunjuk ke posisi
    yang sama di daftar ``idf`` blok tersebut.

    ``weight`` dibaca dari ``transformer_weights`` milik union (default ``1.0``
    bila blok tidak diboboti) dan ikut diekspor supaya ekstraktor Dart bisa
    mereproduksi skor latihan: kalikan vektor L2-normal tiap blok dengan
    bobotnya sebelum digabung. Tanpa bobot ini, gabungan dua blok bernorma 1
    akan bernorma akar 2.
    """
    weights = vectorizer.transformer_weights or {}
    return {
        name: {
            "vocabulary": {
                key: int(value) for key, value in block.vocabulary_.items()
            },
            "idf": [float(value) for value in block.idf_],
            "weight": float(weights.get(name, 1.0)),
        }
        for name, block in vectorizer.transformer_list
    }
