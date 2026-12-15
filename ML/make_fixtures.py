"""Bangkitkan fixture yang dipakai uji Dart, dari model produksi.

Menghasilkan empat berkas:

1. ``smart_receipt/assets/eval_dataset_dummy.json``
   ``{"_comment": ..., "samples": [{raw, kategori, categoryId}, ...]}`` —
   300 baris split **test** (belum pernah dilihat model), berimbang per label.
   ``categoryId`` adalah id kategori aplikasi yang diturunkan dari label model
   lewat ``label_to_category_id`` artefak, jadi ia adalah kebenaran dasar yang
   dibandingkan uji gate akurasi.

2. ``smart_receipt/test/fixtures/preprocessing_parity.json``
   ``{"_comment": ..., "cases": [{raw, expected}, ...]}`` — pasangan (teks
   mentah, hasil ``TextPreprocessor.normalize``). Uji Dart gagal bila
   ``IndonesianTextPreprocessor`` menyimpang dari versi Python.

3. ``smart_receipt/test/fixtures/model_parity_predictions.json``
   ``{"_comment": ..., "cases": [{raw, source, topLabel, categoryId,
   confidence, needsReview}, ...]}`` — keluaran **orkestrator**
   ``ItemClassifier.classify`` versi Python, bukan hanya model: normalisasi ->
   katalog -> model -> fallback. ``export_linear.replay`` adalah oracle model
   dan ``catalog_lookup.CatalogMatcher`` oracle katalog; keduanya menerima teks
   **mentah** supaya masing-masing menormalkan tepat sekali, persis seperti
   ``ItemClassifier`` di Dart (yang menormalkan sekali lalu memberi teks
   ternormalisasi ke katalog dan ekstraktor fitur).

4. ``smart_receipt/test/fixtures/review_gate.json``
   ``{"_comment": ..., "split": "val", "n": ..., "threshold": ...,
   "coverage": ..., "accepted_accuracy": ..., "accuracy": ...}`` — gate rencana
   ("cakupan otomatis >= 0,60 dengan akurasi item diterima >= 0,92 **pada data
   validasi**") diukur pada split ``val``.

   **Model pengukurnya dilatih ulang dari train saja** (``fit_eval_model``,
   seed=1 — resep metrik yang sama dengan ``train_real_model.py``). Artefak yang
   dikirim tidak bisa dipakai untuk gate ini: ia dilatih pada train **+ val**,
   jadi mengevaluasinya di val mengukur hafalan, bukan generalisasi. Angka
   in-sample artefak tetap dicatat di kunci ``shipped_artifact_in_sample`` agar
   kedua angka tidak pernah tertukar.

   Jalur keputusan sama dengan orkestrator: normalisasi -> katalog -> model ->
   fallback, dengan ``replay`` pada payload model evaluasi. Katalog **dipakai**
   (``catalog_applied: true``), sehingga angkanya mencerminkan orkestrator yang
   dikirim, bukan model telanjang.

5. ``smart_receipt/test/fixtures/cord_eval.json``
   ``{"_comment": ..., "artifact_sha256": ..., "expected_accuracy": ...,
   "cases": [{raw, label, categoryId}, ...]}`` — 182 baris **CORD test asli**
   (``real_struk_indonesia.csv``) setelah dibersihkan persis seperti jalur
   ``train_real_model.py --real-test``. Inilah satu-satunya gerbang otomatis
   untuk lantai rencana "akurasi 9 kategori pada 182 item CORD test >= 0,78";
   tanpa berkas ini lantai itu hanya tercatat di dokumen.

Jalankan setelah ``train_real_model.py``::

    python make_fixtures.py

``--only-preprocessing`` hanya menulis berkas (2), tanpa memuat model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import training as T
from catalog_lookup import CatalogMatcher
from export_linear import export_linear_model, replay
from preprocessing import TextPreprocessor

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
APP = PROJECT / "smart_receipt"

#: Sumber kebenaran artefak model. Aplikasi hanya menerima `.bin` + `.tflite`
#: hasil ekspor dari berkas ini; fixture paritas harus mendeskripsikan bobot
#: yang sama persis, jadi skrip ini membaca sumber di ``ML/``.
MODEL_JSON = HERE / "model_kategori_linear.json"
CATALOG_JSON = APP / "assets" / "katalog_produk.json"
BASE_CSV = HERE / "Dataset_SmartReceipt_Sintetis.csv"

#: Masukan latih untuk **model evaluasi** (bukan artefak). Resepnya harus sama
#: dengan `train_real_model.py` agar gate validasi mereproduksi angka Task 4.
CATALOG_TRAIN_CSV = HERE / "Dataset_Katalog_Indonesia_Sintetis_v1.csv"
REAL_TRAIN_CSV = HERE / "real_struk_train.csv"

#: Set uji CORD asli. Dimuat lewat jalur yang sama dengan
#: ``train_real_model.py --real-test``: ``load_csv`` -> ``T.prepare``, lalu
#: baris yang teks mentahnya juga ada di ``real_struk_train.csv`` dibuang.
CORD_TEST_CSV = HERE / "real_struk_indonesia.csv"

EVAL_ASSET = APP / "assets" / "eval_dataset_dummy.json"
REVIEW_GATE_FIXTURE = APP / "test" / "fixtures" / "review_gate.json"
CORD_EVAL_FIXTURE = APP / "test" / "fixtures" / "cord_eval.json"
FIXTURES = APP / "test" / "fixtures"

EVAL_SAMPLES = 300
PARITY_SAMPLES = 300

#: Teks yang sengaja menabrak cabang normalisasi yang jarang (atau tidak pernah)
#: muncul di sampel acak split test: collapse huruf berulang, aturan singkatan
#: multi-kata, pola mata uang, karakter unicode mirip, token kembar, spasi/tab/
#: newline berlebih, hasil kosong, dan satuan telanjang. Tanpa blok ini fixture
#: paritas tidak akan menangkap regresi pada cabang-cabang tersebut.
#:
#: `expected` tetap dihitung `TextPreprocessor().normalize(...)` saat pembangkitan
#: — jangan pernah menulis hasilnya dengan tangan.
ADVERSARIAL_RAW = [
    "Lifebuoy Sabun", "SABUN LIFEBUOY", "Aquaaa Sabun", "AQUAAAA",
    "Rp 15.000 Sabun", "Rp. 25.500,00", "  Sabun   Lifebuoy  ",
    "SABUN\tLIFEBUOY", "SABUN\nLIFEBUOY", "2×3 Indomie", "Café Sabun",
    "Sabun 2 papan", "SABUN 1 PCS", "KAPAL API", "Mamy Poko",
    "Aqua Galon", "Teh Botol Sosro", "SUNLIGHT CAIR", "TOKEN LISTRIK",
    "Powerbank 10000 mah", "Paracetamol 500 mg", "...", "Sabun — Lifebuoy",
    "“Sabun”", "sabun sabun", "***",
]

#: Kasus adversarial untuk fixture paritas **orkestrator** (bukan sekadar
#: normalisasi). Setiap baris menyentuh cabang keputusan yang berbeda:
#:
#: * ``''``/``'***'``/``'   '``/``'12345'``/emoji -> fallback (normalisasi kosong),
#: * ``'BERAS RAMOS 5KG'``/``'TEH KOTAK'``/``'PLASTIK 25'``/``'aqua club 600ml'``
#:   -> jalur katalog (exact),
#: * ``'AQUA 600ML'``/``'mie instan goreng'``/``'SEPATU SNEAKERS'``/``'kapal api'``
#:   -> jalur model (tanpa hit katalog),
#: * ``'xyzzy'`` -> model dengan confidence di bawah ambang (needsReview true),
#: * tab/newline, nominal rupiah, singkatan, 500 karakter, dan unicode -> tepi
#:   normalisasi + ekstraktor fitur.
#:
#: Blok fuzzy (tier ketiga katalog, skor 0,8). Sampel acak tidak pernah
#: menyentuhnya — seluruh hit katalog dari 300 baris adalah exact/token-set —
#: sehingga tanpa blok ini cabang fuzzy tidak punya bukti paritas sama sekali:
#:
#: * ``'bim0li'`` -> **hit fuzzy**: satu token, 6 huruf, jarak edit 1 dari entri
#:   katalog ``'bimoli'`` (salah baca OCR ``o`` -> ``0``). Skor 0,8.
#: * ``'mie instan goreng extra'`` -> **gerbang sisi kueri**: kueri multi-token
#:   tidak boleh masuk tier fuzzy, jadi jatuh ke model.
#: * ``'wipoll'`` -> **gerbang sisi entri**: kueri satu token 6 huruf yang jarak
#:   editnya 1 dari entri ``'wipol'`` (5 huruf), tetapi entri < 6 huruf tidak
#:   pernah menjadi kandidat fuzzy, jadi tidak ada hit.
#: * ``'sabunn'`` -> negatif: tidak ada entri ``'sabun'`` di katalog (hanya
#:   ``'sabun <merek>'`` multi-token), jadi tidak ada kandidat jarak 1.
#: * ``'indomiee'`` -> negatif: tidak ada entri ``'indomie'``, jadi tier fuzzy
#:   bukan korektor ejaan umum; kueri jatuh ke model.
#:
#: Dedup berdasarkan ``raw`` terhadap 300 sampel supaya tidak ada baris ganda.
PARITY_ADVERSARIAL_RAW = [
    "",
    "***",
    "   ",
    "12345",
    "AQUA 600ML",
    "BERAS RAMOS 5KG",
    "TEH KOTAK",
    "PLASTIK 25",
    "mie instan goreng",
    "SEPATU SNEAKERS",
    "🛒🧾💸",
    ("mie instan goreng " * 32)[:500],
    "SABUN\tLIFEBUOY\n2 pcs",
    "Rp 15.000 Sabun",
    "INDOMIE GR RENDANG 9",
    "bulgogi rice premium",
    "xyzzy",
    "aqua club 600ml",
    "sabun lifebuoy",
    "kapal api",
    # Blok fuzzy (tier ketiga katalog): hit 0,8 + dua gerbang + dua negatif.
    "bim0li",
    "mie instan goreng extra",
    "wipoll",
    "sabunn",
    "indomiee",
]


# ---------------------------------------------------------------------------
# Oracle orkestrator (padanan `ItemClassifier.classify` di Dart)
# ---------------------------------------------------------------------------
def _argmax(values) -> int:
    """Indeks nilai terbesar; seri dipecah oleh indeks terkecil.

    Sama dengan ``numpy.argmax`` dan dengan pengurutan Dart di
    ``ItemClassifier._predictionFromProbabilities`` yang memecah seri menurut
    indeks kelas.
    """
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


def _case(
    raw: str,
    source: str,
    top_label: str,
    category_id: int,
    confidence: float,
    needs_review: bool,
) -> dict:
    """Satu kasus paritas dengan urutan kunci yang stabil di berkas."""
    return {
        "raw": raw,
        "source": source,
        "topLabel": top_label,
        "categoryId": int(category_id),
        "confidence": float(confidence),
        "needsReview": bool(needs_review),
    }


def classify_expected(
    payload: dict,
    preprocessor: TextPreprocessor,
    catalog: CatalogMatcher,
    raw: str,
) -> dict:
    """Tiru ``ItemClassifier.classify`` memakai oracle Python.

    Urutannya **persis** sama dengan Dart:

    1. normalisasi sekali — kosong berarti fallback,
    2. katalog (``CatalogMatcher.match``, yang menormalkan sendiri),
    3. model (``export_linear.replay``, yang juga menormalkan sendiri),
    4. tidak ada yang siap -> fallback.

    ``raw`` diteruskan apa adanya ke katalog dan model; **jangan** menormalkan
    lebih dulu lalu memberi hasilnya ke keduanya, karena itu menormalkan dua
    kali dan bisa menyimpang dari Dart.
    """
    fallback_label = payload.get("fallback_label", "Perlu Review")
    label_to_category_id = payload.get("label_to_category_id", {})
    normalized = preprocessor.normalize(raw)
    if not normalized:
        return _case(raw, "fallback", fallback_label, 9, 0.0, True)

    hit = catalog.match(raw)
    if hit is not None:
        label, category_id, score = hit
        return _case(raw, "catalog", label, category_id, score, False)

    probabilities = replay(payload, raw)
    top = _argmax(probabilities)
    top_label = payload["classes"][top]
    confidence = float(probabilities[top])
    category_id = int(label_to_category_id.get(top_label, 9))
    needs_review = confidence < float(payload["review_threshold"])
    return _case(raw, "model", top_label, category_id, confidence, needs_review)


def _split_metrics(
    predictions: list[dict],
    truth_ids: list[int],
    true_labels: list[str] | None = None,
) -> dict:
    """Akurasi, cakupan, dan akurasi-diterima untuk satu daftar prediksi.

    ``coverage`` = porsi yang **tidak** ditandai review; ``accepted_accuracy``
    dihitung hanya atas item yang diterima, sama seperti gate di Dart dan
    ``training.review_report``.

    Bila ``true_labels`` diberikan, metrik ruang 15 label ikut dihitung
    (``accuracy_15``/``accepted_accuracy_15``) supaya angka fixture bisa
    ditelusuri ke laporan Task 4, yang mengukur di ruang itu.
    """
    total = len(predictions)
    if total == 0:
        raise ValueError("tidak ada baris untuk diukur")
    if len(truth_ids) != total:
        raise ValueError(f"panjang truth {len(truth_ids)} != prediksi {total}")
    if true_labels is not None and len(true_labels) != total:
        raise ValueError(f"panjang label {len(true_labels)} != prediksi {total}")

    correct = sum(
        1 for p, t in zip(predictions, truth_ids) if p["categoryId"] == t
    )
    accepted = [
        (p, t) for p, t in zip(predictions, truth_ids) if not p["needsReview"]
    ]
    accepted_correct = sum(1 for p, t in accepted if p["categoryId"] == t)

    metrics = {
        "accuracy": correct / total,
        "coverage": len(accepted) / total,
        "accepted_accuracy": (
            accepted_correct / len(accepted) if accepted else 0.0
        ),
        "sources": dict(Counter(p["source"] for p in predictions)),
    }

    if true_labels is not None:
        correct_15 = sum(
            1 for p, label in zip(predictions, true_labels) if p["topLabel"] == label
        )
        accepted_15 = [
            (p, label)
            for p, label in zip(predictions, true_labels)
            if not p["needsReview"]
        ]
        accepted_correct_15 = sum(
            1 for p, label in accepted_15 if p["topLabel"] == label
        )
        metrics["accuracy_15"] = correct_15 / total
        metrics["accepted_accuracy_15"] = (
            accepted_correct_15 / len(accepted_15) if accepted_15 else 0.0
        )

    return metrics


def _macro_f1_over_union(gold: list[int], predicted: list[int]) -> float:
    """Macro-F1 atas gabungan label gold+prediksi (definisi sklearn default).

    Sklearn menghitung ``f1_score(..., average='macro')`` tanpa argumen
    ``labels`` atas union label yang muncul di gold **dan** prediksi. Uji Dart
    mengimplementasikan definisi yang sama; angka ini dicatat di fixture supaya
    keduanya tidak bisa menyimpang tanpa uji merah.

    Kategori yang tidak pernah muncul di gold maupun prediksi tidak dihitung
    (F1-nya tidak terdefinisi). Definisi "kesembilan kategori" yang dipakai
    lantai rencana berbeda — lihat ``hasil_gate_akhir.json``.
    """
    labels = sorted(set(gold) | set(predicted))
    if not labels:
        return 0.0
    total = 0.0
    for label in labels:
        true_positive = sum(
            1 for g, p in zip(gold, predicted) if g == label and p == label
        )
        false_positive = sum(
            1 for g, p in zip(gold, predicted) if g != label and p == label
        )
        false_negative = sum(
            1 for g, p in zip(gold, predicted) if g == label and p != label
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        total += (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return total / len(labels)


# ---------------------------------------------------------------------------
def build_eval_dataset(test: pd.DataFrame) -> list[dict]:
    """Ambil sampel berimbang per label dari split test."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in test.itertuples(index=False):
        grouped[row.kategori].append({"text": row.receipt_text, "label": row.kategori})

    quota = max(1, EVAL_SAMPLES // max(1, len(grouped)))
    samples: list[dict] = []
    for label in sorted(grouped):
        samples.extend(grouped[label][:quota])
    # Isi sisa kuota dari label yang masih punya stok.
    if len(samples) < EVAL_SAMPLES:
        used = {id(s) for s in samples}
        for label in sorted(grouped):
            for sample in grouped[label][quota:]:
                if len(samples) >= EVAL_SAMPLES:
                    break
                if id(sample) not in used:
                    samples.append(sample)
    return samples[:EVAL_SAMPLES]


def write_preprocessing_fixture(
    preprocessor: TextPreprocessor, rows: list[dict]
) -> None:
    """Tulis `preprocessing_parity.json` saja, tanpa memuat model."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    preprocessing_rows = [
        {"raw": row["text"], "expected": preprocessor.normalize(row["text"])}
        for row in rows
    ]

    # Blok adversarial: dedup berdasarkan `raw` (sampel menang) supaya uji Dart
    # bisa menuntut tidak ada `raw` ganda.
    seen = {row["raw"] for row in preprocessing_rows}
    for raw in ADVERSARIAL_RAW:
        if raw in seen:
            continue
        seen.add(raw)
        preprocessing_rows.append(
            {"raw": raw, "expected": preprocessor.normalize(raw)}
        )

    (FIXTURES / "preprocessing_parity.json").write_text(
        json.dumps(
            {
                "_comment": (
                    "Dibangkitkan ML/make_fixtures.py. `expected` berasal dari "
                    "ML/preprocessing.py; Dart wajib menghasilkan string identik. "
                    "Baris terakhir adalah kasus adversarial untuk cabang "
                    "normalisasi yang jarang muncul di sampel acak."
                ),
                "cases": preprocessing_rows,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    adversarial = len(preprocessing_rows) - len(rows)
    print(
        f"preprocessing_parity.json: {len(preprocessing_rows)} kasus "
        f"({len(rows)} sampel + {adversarial} adversarial)"
    )


def _assert_empty_vector_always_reviewed(payload: dict) -> None:
    """Pastikan aturan ``!hasFeatures`` Dart tidak bisa mengubah hasil.

    ``ItemClassifier`` menandai review bila vektor fitur kosong **atau**
    confidence di bawah ambang, sedangkan oracle di sini hanya memakai ambang.
    Keduanya identik selama ``softmax(intercept)`` top-1 selalu di bawah ambang
    (vektor kosong -> skor = intercept). Assertion ini menjaga invarian itu bila
    artefak diganti, alih-alih membiarkan fixture diam-diam menyimpang.
    """
    intercept = [float(value) for value in payload["intercept"]]
    top = max(intercept)
    exps = [math.exp(value - top) for value in intercept]
    peak = max(exps) / sum(exps)
    threshold = float(payload["review_threshold"])
    if peak >= threshold:
        raise AssertionError(
            "softmax(intercept) top-1 = "
            f"{peak:.6f} >= review_threshold {threshold:.6f}: aturan "
            "!hasFeatures di Dart bisa berbeda dari oracle; tangani eksplisit"
        )


def _fit_eval_model_payload(
    preprocessor: TextPreprocessor,
    shipped_payload: dict,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:
    """Latih ulang **model evaluasi** (train saja) dan ekspor ke payload JSON.

    Resepnya disalin dari ``train_real_model.py``: ``fit_eval_model`` pada
    ``train`` + baris katalog, produk val/test dikecualikan, seed=1, augmentasi
    bawaan. Tanpa ini gate validasi tidak bisa diukur: artefak produksi dilatih
    pada train **+ val**, sehingga val adalah data latih bagi artefak itu.

    Payload ditulis ke direktori sementara lalu dikembalikan; tidak ada berkas
    artefak yang disentuh. Ambang review yang dipakai adalah ambang artefak yang
    dikirim, jadi kedua payload memakai angka yang sama.
    """
    # Impor lokal: hanya jalur gate yang butuh sklearn/joblib, sehingga
    # `--only-preprocessing` tetap ringan dan bebas dependensi model.
    from train_real_model import load_csv

    catalog_training = load_csv(CATALOG_TRAIN_CSV, preprocessor)
    real_train = load_csv(REAL_TRAIN_CSV, preprocessor)

    held_out: set[str] = set()
    for frame in (val, test):
        if "nama_produk" in frame.columns:
            held_out |= set(frame["nama_produk"])

    model = T.fit_eval_model(
        train,
        catalog_training,
        preprocessor,
        held_out_products=held_out,
        params=dict(T.DEFAULT_PARAMS),
        n_noisy=T.DEFAULT_NOISE_COPIES,
        seed=1,
        real_train=real_train,
        real_noise_copies=T.DEFAULT_REAL_NOISE_COPIES,
    )
    with tempfile.TemporaryDirectory() as tmp:
        payload = export_linear_model(
            model,
            Path(tmp) / "eval_model.json",
            float(shipped_payload["review_threshold"]),
        )
    return payload


def write_review_gate_fixture(
    preprocessor: TextPreprocessor,
    shipped_payload: dict,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:
    """Tulis ``review_gate.json``: gate rencana diukur pada split **val**.

    Dua pengukuran, sengaja dipisah agar tidak pernah tertukar:

    * **top-level** — model evaluasi (train saja) dievaluasi pada val, lewat
      jalur orkestrator yang sama dengan Dart (normalisasi -> katalog -> model
      -> fallback). Inilah angka gate rencana.
    * **shipped_artifact_in_sample** — artefak yang dikirim dievaluasi pada val.
      Angka ini tinggi karena val ikut dilatih; ia bukan gate, hanya penanda
      bahwa artefak+ambang masih berperilaku sama pada data yang ia lihat.
    """
    eval_payload = _fit_eval_model_payload(
        preprocessor, shipped_payload, train, val, test
    )
    if eval_payload["review_threshold"] != shipped_payload["review_threshold"]:
        raise AssertionError(
            "ambang model evaluasi "
            f"{eval_payload['review_threshold']} != ambang artefak "
            f"{shipped_payload['review_threshold']}"
        )
    if (
        eval_payload["label_to_category_id"]
        != shipped_payload["label_to_category_id"]
    ):
        raise AssertionError(
            "label_to_category_id model evaluasi berbeda dari artefak; gate "
            "validasi tidak akan sebanding dengan uji aset"
        )

    catalog = CatalogMatcher(CATALOG_JSON, preprocessor)
    raws = [str(value) for value in val["receipt_text"]]
    true_labels = [str(value) for value in val["kategori"]]
    truth_ids = [
        int(shipped_payload["label_to_category_id"].get(label, 9))
        for label in true_labels
    ]

    out_of_sample = _split_metrics(
        [
            classify_expected(eval_payload, preprocessor, catalog, raw)
            for raw in raws
        ],
        truth_ids,
        true_labels,
    )
    in_sample = _split_metrics(
        [
            classify_expected(shipped_payload, preprocessor, catalog, raw)
            for raw in raws
        ],
        truth_ids,
        true_labels,
    )

    fixture = {
        "_comment": (
            "Gate rencana pada split VALIDASI (bukan test): cakupan otomatis "
            ">= 0,60 dengan akurasi item diterima >= 0,92. Angka top-level "
            "diukur dengan MODEL EVALUASI yang dilatih ulang dari train saja "
            "(fit_eval_model, seed=1, resep train_real_model.py), karena "
            "artefak yang dikirim dilatih pada train+val sehingga val adalah "
            "data latihnya. Jalur keputusan = orkestrator yang dikirim: "
            "normalisasi -> katalog -> model -> fallback; katalog DIPAKAI "
            "(catalog_applied=true). Top-level ada di ruang 9 kategori "
            "aplikasi (sama dengan uji aset); label_space_15 adalah angka yang "
            "sama di ruang 15 label, ruang yang dipakai laporan Task 4. "
            "shipped_artifact_in_sample adalah artefak kiriman pada val "
            "(in-sample) — BUKAN gate, dicatat supaya kedua angka tidak "
            "tertukar. Dibangkitkan ML/make_fixtures.py."
        ),
        "split": "val",
        "n": len(truth_ids),
        "threshold": float(shipped_payload["review_threshold"]),
        "coverage": out_of_sample["coverage"],
        "accepted_accuracy": out_of_sample["accepted_accuracy"],
        "accuracy": out_of_sample["accuracy"],
        "catalog_applied": True,
        "label_space": "9 kategori aplikasi (categoryId)",
        "sources": out_of_sample["sources"],
        "label_space_15": {
            "accuracy": out_of_sample["accuracy_15"],
            "accepted_accuracy": out_of_sample["accepted_accuracy_15"],
        },
        "shipped_artifact_in_sample": {
            "accuracy": in_sample["accuracy"],
            "coverage": in_sample["coverage"],
            "accepted_accuracy": in_sample["accepted_accuracy"],
            "accuracy_15": in_sample["accuracy_15"],
            "accepted_accuracy_15": in_sample["accepted_accuracy_15"],
            "note": (
                "val ikut dilatih pada artefak produksi; angka ini mengukur "
                "hafalan, bukan generalisasi, dan tidak boleh dipakai sebagai "
                "gate"
            ),
        },
    }
    REVIEW_GATE_FIXTURE.write_text(
        json.dumps(fixture, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        f"review_gate.json: split=val n={len(truth_ids)} "
        f"coverage={out_of_sample['coverage']:.4f} "
        f"accepted_accuracy={out_of_sample['accepted_accuracy']:.4f} "
        f"accuracy={out_of_sample['accuracy']:.4f} "
        f"sources={out_of_sample['sources']}"
    )
    print(
        "  (ruang 15 label: "
        f"accepted_accuracy={out_of_sample['accepted_accuracy_15']:.4f}; "
        "artefak in-sample pada val: "
        f"coverage={in_sample['coverage']:.4f} "
        f"accepted_accuracy={in_sample['accepted_accuracy']:.4f})"
    )
    return fixture


def write_cord_eval_fixture(
    preprocessor: TextPreprocessor,
    payload: dict,
    catalog: CatalogMatcher,
) -> dict:
    """Tulis ``cord_eval.json``: 182 baris CORD test asli untuk gate akurasi.

    Pemuatan menyalin jalur ``train_real_model.py --real-test``:

    1. ``load_csv`` (buang baris kosong / kategori kosong, normalisasi tidak
       kosong),
    2. ``T.prepare`` (tambah kolom ``text`` ternormalisasi),
    3. buang baris yang **teks mentahnya** juga ada di ``real_struk_train.csv``.

    Langkah 3 penting: CORD test dan CORD train berasal dari sumber yang sama,
    dan duplikat verbatim akan menaikkan akurasi tanpa mengukur generalisasi.
    Setelah ketiganya, ukuran yang diharapkan adalah **182 baris**.

    ``expected_*`` dihitung dari **orkestrator kiriman** (normalisasi -> katalog
    -> model -> fallback), jalur yang sama dengan ``ItemClassifier`` di Dart.
    Uji Dart menghitung ulang angka itu dan menuntut selisihnya <= 1e-6, jadi
    fixture basi (mis. model diekspor ulang tanpa regenerasi) langsung gagal.
    """
    # Impor lokal supaya `--only-preprocessing` tidak menarik sklearn.
    from train_real_model import load_csv

    cord = T.prepare(load_csv(CORD_TEST_CSV, preprocessor), preprocessor)
    train_texts = set(load_csv(REAL_TRAIN_CSV, preprocessor)["receipt_text"])
    cord = cord[~cord["receipt_text"].isin(train_texts)].reset_index(drop=True)

    label_to_category_id = {
        str(label): int(value)
        for label, value in payload["label_to_category_id"].items()
    }
    cases: list[dict] = []
    truth_ids: list[int] = []
    for row in cord.itertuples(index=False):
        raw = str(row.receipt_text)
        label = str(row.kategori)
        category_id = int(label_to_category_id.get(label, 9))
        cases.append(
            {"raw": raw, "label": label, "categoryId": category_id}
        )
        truth_ids.append(category_id)

    predictions = [
        classify_expected(payload, preprocessor, catalog, case["raw"])
        for case in cases
    ]
    predicted_ids = [int(prediction["categoryId"]) for prediction in predictions]
    correct = sum(
        1 for predicted, truth in zip(predicted_ids, truth_ids) if predicted == truth
    )
    accepted = [
        (predicted, truth)
        for predicted, truth, prediction in zip(
            predicted_ids, truth_ids, predictions
        )
        if not prediction["needsReview"]
    ]
    accepted_correct = sum(
        1 for predicted, truth in accepted if predicted == truth
    )

    fixture = {
        "_comment": (
            "Set uji CORD asli (real_struk_indonesia.csv) dikurangi baris yang "
            "teksnya juga ada di real_struk_train.csv. Dibangkitkan "
            "ML/make_fixtures.py. `categoryId` adalah id kategori aplikasi "
            "hasil pemetaan LABEL_TO_CATEGORY_ID. `expected_*` dihitung dengan "
            "jalur orkestrator kiriman (normalisasi -> katalog -> model -> "
            "fallback, katalog DIPAKAI); uji Dart menghitung ulang dan "
            "menuntut selisih <= 1e-6. `expected_macro_f1_9` memakai definisi "
            "sklearn default: macro atas gabungan label gold+prediksi (di set "
            "ini union = 9 kategori aplikasi). `artifact_sha256` dicatat untuk "
            "provenance; uji Dart tidak menghashtnya karena tidak boleh "
            "menambah dependensi — `expected_accuracy` yang menjadi penjaga "
            "fixture basi. Angka artefak TANPA katalog: akurasi 0,8022, "
            "macro-F1-9 0,3931, cakupan 0,7363, akurasi diterima 0,9179."
        ),
        "artifact_sha256": hashlib.sha256(MODEL_JSON.read_bytes()).hexdigest(),
        "expected_accuracy": correct / len(cases),
        "expected_review_coverage": len(accepted) / len(cases),
        "expected_accepted_accuracy": (
            accepted_correct / len(accepted) if accepted else 0.0
        ),
        "expected_macro_f1_9": _macro_f1_over_union(truth_ids, predicted_ids),
        "cases": cases,
    }
    CORD_EVAL_FIXTURE.write_text(
        json.dumps(fixture, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        f"cord_eval.json: n={len(cases)} "
        f"accuracy={fixture['expected_accuracy']:.4f} "
        f"coverage={fixture['expected_review_coverage']:.4f} "
        f"accepted_accuracy={fixture['expected_accepted_accuracy']:.4f} "
        f"macro_f1_9={fixture['expected_macro_f1_9']:.4f}"
    )
    if len(cases) != 182:
        print(
            f"  PERINGATAN: n={len(cases)}, bukan 182; uji Dart menuntut 182. "
            "Periksa real_struk_indonesia.csv / real_struk_train.csv."
        )
    return fixture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only-preprocessing",
        action="store_true",
        help="hanya tulis test/fixtures/preprocessing_parity.json (tanpa memuat model)",
    )
    args = parser.parse_args()

    preprocessor = TextPreprocessor()

    base = pd.read_csv(BASE_CSV).dropna(subset=["receipt_text", "kategori"])
    train, val, test = T.split_dataset(base, preprocessor)
    samples = build_eval_dataset(test)

    if args.only_preprocessing:
        write_preprocessing_fixture(preprocessor, samples[:PARITY_SAMPLES])
        return

    payload = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    catalog = CatalogMatcher(CATALOG_JSON, preprocessor)
    _assert_empty_vector_always_reviewed(payload)

    label_to_category_id = {
        str(label): int(value)
        for label, value in payload["label_to_category_id"].items()
    }

    # --- 1. Dataset evaluasi aplikasi --------------------------------------
    eval_samples = [
        {
            "raw": sample["text"],
            "kategori": sample["label"],
            "categoryId": label_to_category_id.get(sample["label"], 9),
        }
        for sample in samples
    ]
    EVAL_ASSET.write_text(
        json.dumps(
            {
                "_comment": (
                    "Data evaluasi gate akurasi aset. Diambil dari split TEST "
                    "Dataset_SmartReceipt_Sintetis.csv (produk tidak pernah "
                    "dilihat model, duplikat verbatim terhadap train sudah "
                    "dibuang), berimbang per label. `raw` adalah teks MENTAH "
                    "seperti keluaran OCR; aplikasi menormalkannya sendiri "
                    "sebelum memprediksi. `categoryId` adalah kebenaran dasar: "
                    "id kategori aplikasi dari `label_to_category_id` artefak "
                    "model. Dibangkitkan oleh ML/make_fixtures.py."
                ),
                "samples": eval_samples,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{EVAL_ASSET.relative_to(PROJECT)}: {len(eval_samples)} sampel")

    # --- 2. Fixture paritas preprocessing ---------------------------------
    parity_rows = samples[:PARITY_SAMPLES]
    write_preprocessing_fixture(preprocessor, parity_rows)

    # --- 3. Fixture paritas orkestrator -----------------------------------
    prediction_rows: list[dict] = []
    seen_raw: set[str] = set()
    for row in parity_rows:
        raw = row["text"]
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        prediction_rows.append(
            classify_expected(payload, preprocessor, catalog, raw)
        )
    sampled_count = len(prediction_rows)
    for raw in PARITY_ADVERSARIAL_RAW:
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        prediction_rows.append(
            classify_expected(payload, preprocessor, catalog, raw)
        )

    (FIXTURES / "model_parity_predictions.json").write_text(
        json.dumps(
            {
                "_comment": (
                    "Dibangkitkan ML/make_fixtures.py dari aset yang dikirim "
                    "(model_kategori_linear.json + katalog_produk.json). Tiap "
                    "kasus adalah keluaran LENGKAP ItemClassifier.classify: "
                    "normalisasi -> katalog -> model -> fallback. `source` "
                    "adalah catalog|model|fallback; `confidence` adalah skor "
                    "katalog atau probabilitas softmax top-1; `needsReview` "
                    "mengikuti ambang review artefak. Dart wajib mencocokkan "
                    "kelima medan, bukan hanya label."
                ),
                "cases": prediction_rows,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"model_parity_predictions.json: {len(prediction_rows)} kasus "
        f"({sampled_count} sampel + {len(prediction_rows) - sampled_count} adversarial)"
    )

    # --- 4. Gate rencana pada split validasi ------------------------------
    write_review_gate_fixture(preprocessor, payload, train, val, test)

    # --- 5. Gate akurasi pada set uji CORD asli ---------------------------
    write_cord_eval_fixture(preprocessor, payload, catalog)

    # --- Ringkasan set uji (regresi, bukan gate rencana) -------------------
    predictions = [
        classify_expected(payload, preprocessor, catalog, sample["raw"])
        for sample in eval_samples
    ]
    correct = sum(
        1
        for prediction, sample in zip(predictions, eval_samples)
        if prediction["categoryId"] == sample["categoryId"]
    )
    accepted = [
        (prediction, sample)
        for prediction, sample in zip(predictions, eval_samples)
        if not prediction["needsReview"]
    ]
    accepted_correct = sum(
        1
        for prediction, sample in accepted
        if prediction["categoryId"] == sample["categoryId"]
    )
    total = len(eval_samples)
    print(
        f"set uji (regresi): accuracy={correct}/{total}={correct / total:.1%} "
        f"coverage={len(accepted)}/{total}={len(accepted) / total:.1%} "
        f"accuracy_accepted={accepted_correct}/{len(accepted)}="
        f"{(accepted_correct / len(accepted) if accepted else 0.0):.1%}"
    )
    print("source distribution:", dict(Counter(p["source"] for p in predictions)))
    print("label distribution:", dict(Counter(s["kategori"] for s in eval_samples)))

    # --- 6. Fixture paritas TFLite ----------------------------------------
    write_tflite_parity_fixture(payload, eval_samples)


def write_tflite_parity_fixture(payload: dict, samples: list[dict]) -> None:
    """Tulis `tflite_parity.json`: input sparse + probabilitas replay.

    Dipakai `ml_item_classifier_test.dart` untuk membuktikan `LiteRtRunner`
    (jalur TFLite) menghasilkan distribusi yang sama dengan replay Python pada
    300 sampel yang sama.
    """
    cases = build_tflite_parity_cases(payload, samples)
    TFLITE_PARITY_FIXTURE.write_text(
        json.dumps(
            {
                "_comment": (
                    "Dibangkitkan ML/make_fixtures.py. `sparse_indices`/"
                    "`sparse_values` adalah vektor fitur global (word lalu "
                    "char_wb) yang harus diberikan ke interpreter TFLite; "
                    "`expected` adalah probabilitas replay JSON untuk kasus "
                    "yang sama. Dart wajib mencocokkan argmax dan "
                    "max|proba diff| <= 1e-4."
                ),
                "cases": cases,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"tflite_parity.json: {len(cases)} kasus")


# ---------------------------------------------------------------------------
# Fixture paritas TFLite
# ---------------------------------------------------------------------------
TFLITE_PARITY_FIXTURE = FIXTURES / "tflite_parity.json"


def build_tflite_parity_cases(payload: dict, samples: list[dict]) -> list[dict]:
    """Vektor fitur dense + probabilitas replay untuk tiap sampel eval.

    `dense` adalah input yang harus diberikan aplikasi ke interpreter TFLite
    (indeks fitur global, urutan word lalu char_wb). Dart menghitungnya lewat
    `FeatureExtractor`; kolom `sparse_indices`/`sparse_values` menampung versi
    renggangnya supaya fixture tidak membengkak menjadi 300×30.000 angka.
    """
    from export_linear import _tfidf_word, _tfidf_char_wb

    word_block = payload["blocks"]["word"]
    char_block = payload["blocks"]["char_wb"]
    word_size = len(word_block["idf"])
    cases: list[dict] = []
    for sample in samples:
        normalized = TextPreprocessor().normalize(sample["raw"])
        wv = _tfidf_word(word_block, normalized)
        cv = _tfidf_char_wb(char_block, normalized)
        x = np.zeros(word_size + len(char_block["idf"]), dtype=np.float32)
        for index, value in wv.items():
            x[index] = value * word_block["weight"]
        offset = word_size
        for index, value in cv.items():
            x[offset + index] = value * char_block["weight"]
        nonzero = np.nonzero(x)[0]
        probabilities = replay(payload, sample["raw"])
        cases.append(
            {
                "raw": sample["raw"],
                "sparse_indices": [int(i) for i in nonzero],
                "sparse_values": [round(float(x[i]), 8) for i in nonzero],
                "expected": [round(float(p), 8) for p in probabilities],
            }
        )
    return cases


if __name__ == "__main__":
    main()
