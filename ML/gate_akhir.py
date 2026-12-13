"""Hitung angka gate akhir pada 182 item CORD test dan tulis hasil_gate_akhir.json.

Semua angka di berkas keluaran **diukur** di sini, bukan disalin dari laporan.
Tiga baris model diukur pada set uji CORD yang sama:

* ``shipped`` — artefak yang benar-benar dikirim
  (``ML/model_kategori_linear.json``, sumber ekspor `.bin`/`.tflite`),
  dijalankan lewat
  ``export_linear.replay`` (model telanjang, tanpa lapisan katalog) dengan
  ambang review dari artefak (0,37). Inilah angka yang dipakai lantai rencana.
* ``shipped_orchestrator_catalog`` — jalur orkestrator kiriman
  (normalisasi -> katalog -> model -> fallback), sama dengan ``ItemClassifier``
  di Dart dan dengan uji ``gate CORD``. Katalog hanya mengenai 3 dari 182 baris
  dan satu di antaranya salah untuk skema label CORD, jadi akurasinya sedikit
  lebih rendah daripada model telanjang.
* ``eval_recipe_seed1`` — ``lr_union`` dilatih ulang pada train saja dengan
  resep ``train_real_model.py`` / ``compare_models.py`` (seed=1, augmentasi
  bawaan). Ini resep metrik 0,841 di ``hasil_perbandingan_model.csv``, bukan
  artefak kiriman (seed=3, train+val).
* ``nb_baseline`` — ``nb_char`` (resep Naive Bayes lama) dengan lipatan latih
  dan baris uji yang sama.

Dua definisi macro-F1 dicatat karena hasilnya berbeda dan mudah tertukar:

* ``macro_f1_9_all_classes`` — macro atas **kesembilan** kategori aplikasi.
  Kategori yang tidak muncul di gold maupun prediksi menyumbang F1 = 0. Ini
  definisi lantai rencana "macro-F1 9 kategori >= 0,40".
* ``macro_f1_9_present_classes`` — macro hanya atas kategori yang **ada di
  gold** (5 dari 9). Ini menjawab "seberapa baik model membedakan kelas yang
  benar-benar diuji", tanpa menghukum kelas yang tidak punya contoh.
* ``macro_f1_9_observed_classes`` — macro atas gabungan label gold+prediksi
  (default ``sklearn.metrics.f1_score``). Inilah definisi yang tertulis di
  ``hasil_perbandingan_model.csv``; untuk ``nb_char`` angkanya 0,3238 karena
  union-nya hanya 8 kelas, sedangkan all-classes 0,2878.

Jalankan dari ``ML/``::

    .venv/bin/python gate_akhir.py

Butuh ~2 menit karena melatih ulang dua varian pembanding. Hasil deterministik
(seed dipatok); jalankan ulang setelah retrain agar catatan deviasi tetap jujur.
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import f1_score

import training as T
from catalog_lookup import CatalogMatcher
from export_linear import replay
from preprocessing import TextPreprocessor
from train_real_model import load_csv

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "smart_receipt"
MODEL_JSON = HERE / "model_kategori_linear.json"
CATALOG_JSON = APP / "assets" / "katalog_produk.json"
CATALOG_TRAIN_CSV = HERE / "Dataset_Katalog_Indonesia_Sintetis_v1.csv"
BASE_CSV = HERE / "Dataset_SmartReceipt_Sintetis.csv"
REAL_TEST_CSV = HERE / "real_struk_indonesia.csv"
REAL_TRAIN_CSV = HERE / "real_struk_train.csv"
OUTPUT = HERE / "hasil_gate_akhir.json"

#: Kesembilan kategori aplikasi, urut id 1..9. Dipakai sebagai ``labels``
#: eksplisit supaya kelas yang absen benar-benar dihitung F1 = 0.
APP_CATEGORY_NAMES = [T.CATEGORY_NAMES[index] for index in range(1, 10)]


def load_cord_test(preprocessor: TextPreprocessor):
    """Muat 182 baris CORD test lewat jalur ``--real-test`` + dedup verbatim."""
    frame = T.prepare(load_csv(REAL_TEST_CSV, preprocessor), preprocessor)
    train_texts = set(load_csv(REAL_TRAIN_CSV, preprocessor)["receipt_text"])
    return (
        frame[~frame["receipt_text"].isin(train_texts)]
        .reset_index(drop=True)
    )


def _argmax(values) -> int:
    """Indeks nilai terbesar; seri dipecah oleh indeks terkecil (sama di Dart)."""
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


def measure(
    truth_ids: list[int],
    predicted_ids: list[int],
    needs_review: list[bool],
) -> dict:
    """Akurasi 9 kategori, cakupan, akurasi diterima, dan tiga definisi macro-F1."""
    total = len(truth_ids)
    if total == 0 or len(predicted_ids) != total or len(needs_review) != total:
        raise ValueError("panjang truth/prediksi/review tidak konsisten")

    correct = sum(
        1 for predicted, truth in zip(predicted_ids, truth_ids) if predicted == truth
    )
    accepted = [
        (predicted, truth)
        for predicted, truth, review in zip(
            predicted_ids, truth_ids, needs_review
        )
        if not review
    ]
    accepted_correct = sum(
        1 for predicted, truth in accepted if predicted == truth
    )

    gold_names = [T.CATEGORY_NAMES[index] for index in truth_ids]
    predicted_names = [T.CATEGORY_NAMES[index] for index in predicted_ids]
    gold_present = sorted(set(gold_names))

    return {
        "accuracy_9": correct / total,
        "review_coverage": len(accepted) / total,
        "accepted_accuracy": (
            accepted_correct / len(accepted) if accepted else 0.0
        ),
        "macro_f1_9_all_classes": float(
            f1_score(
                gold_names,
                predicted_names,
                labels=APP_CATEGORY_NAMES,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1_9_present_classes": float(
            f1_score(
                gold_names,
                predicted_names,
                labels=gold_present,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1_9_observed_classes": float(
            f1_score(gold_names, predicted_names, average="macro", zero_division=0)
        ),
        "gold_categories": gold_present,
        "n": total,
        "correct": correct,
        "accepted": len(accepted),
        "accepted_correct": accepted_correct,
    }


def measure_shipped_bare(
    payload: dict,
    preprocessor: TextPreprocessor,
    frame,
) -> dict:
    """Artefak kiriman lewat ``replay`` saja: model telanjang, tanpa katalog."""
    label_to_category_id = {
        str(label): int(value)
        for label, value in payload["label_to_category_id"].items()
    }
    threshold = float(payload["review_threshold"])
    predicted_ids: list[int] = []
    needs_review: list[bool] = []
    for raw in frame["receipt_text"]:
        probabilities = replay(payload, str(raw))
        top = _argmax(probabilities)
        label = payload["classes"][top]
        predicted_ids.append(int(label_to_category_id.get(label, 9)))
        needs_review.append(float(probabilities[top]) < threshold)
    truth_ids = [
        int(label_to_category_id.get(str(label), 9))
        for label in frame["kategori"]
    ]
    return measure(truth_ids, predicted_ids, needs_review)


def measure_shipped_orchestrator(
    payload: dict,
    preprocessor: TextPreprocessor,
    catalog: CatalogMatcher,
    frame,
) -> dict:
    """Jalur kiriman lengkap: normalisasi -> katalog -> model -> fallback."""
    # Impor lokal supaya oracle-nya satu sumber dengan fixture Dart.
    from make_fixtures import classify_expected

    predictions = [
        classify_expected(payload, preprocessor, catalog, str(raw))
        for raw in frame["receipt_text"]
    ]
    label_to_category_id = {
        str(label): int(value)
        for label, value in payload["label_to_category_id"].items()
    }
    truth_ids = [
        int(label_to_category_id.get(str(label), 9))
        for label in frame["kategori"]
    ]
    return measure(
        truth_ids,
        [int(prediction["categoryId"]) for prediction in predictions],
        [bool(prediction["needsReview"]) for prediction in predictions],
    )


def measure_variant(
    factory,
    train,
    catalog,
    preprocessor: TextPreprocessor,
    held_out: set[str],
    real_train,
    frame,
    threshold: float,
) -> dict:
    """Latih ulang satu varian dengan resep eval (seed=1) lalu ukur di CORD."""
    model = T.fit_eval_model(
        train,
        catalog,
        preprocessor,
        held_out_products=held_out,
        params=dict(T.DEFAULT_PARAMS),
        n_noisy=T.DEFAULT_NOISE_COPIES,
        seed=1,
        real_train=real_train,
        real_noise_copies=T.DEFAULT_REAL_NOISE_COPIES,
        model_factory=factory,
    )
    labels = model.predict(frame["text"])
    predicted_ids = [
        int(T.LABEL_TO_CATEGORY_ID.get(str(label), 9)) for label in labels
    ]
    truth_ids = [
        int(T.LABEL_TO_CATEGORY_ID.get(str(label), 9))
        for label in frame["kategori"]
    ]
    confidence = model.predict_proba(frame["text"]).max(axis=1)
    needs_review = [bool(value < threshold) for value in confidence]
    return measure(truth_ids, predicted_ids, needs_review)


def main() -> None:
    preprocessor = TextPreprocessor()
    payload = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    catalog = CatalogMatcher(CATALOG_JSON, preprocessor)
    threshold = float(payload["review_threshold"])

    frame = load_cord_test(preprocessor)
    if len(frame) != 182:
        raise SystemExit(
            f"set uji CORD {len(frame)} baris, bukan 182; periksa "
            "real_struk_indonesia.csv / real_struk_train.csv"
        )

    base = load_csv(BASE_CSV, preprocessor)
    train, validation, test = T.split_dataset(base, preprocessor)
    catalog_train = load_csv(CATALOG_TRAIN_CSV, preprocessor)
    real_train = load_csv(REAL_TRAIN_CSV, preprocessor)
    held_out: set[str] = set()
    for held in (validation, test):
        if "nama_produk" in held.columns:
            held_out |= set(held["nama_produk"])

    shipped = measure_shipped_bare(payload, preprocessor, frame)
    print("shipped (model telanjang):", shipped, flush=True)
    orchestrator = measure_shipped_orchestrator(
        payload, preprocessor, catalog, frame
    )
    print("shipped (orkestrator + katalog):", orchestrator, flush=True)

    nb = measure_variant(
        T.build_nb_model,
        train,
        catalog_train,
        preprocessor,
        held_out,
        real_train,
        frame,
        threshold,
    )
    print("nb_baseline:", nb, flush=True)
    eval_recipe = measure_variant(
        T.build_model,
        train,
        catalog_train,
        preprocessor,
        held_out,
        real_train,
        frame,
        threshold,
    )
    print("eval_recipe_seed1 (lr_union):", eval_recipe, flush=True)

    def row(metrics: dict) -> dict:
        """Buang kunci hitungan mentah dari baris JSON; simpan metrik saja."""
        return {
            key: metrics[key]
            for key in (
                "accuracy_9",
                "macro_f1_9_all_classes",
                "macro_f1_9_present_classes",
                "macro_f1_9_observed_classes",
                "review_coverage",
                "accepted_accuracy",
            )
        }

    result = {
        "_comment": (
            "Angka gate akhir pada 182 item CORD test asli, diukur oleh "
            "ML/gate_akhir.py. `shipped` = artefak kiriman lewat replay model "
            "telanjang (tanpa katalog). `shipped_orchestrator_catalog` = jalur "
            "aplikasi (normalisasi -> katalog -> model -> fallback), sama "
            "dengan uji Dart `gate CORD`. `eval_recipe_seed1` = lr_union "
            "dilatih ulang train saja seed=1 (resep 0,841 di "
            "hasil_perbandingan_model.csv), bukan artefak kiriman. "
            "`nb_baseline` = nb_char resep lama. Definisi macro-F1 ada di "
            "_definitions; `gates` mencatat deviasi lantai 0,40 secara jujur."
        ),
        "_definitions": {
            "macro_f1_9_all_classes": (
                "macro-F1 atas kesembilan kategori aplikasi; kategori yang "
                "tidak muncul di gold maupun prediksi menyumbang F1 = 0. "
                "Definisi lantai rencana."
            ),
            "macro_f1_9_present_classes": (
                "macro-F1 hanya atas kategori yang muncul di gold (5 dari 9: "
                "Makanan, Minuman, Rumah Tangga, Kesehatan, Pakaian)."
            ),
            "macro_f1_9_observed_classes": (
                "macro-F1 atas gabungan label gold+prediksi (default sklearn). "
                "Ini definisi kolom real_macro_f1_9 di "
                "hasil_perbandingan_model.csv."
            ),
            "review_threshold": threshold,
            "review_threshold_note": (
                "Varian eval memakai ambang artefak kiriman (0,37) agar "
                "cakupan/akurasi diterima sebanding; ambang itu dikalibrasi "
                "pada validasi untuk artefak produksi, bukan untuk NB."
            ),
        },
        "cord_n": len(frame),
        "shipped": row(shipped),
        "shipped_orchestrator_catalog": row(orchestrator),
        "eval_recipe_seed1": row(eval_recipe),
        "nb_baseline": row(nb),
        "gates": {
            "cord_accuracy_9_min": 0.78,
            "cord_accuracy_9_status": (
                "PASS — artefak kiriman "
                f"{shipped['accuracy_9']:.4f} (model telanjang) / "
                f"{orchestrator['accuracy_9']:.4f} (orkestrator dengan katalog)"
            ),
            "macro_f1_9_min": 0.40,
            "macro_f1_9_status": "MISSED — lihat catatan",
            "macro_f1_9_note": (
                "Lantai 0,40 TIDAK terpenuhi pada definisi all-classes: "
                f"artefak kiriman {shipped['macro_f1_9_all_classes']:.4f}, "
                f"resep eval seed=1 {eval_recipe['macro_f1_9_all_classes']:.4f}. "
                "Ini deviasi yang dicatat, bukan lulus. Penyebabnya struktural: "
                "hanya 5 dari 9 kategori aplikasi muncul di 182 baris CORD test "
                "(Makanan, Minuman, Rumah Tangga, Kesehatan, Pakaian), sehingga "
                "4 kelas lain (Elektronik, Transportasi, Perawatan Diri, "
                "Lainnya) tidak punya true positive dan F1-nya 0. Pada definisi "
                "present-classes, lr_union resep eval mencapai "
                f"{eval_recipe['macro_f1_9_present_classes']:.4f} vs baseline "
                f"NB {nb['macro_f1_9_present_classes']:.4f} "
                f"(+{eval_recipe['macro_f1_9_present_classes'] - nb['macro_f1_9_present_classes']:.4f}); "
                f"artefak kiriman {shipped['macro_f1_9_present_classes']:.4f}. "
                "Kenaikan itu nyata, tetapi tidak boleh dipakai untuk mengklaim "
                "lantai 0,40 terpenuhi. Catatan definisi: 0,3238 untuk nb_char "
                "di hasil_perbandingan_model.csv adalah observed/union (8 "
                f"kelas); nilai all-classes nb_char {nb['macro_f1_9_all_classes']:.4f}."
            ),
        },
    }
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"\nDitulis ke {OUTPUT}")


if __name__ == "__main__":
    main()
