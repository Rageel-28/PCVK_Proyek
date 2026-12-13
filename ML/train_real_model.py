"""Train and export the SmartReceipt classifier (CLI).

Usage:
  python -m pip install -r requirements.txt
  python train_real_model.py --base Dataset_SmartReceipt_Sintetis.csv \
      --catalog Dataset_Katalog_Indonesia_Sintetis_v1.csv \
      --output model_kategori_linear.json

Semua resep pelatihan ada di `training.py`, yang juga dipakai notebook laporan,
sehingga keduanya menghasilkan artefak yang sama.

Leakage guards (dijaga `training.split_dataset` / `training.fit_production_model`):

* split per produk; produk val/test tidak pernah masuk train,
* baris val/test yang teks mentahnya identik dengan train dibuang,
* metrik dilaporkan dari model yang dilatih pada train saja,
* model ekspor dilatih pada train + val, tidak pernah menyentuh test.

Preprocessing memakai `preprocessing.TextPreprocessor`, kembaran Python dari
`IndonesianTextPreprocessor` di Flutter. Jangan menambahkan salinan lokal.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

import export_linear as E
import training as T
from preprocessing import PREPROCESSING_VERSION, TextPreprocessor


def load_csv(path: Path, preprocessor: TextPreprocessor) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"receipt_text", "kategori"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must contain: {', '.join(sorted(required))}")
    frame = frame.dropna(subset=["receipt_text", "kategori"]).copy()
    frame["receipt_text"] = frame["receipt_text"].astype(str)
    frame = frame[frame["receipt_text"].map(preprocessor.normalize).str.len() > 0]
    return frame.reset_index(drop=True)


def report(name: str, frame: pd.DataFrame, prediction) -> None:
    truth = frame["kategori"]
    print(
        f"{name}: n={len(frame)}, "
        f"15-kelas acc={accuracy_score(truth, prediction):.3f} "
        f"macro_f1={f1_score(truth, prediction, average='macro'):.3f} | "
        f"9-kelas acc={accuracy_score(T.to_app_categories(truth), T.to_app_categories(prediction)):.3f} "
        f"macro_f1={f1_score(T.to_app_categories(truth), T.to_app_categories(prediction), average='macro'):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, action="append", default=[])
    parser.add_argument("--real", type=Path, action="append", default=[])
    parser.add_argument(
        "--real-train",
        type=Path,
        action="append",
        default=[],
        help=(
            "Data struk asli untuk DILATIH (bukan untuk diuji). Wajib terpisah "
            "dari --real-test; skrip menolak jalan bila ada teks yang sama."
        ),
    )
    parser.add_argument("--real-test", type=Path)
    parser.add_argument(
        "--rules",
        type=Path,
        default=None,
        help="Override tabel aturan preprocessing (default: assets/text_normalization_id.json)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("model_kategori_linear.json")
    )
    parser.add_argument("--C", type=float, default=T.DEFAULT_PARAMS["C"])
    parser.add_argument("--max-iter", type=int, default=T.DEFAULT_PARAMS["max_iter"])
    parser.add_argument("--noise-copies", type=int, default=T.DEFAULT_NOISE_COPIES)
    parser.add_argument(
        "--real-noise-copies",
        type=int,
        default=T.DEFAULT_REAL_NOISE_COPIES,
        help="Salinan ber-noise untuk data --real-train (0 = tanpa augmentasi)",
    )
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=None,
        help=(
            "Patok probabilitas top-1 untuk review manual (0-1); "
            "default dikalibrasi pada data validasi"
        ),
    )
    parser.add_argument("--target-accept-accuracy", type=float, default=0.92)
    parser.add_argument("--min-coverage", type=float, default=0.60)
    parser.add_argument(
        "--export-app",
        action="store_true",
        help=(
            "Sekaligus ekspor kontrak biner (.bin) dan bobot (.tflite) ke "
            "smart_receipt/assets/ serta verifikasi paritasnya."
        ),
    )
    args = parser.parse_args()

    preprocessor = TextPreprocessor(args.rules)
    params = {
        "C": args.C,
        "max_iter": args.max_iter,
    }

    base = load_csv(args.base, preprocessor)
    train, validation, test = T.split_dataset(base, preprocessor)

    catalogs = [load_csv(path, preprocessor) for path in args.catalog]
    catalog = pd.concat(catalogs, ignore_index=True) if catalogs else None

    # --- Data struk asli untuk latihan -------------------------------------
    real_train_frames = [load_csv(path, preprocessor) for path in args.real_train]
    real_train = (
        pd.concat(real_train_frames, ignore_index=True)
        if real_train_frames
        else None
    )
    real_test = (
        T.prepare(load_csv(args.real_test, preprocessor), preprocessor)
        if args.real_test
        else None
    )
    if real_train is not None and real_test is not None:
        # Kebocoran paling mudah terjadi di sini: baris yang sama dipakai untuk
        # melatih sekaligus menguji. Tolak dengan keras, bukan sekadar dicatat.
        shared = set(real_train["receipt_text"]) & set(real_test["receipt_text"])
        assert not shared, (
            f"{len(shared)} teks muncul di --real-train dan --real-test, "
            f"mis. {sorted(shared)[:3]}"
        )
    if real_train is not None:
        print(
            f"\n[real-train] {len(real_train)} baris struk asli ikut dilatih "
            f"(kelas: {real_train['kategori'].nunique()})"
        )

    # --- Metrik: model dilatih pada train saja ------------------------------
    held_out = set()
    for frame in (validation, test):
        if "nama_produk" in frame.columns:
            held_out |= set(frame["nama_produk"])
    model = T.fit_eval_model(
        train,
        catalog,
        preprocessor,
        held_out_products=held_out,
        params=params,
        n_noisy=args.noise_copies,
        seed=1,
        real_train=real_train,
        real_noise_copies=args.real_noise_copies,
    )

    print("\n=== EVALUASI (model dilatih pada train saja) ===")
    report("validation", validation, model.predict(validation["text"]))
    test_pred = model.predict(test["text"])
    report("synthetic test", test, test_pred)
    print("\nTest - classification report (15 kelas):")
    print(classification_report(test["kategori"], test_pred, digits=3, zero_division=0))
    print("Test - classification report (9 kategori aplikasi):")
    print(
        classification_report(
            T.to_app_categories(test["kategori"]),
            T.to_app_categories(test_pred),
            digits=3,
            zero_division=0,
        )
    )

    if real_test is not None:
        print("\n=== REAL HELD-OUT TEST ===")
        report("real test", real_test, model.predict(real_test["text"]))
        print(
            classification_report(
                real_test["kategori"],
                model.predict(real_test["text"]),
                digits=3,
                zero_division=0,
            )
        )

    # --- Ambang review: dikalibrasi di validasi, dicek di test --------------
    if args.review_threshold is not None:
        review_threshold = float(args.review_threshold)
        print(f"\n[review] ambang dipatok manual: {review_threshold}")
    else:
        review_threshold, table = T.calibrate_review_threshold(
            model,
            validation,
            target_accuracy=args.target_accept_accuracy,
            min_coverage=args.min_coverage,
        )
        print(f"\n[review] ambang terpilih dari validasi: {review_threshold}")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for name, frame in (("validation", validation), ("test", test)):
        coverage, accuracy = T.review_report(model, frame, review_threshold)
        print(
            f"[review] {name}: coverage={coverage:.1%}, "
            f"accuracy_diterima={accuracy:.1%}"
        )
    if real_test is not None:
        coverage, accuracy = T.review_report(model, real_test, review_threshold)
        print(
            f"[review] real test: coverage={coverage:.1%}, "
            f"accuracy_diterima={accuracy:.1%}"
        )

    # --- Artefak produksi: train + val, tanpa produk test -------------------
    real_frames = [load_csv(path, preprocessor) for path in args.real]
    train_plus_real = pd.concat([train, *real_frames], ignore_index=True) if real_frames else train
    final_model, final_training = T.fit_production_model(
        train_plus_real,
        validation,
        test,
        catalog,
        preprocessor,
        params=params,
        n_noisy=args.noise_copies,
        seed=3,
        real_train=real_train,
        real_noise_copies=args.real_noise_copies,
    )
    E.export_linear_model(final_model, args.output, review_threshold)
    joblib.dump(final_model, args.output.with_suffix(".joblib"))
    union = final_model.named_steps["features"]
    block_sizes = {
        name: len(vectorizer.vocabulary_)
        for name, vectorizer in union.transformer_list
    }
    print(
        f"\nExported {args.output} dan {args.output.with_suffix('.joblib')}\n"
        f"  preprocessing={PREPROCESSING_VERSION} "
        f"review_threshold={review_threshold}\n"
        f"  vocab word={block_sizes['word']} char_wb={block_sizes['char_wb']} "
        f"total={sum(block_sizes.values())} train_rows={len(final_training)}"
    )

    if args.export_app:
        import export_binary
        import export_tflite

        bin_path = export_binary.write_contract(json_path=args.output)
        export_binary.verify(json_path=args.output, bin_path=bin_path)
        tflite_path = export_tflite.convert(json_path=args.output)
        export_tflite.verify(json_path=args.output, tflite_path=tflite_path)


if __name__ == "__main__":
    main()
