"""Konversi model Naive Bayes ``.joblib`` menjadi JSON aplikasi Flutter.

Dart tidak bisa membaca pickle Python, jadi model hasil training scikit-learn
dikonversi sekali di sini. Hasilnya identik dengan yang dihasilkan
``train_real_model.py``: keduanya memakai ``training.export_model``.

Contoh::

    .venv/Scripts/python export_from_joblib.py \
        --model model_kategori_produk.joblib \
        --output model_kategori_produk.json

    # buktikan hasil konversi berperilaku sama dengan sumbernya
    .venv/Scripts/python export_from_joblib.py \
        --model model_kategori_produk.joblib \
        --output /tmp/model_from_joblib.json \
        --verify model_kategori_produk.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import model_loader


def _load_verification_texts(path: Path, limit: int) -> list[str]:
    """Ambil teks dari dataset evaluasi aplikasi (atau CSV sederhana)."""
    if not path.exists():
        raise FileNotFoundError(f"berkas verifikasi tidak ditemukan: {path}")

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        samples = payload.get("samples", [])
        texts = [str(row["text"]) for row in samples if "text" in row]
        return texts[:limit]

    if path.suffix.lower() == ".csv":
        import csv

        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            texts = [
                str(row["receipt_text"])
                for row in reader
                if row.get("receipt_text")
            ]
        return texts[:limit]

    raise ValueError(f"format verifikasi tidak didukung: {path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="artefak sumber (.joblib atau .json)")
    parser.add_argument("--output", type=Path,
                        default=Path("model_kategori_produk.json"),
                        help="JSON aplikasi yang ditulis")
    parser.add_argument("--review-margin", type=float, default=None,
                        help="patok margin review; default ikut model/JSON")
    parser.add_argument("--verify", type=Path, default=None,
                        help="JSON/CSV berisi teks untuk membandingkan prediksi")
    parser.add_argument("--limit", type=int, default=300,
                        help="jumlah sampel verifikasi")
    parser.add_argument("--min-agreement", type=float, default=0.99,
                        help="ambang kecocokan minimal untuk lulus verifikasi")
    args = parser.parse_args()

    model = model_loader.load_model(args.model)
    print(f"sumber      : {model.source_path} ({model.source_format})")
    print(f"kelas       : {len(model.classes)}")
    print(f"margin      : {model.review_margin}")

    payload = model_loader.export_app_json(
        model, args.output, review_margin=args.review_margin
    )
    print(
        f"ditulis     : {args.output} "
        f"({args.output.stat().st_size / 1024 / 1024:.1f} MB), "
        f"vocab={len(payload['vocabulary'])}, "
        f"source_format={payload.get('source_format')}"
    )

    # Hasil konversi harus bisa dibaca kembali sebagai model aplikasi.
    exported = model_loader.load_model(args.output)
    print(f"muat ulang  : OK ({len(exported.classes)} kelas)")

    if args.verify is None:
        return

    texts = _load_verification_texts(args.verify, args.limit)
    if not texts:
        raise SystemExit(f"tidak ada teks pada {args.verify}")

    against_source = model_loader.compare_models(model, exported, texts)
    print(
        f"joblib vs json hasil konversi: "
        f"{against_source['agreements']}/{against_source['samples']} = "
        f"{against_source['agreement_rate']:.1%}"
    )
    for mismatch in against_source["mismatches"][:5]:
        print(f"  beda: {mismatch['text']!r} -> "
              f"{mismatch['left']} vs {mismatch['right']}")

    if against_source["agreement_rate"] < args.min_agreement:
        raise SystemExit(
            f"GAGAL: kecocokan {against_source['agreement_rate']:.1%} "
            f"< {args.min_agreement:.0%}"
        )

    # Bila JSON lama ikut dibandingkan, laporkan juga.
    legacy = Path("model_kategori_produk.json")
    if legacy.exists() and legacy.resolve() != args.output.resolve():
        legacy_model = model_loader.load_model(legacy)
        against_legacy = model_loader.compare_models(exported, legacy_model, texts)
        print(
            f"json baru vs {legacy.name}: "
            f"{against_legacy['agreements']}/{against_legacy['samples']} = "
            f"{against_legacy['agreement_rate']:.1%}"
        )

    print("verifikasi lulus")


if __name__ == "__main__":
    main()
