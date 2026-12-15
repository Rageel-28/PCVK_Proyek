"""Ekspor classifier karakter ke JSON yang bisa dibaca Dart.

Berkas keluaran adalah **kontrak** antara pelatihan Python dan inferensi
Dart. Isinya harus cukup lengkap sehingga Dart tidak perlu menebak apa pun:
charset, ukuran kanvas, parameter tiap blok fitur, koefisien, dan suhu
kalibrasi.

Selain model, skrip ini juga bisa menulis ``golden_vectors.json``: beberapa
glyph contoh beserta fitur dan prediksi versi Python. Tes Dart memakainya
untuk memastikan port-nya menghasilkan angka yang sama.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import ocr.config as C


def _features_block() -> dict:
    return {
        "hog": {
            "cell": C.HOG_CELL,
            "bins": C.HOG_BINS,
            "block": C.HOG_BLOCK,
            "dim": C.HOG_DIM,
        },
        "zoning": {"grid": C.ZONING_GRID, "dim": C.ZONING_DIM},
        "projection": {
            "cols": C.PROJECTION_COLS,
            "rows": C.PROJECTION_ROWS,
            "dim": C.PROJECTION_DIM,
        },
        "hole": {"max": C.HOLE_MAX, "dim": C.HOLE_DIM},
    }


def build_payload(clf, temperature: float, decimals: int = 6) -> dict:
    """Susun dict model dari classifier sklearn.

    Koefisien dibulatkan ke ``decimals`` angka di belakang koma. Pembulatan
    ini memangkas ukuran JSON drastis tanpa mengubah prediksi (galat relatif
    ~1e-6, jauh di bawah jarak antar kelas).
    """
    coef = np.asarray(clf.coef_, dtype=np.float64)
    intercept = np.asarray(clf.intercept_, dtype=np.float64)

    n_classes, dim = coef.shape
    if dim != C.FEATURE_DIM:
        raise ValueError(
            f"dimensi fitur model {dim} != config {C.FEATURE_DIM}"
        )
    if n_classes != len(C.CHARSET):
        raise ValueError(
            f"jumlah kelas model {n_classes} != charset {len(C.CHARSET)}"
        )

    return {
        "version": 1,
        "charset": C.CHARSET,
        "char_size": C.CHAR_SIZE,
        "pad": C.PAD,
        "feature_dim": int(dim),
        "ink": C.INK,
        "paper": C.PAPER,
        "features": _features_block(),
        "temperature": float(temperature),
        "intercept": [round(float(v), decimals) for v in intercept],
        "coef": [round(float(v), decimals) for v in coef.ravel()],
    }


def write_model(clf, path: str | Path, temperature: float) -> Path:
    payload = build_payload(clf, temperature)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )
    return out


def predict_proba(clf, features: np.ndarray, temperature: float) -> np.ndarray:
    """Probabilitas kelas lewat softmax bersuhu dari decision_function."""
    scores = np.asarray(clf.decision_function(features), dtype=np.float64)
    z = scores / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def write_golden_vectors(
    clf,
    features_path: str | Path,
    out_path: str | Path,
    n_samples: int = 200,
    seed: int = 0,
    real_features_path: str | Path | None = None,
) -> Path:
    """Tulis glyph contoh + fitur + prediksi Python untuk uji silang Dart.

    Isi tiap entri:
        ``image``  — 32x32 nilai 0..255, baris demi baris
        ``label``  — karakter yang benar
        ``feature``— 1844 nilai float (dibulatkan 5 desimal)
        ``pred``   — karakter tebakan Python
        ``probs``  — 42 probabilitas (dibulatkan 6 desimal)
    """
    from ocr.features import extract_features_batch

    data = np.load(features_path)
    F, y = data["F"], data["y"]
    raw_path = C.DATA_DIR / "chars.npz"
    X_raw = np.load(raw_path)["X"]

    rng = np.random.default_rng(seed)

    sources: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    real_p = Path(real_features_path) if real_features_path else None
    real_raw = C.DATA_DIR / "chars_real.npz"
    if real_p is not None and real_p.exists() and real_raw.exists():
        rdata = np.load(real_p)
        Fr, yr = rdata["F"], rdata["y"]
        Xr = np.load(real_raw)["X"]
        n_half = n_samples // 2
        sources.append((F, y, X_raw, min(n_samples - n_half, len(F))))
        sources.append((Fr, yr, Xr, min(n_half, len(Fr))))
    else:
        sources.append((F, y, X_raw, min(n_samples, len(F))))

    entries = []
    for src_F, src_y, src_X, count in sources:
        picks = rng.choice(len(src_F), size=count, replace=False)
        probs = predict_proba(clf, src_F[picks], 1.0)
        pred = probs.argmax(axis=1)
        recomputed = extract_features_batch(src_X[picks])
        if not np.allclose(recomputed, src_F[picks], atol=1e-4):
            raise RuntimeError(
                "fitur cache tidak cocok dengan hasil ekstraksi ulang; "
                "jalankan ulang `python -m ocr.features`"
            )
        for k, idx in enumerate(picks):
            entries.append(
                {
                    "image": src_X[idx].ravel().tolist(),
                    "label": C.IDX_TO_CHAR[int(src_y[idx])],
                    "feature": [round(float(v), 5) for v in src_F[idx]],
                    "pred": C.IDX_TO_CHAR[int(pred[k])],
                    "probs": [round(float(v), 6) for v in probs[k]],
                }
            )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"vectors": entries}), encoding="utf-8")
    return out


def main() -> None:
    import joblib

    ap = argparse.ArgumentParser(description="Ekspor model karakter ke JSON.")
    ap.add_argument(
        "--features", type=str, default=str(C.OUTPUT_DIR / "features_synth.npz")
    )
    ap.add_argument(
        "--real-features", type=str, default=str(C.OUTPUT_DIR / "features_real.npz")
    )
    ap.add_argument("--real-weight", type=float, default=3.0)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument(
        "--out", type=str, default=str(C.MODEL_DIR / "char_clf.json")
    )
    ap.add_argument(
        "--golden",
        type=str,
        default=str(C.MODEL_DIR / "golden_vectors.json"),
        help="lokasi golden vectors untuk uji silang Dart",
    )
    ap.add_argument("--n-golden", type=int, default=200)
    args = ap.parse_args()

    from ocr.train_char import plot_confusion, train

    real_path = Path(args.real_features) if args.real_features else None
    use_real = real_path if (real_path and real_path.exists()) else None
    result = train(
        Path(args.features),
        C_value=args.C,
        seed=C.RANDOM_SEED,
        real_features_path=use_real,
        real_weight=args.real_weight,
    )
    clf = result["clf"]
    metrics = result["metrics"]
    temperature = float(metrics["temperature"])

    report_path = C.OUTPUT_DIR / "char_report.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_confusion(result, C.OUTPUT_DIR / "char_confusion.png")

    out = write_model(clf, args.out, temperature)
    print(f"model: {out} ({out.stat().st_size / 1e6:.2f} MB)")

    golden = write_golden_vectors(
        clf,
        args.features,
        args.golden,
        args.n_golden,
        real_features_path=use_real,
    )
    print(f"golden vectors: {golden} ({golden.stat().st_size / 1e6:.2f} MB)")

    joblib.dump(clf, C.MODEL_DIR / "char_clf.joblib")
    print(f"joblib: {C.MODEL_DIR / 'char_clf.joblib'}")


if __name__ == "__main__":
    main()
