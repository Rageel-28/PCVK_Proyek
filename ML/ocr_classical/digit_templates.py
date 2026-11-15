"""Template matching untuk digit (0-9).

Classifier karakter (SVM) lemah di foto asli, terutama untuk digit.
Digit adalah karakter paling konsisten antar font, jadi pendekatan
template bekerja: render 0-9 dengan banyak font/ukuran/fill/JPEG
(pipeline yang sama dengan data latih sintetis), lalu cocokkan patch
karakter dengan jarak kosinus HOG.

Bangun:
    python digit_templates.py --build
Output:
    models/digit_templates.npz  (vektor HOG ternormalisasi per digit)
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

import config as C
import features as F
from render_synthetic import degrade, load_font, normalize_char, render_line


def build_templates(
    fonts: list[str] | None = None,
    sizes: list[int] | None = None,
    fills: list[int] | None = None,
    qualities: list[int] | None = None,
    max_per_digit: int = 60,
    seed: int = 42,
) -> dict[int, list[np.ndarray]]:
    """Render digit; return {idx_digit: [vektor HOG ternormalisasi]}.

    Template di-dedup (kemiripan kosinus > 0.98 dilewati) dan di-cap
    max_per_digit per digit agar matching cepat.
    """
    fonts = fonts or (C.FONTS + C.FONTS_PROPORSIONAL)
    sizes = sizes or C.RENDER_SIZES
    fills = fills or C.TEXT_FILL_VALUES
    qualities = qualities or C.JPEG_QUALITIES
    rng = random.Random(seed)

    out: dict[int, list[np.ndarray]] = {}
    for digit in C.DIGITS:
        idx = C.CHAR_TO_IDX[digit]
        kept: list[np.ndarray] = []
        for name in fonts:
            if len(kept) >= max_per_digit:
                break
            if not (C.FONT_DIR / name).exists():
                continue
            for size in sizes:
                if len(kept) >= max_per_digit:
                    break
                try:
                    font = load_font(name, size)
                except Exception:  # noqa: BLE001
                    continue
                for fill in fills:
                    if len(kept) >= max_per_digit:
                        break
                    for quality in qualities:
                        if len(kept) >= max_per_digit:
                            break
                        img, boxes = render_line(digit, font, fill=fill)
                        if not boxes:
                            continue
                        degraded = degrade(img, rng, allow_rotate=False)
                        arr = np.asarray(degraded)
                        ok, buf = cv2.imencode(
                            ".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, quality]
                        )
                        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                        patch = normalize_char(gray, boxes[0][1])
                        vec = F.hog(patch).astype(np.float64)
                        vec = vec / (np.linalg.norm(vec) + 1e-9)
                        if kept:
                            K = np.stack(kept)
                            if float((K @ vec).max()) > 0.98:
                                continue
                        kept.append(vec)
        out[idx] = kept
    return out


def match_digit(vec: np.ndarray, templates: dict[int, list[np.ndarray]]) -> tuple[str, float]:
    """Cocokkan vektor HOG terhadap template digit.

    Return: (digit, skor). Skor = margin (skor terbaik vs digit kedua)
    dinormalisasi — makin tinggi makin yakin.
    """
    v = vec.astype(np.float64)
    v = v / (np.linalg.norm(v) + 1e-9)
    best_d, best_dist = -1, float("inf")
    second_dist = float("inf")
    for d, tpls in templates.items():
        if not tpls:
            continue
        dists = 1.0 - np.stack(tpls) @ v
        dmin = float(dists.min())
        if dmin < best_dist:
            second_dist = best_dist
            best_d, best_dist = d, dmin
        elif dmin < second_dist:
            second_dist = dmin
    score = (second_dist - best_dist) / (best_dist + 1e-9)
    return C.IDX_TO_CHAR[best_d], float(score)


def save_templates(templates: dict[int, list[np.ndarray]], path: Path) -> None:
    arrays = {
        f"digit_{C.IDX_TO_CHAR[i]}": np.stack(tpls)
        for i, tpls in templates.items()
        if tpls
    }
    np.savez_compressed(path, **arrays)


def load_templates(path: Path) -> dict[int, list[np.ndarray]] | None:
    if not path.exists():
        return None
    d = np.load(path)
    out: dict[int, list[np.ndarray]] = {}
    for key, arr in d.items():
        ch = key.split("_")[1]
        out[C.CHAR_TO_IDX[ch]] = [arr[i] for i in range(len(arr))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Template matching digit")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if not args.build:
        ap.error("pakai --build")
    print("Membangun template digit...")
    templates = build_templates()
    for i in sorted(templates):
        print(f"  {C.IDX_TO_CHAR[i]}: {len(templates[i])} template")
    save_templates(templates, C.MODEL_DIR / "digit_templates.npz")
    print(f"tersimpan: {C.MODEL_DIR / 'digit_templates.npz'}")


if __name__ == "__main__":
    main()
