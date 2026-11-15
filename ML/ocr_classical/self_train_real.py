"""Self-training: kumpulkan patch karakter dari foto struk ASLI.

Masalah: model (meski sudah domain-matched, Task 4) masih belajar dari
render sintetis. Foto asli punya distribusi yang berbeda (JPEG, tinta
pudar, perspektif). Solusi: jalankan pipeline pada 526 foto asli, ambil
patch karakter yang keyakinannya tinggi + margin klasifikasinya jelas
sebagai label latih baru (pseudo-labeling).

Jalankan:
    python self_train_real.py --round 1

Output:
    data/chars_real_round{n}.npz  (X uint8 (N,32,32), y int32)
    data/selftrain_words.json     (kata level-baris, semua karakter conf >= 0.8)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import config as C
import features as F
import segment as SG
from ocr_pipeline import CharPrediction, ClassicalOCR
from render_synthetic import normalize_char


def clean_words(text: str) -> list[str]:
    """Kata-kata yang seluruh karakternya ada di charset (uppercase)."""
    out = []
    for w in text.split():
        wu = w.upper()
        if wu and all(c in C.CHAR_TO_IDX for c in wu):
            out.append(wu)
    return out


def collect(ocr: ClassicalOCR, images: list[tuple[str, np.ndarray]],
            word_conf: float = 0.8) -> tuple[list, list, dict]:
    """Jalankan pipeline pada semua gambar; kumpulkan patch + kata.

    Return: (patches, labels, words) — patches/labels untuk npz,
    words = {KATA: frekuensi} dari baris yang semua karakternya
    confidence >= word_conf.
    """
    words: dict[str, int] = {}
    # per kelas: [(skor, patch)] — di-cap setelah semua gambar diproses
    per_class: dict[int, list[tuple[float, np.ndarray]]] = {}

    for name, img in images:
        gray, ink, _angle = ocr.binarize(img)
        for line_box in SG.segment_lines(ink):
            boxes = SG.segment_characters(ink, line_box)
            if not boxes:
                continue
            preds: list[CharPrediction] = []
            for bb in boxes:
                patch = normalize_char(gray, bb)
                char, conf, margin = ocr.classifier.predict(F.hog(patch))
                preds.append(CharPrediction(char, conf, bb, margin))
                if conf >= C.SELFTRAIN_MIN_CONF and margin >= C.SELFTRAIN_MIN_MARGIN:
                    idx = C.CHAR_TO_IDX[char]
                    per_class.setdefault(idx, []).append((conf + margin, patch))
            if preds and all(p.confidence >= word_conf for p in preds):
                text = ClassicalOCR._join_with_spaces(preds)
                for w in clean_words(text):
                    words[w] = words.get(w, 0) + 1
        n_acc = sum(len(v) for v in per_class.values())
        print(f"  {name}: patch diterima={n_acc} kata={len(words)}")

    # Cap per kelas: ambil patch teratas (skor conf+margin) tiap kelas.
    X: list[np.ndarray] = []
    y: list[int] = []
    for idx, items in per_class.items():
        items.sort(key=lambda t: -t[0])
        for _score, patch in items[: C.SELFTRAIN_MAX_PER_CLASS]:
            X.append(patch)
            y.append(idx)

    return X, y, words


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-training dari foto asli")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()

    images: list[tuple[str, np.ndarray]] = []
    for split in ("train", "valid", "test"):
        for p in sorted((C.REAL_DATA_DIR / split).glob("*.jpg")):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append((f"{split}/{p.name}", img))
    print(f"gambar: {len(images)}")

    ocr = ClassicalOCR()
    X, y, words = collect(ocr, images)

    Xa = np.stack(X).astype(np.uint8) if X else np.zeros((0, C.CHAR_SIZE, C.CHAR_SIZE), np.uint8)
    ya = np.array(y, dtype=np.int32)
    path = C.DATA_DIR / f"chars_real_round{args.round}.npz"
    np.savez_compressed(path, X=Xa, y=ya)
    print(f"tersimpan: {path.name}  N={len(ya)}")

    counts = np.bincount(ya, minlength=len(C.CHARSET)) if len(ya) else np.zeros(len(C.CHARSET), int)
    present = [(C.IDX_TO_CHAR[i], int(c)) for i, c in enumerate(counts) if c > 0]
    print(f"kelas hadir: {len(present)}/{len(C.CHARSET)}")
    if len(ya):
        top = sorted(present, key=lambda t: -t[1])[:8]
        print("distribusi top:", top)
        dom = max(c for _ch, c in present) / len(ya)
        print(f"kelas dominan: {dom*100:.1f}% (harus < 40%)")

    wpath = C.DATA_DIR / "selftrain_words.json"
    wpath.write_text(json.dumps(words, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"tersimpan: {wpath.name}  kata unik={len(words)}")


if __name__ == "__main__":
    main()
