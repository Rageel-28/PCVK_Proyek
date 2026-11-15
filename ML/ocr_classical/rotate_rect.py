"""Koreksi rotasi foto struk (keputusan orientasi berbasis struktur teks).

Masalah dunia nyata: struk yang difoto dengan tangan kadang miring 90°.
Deskew hanya menangani sudut kecil, dan segmentasi baris mengasumsikan
teks horizontal.

Mengapa bukan deteksi rectangle (minAreaRect)?
    Di foto asli, region terang terbesar sering adalah LATAR (café terang,
    meja kayu), bukan struk. Skor berbasis rectangle/profil proyeksi pun
    mengunci tepi rectangle struk (bukan teks). Keduanya gagal secara
    empiris (evaluasi memburuk). Lihat ledger SDD task 2.

Pendekatan yang dipakai (CV klasik, tanpa deep learning):
    1. Keputusannya dibuat pada citra kecil (max 512 px) agar cepat.
    2. Tinta = binarisasi adaptif (sama dengan pipeline), lalu buang
       komponen setipis garis putus-putus (tinggi < ROTATE_MIN_HEIGHT) —
       dash struk adalah struktur periodik yang menyesatkan skor.
    3. Skor orientasi = jumlah "run" baris di atas ROTATE_SCORE_FRAC dari
       maksimum profil proyeksi horizontal. Teks horizontal menghasilkan
       banyak run (satu per baris teks); orientasi salah menghasilkan
       sedikit run.
    4. Margin gate: putar 90° HANYA bila skor keluarga 90° >
       ROTATE_MARGIN x skor keluarga 0°. Prior: struk umumnya difoto
       tegak, jadi keraguan diselesaikan dengan tidak memutar.

Batasan yang diketahui: ambiguitas 180° (teks terbalik) tidak diputuskan
di sini; sudut miring kecil (bukan kelipatan 90°) ditangani deskew.
"""
from __future__ import annotations

import cv2
import numpy as np

import config as C
import preprocess as PP


def _score_orientation(gray: np.ndarray) -> float:
    """Jumlah run baris tinta (di atas fraksi maksimum profil)."""
    ink = PP.binarize(PP.denoise(gray, 3), "adaptive")
    ink = PP.remove_small_components(ink, C.CHAR_MIN_INK)
    # Buang komponen setipis dash (garis putus-putus struk).
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if num <= 1:
        return 0.0
    filtered = np.zeros_like(ink)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_HEIGHT] >= C.ROTATE_MIN_HEIGHT:
            filtered[labels == i] = 1
    if not filtered.any():
        return 0.0
    profile = filtered.sum(axis=1).astype(np.float64)
    if profile.max() == 0:
        return 0.0
    above = profile > C.ROTATE_SCORE_FRAC * profile.max()
    return float(np.count_nonzero(np.diff(above.astype(np.int8)) == 1)
                 + (1 if above[0] else 0))


def _decide_size(h: int, w: int) -> int:
    """Ukuran citra untuk keputusan: 512 utk foto kecil, 1024 utk foto besar.

    Foto besar (kamera HP, 3000-4000 px) harus dikecilkan ke 1024 agar
    stroke teks (2-4 px) tetap lolos median denoise; foto kecil (<=1024 px)
    cukup 512.
    """
    if max(h, w) > 1024:
        return C.ROTATE_DECIDE_LARGE
    return min(max(h, w), C.ROTATE_DECIDE_SMALL)


def estimate_upright_angle(gray: np.ndarray) -> float:
    """Tentukan rotasi (0/90/180/270) yang membuat teks horizontal.

    Keputusan dibuat pada versi kecil citra agar murah; rotasi penuh
    dilakukan oleh rotate_to_upright. Margin gate ROTATE_MARGIN (3x) sengaja
    ketat: rotasi salah (foto tegak diputar 90°) jauh lebih merusak daripada
    rotasi yang terlewat (foto 90° tetap 90° -> output tipis, bukan salah).
    """
    h, w = gray.shape
    dm = _decide_size(h, w)
    scale = dm / max(h, w)
    small = gray if scale >= 1.0 else cv2.resize(
        gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
    )
    sh, sw = small.shape

    scores: dict[float, float] = {}
    for cand in (0.0, 90.0, 180.0, 270.0):
        if cand == 0.0:
            scores[cand] = _score_orientation(small)
            continue
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), -cand, 1.0)
        rotated = cv2.warpAffine(
            small, M, (sw, sh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE,
        )
        scores[cand] = _score_orientation(rotated)

    s0 = max(scores[0.0], scores[180.0])
    s90 = max(scores[90.0], scores[270.0])
    if s90 > C.ROTATE_MARGIN * max(s0, 1.0):
        return max((90.0, 270.0), key=lambda c: scores[c])
    return max((0.0, 180.0), key=lambda c: scores[c])


def rotate_to_upright(gray: np.ndarray, angle: float) -> np.ndarray:
    """Putar seluruh citra `angle` derajat (positif = searah jarum jam)."""
    if angle == 0.0:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
