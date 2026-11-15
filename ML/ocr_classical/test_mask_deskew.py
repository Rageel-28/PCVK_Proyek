"""Test untuk pembersihan mask tinta (speckle relatif) dan deskew lebar."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config as C
from deskew import estimate_skew
from ocr_pipeline import ClassicalOCR


def _tilted_text_ink(tilt_deg: float) -> np.ndarray:
    """Mask tinta dari beberapa baris teks yang dimiringkan tilt_deg derajat."""
    font = ImageFont.truetype(str(C.FONT_DIR / C.FONTS[0]), 28)
    img = Image.new("L", (640, 400), 255)
    d = ImageDraw.Draw(img)
    for i in range(5):
        d.text((30, 40 + i * 60), f"TOTAL 25000 LINE {i}", font=font, fill=0)
    arr = np.asarray(img)
    M = cv2.getRotationMatrix2D((320, 200), tilt_deg, 1.0)
    rotated = cv2.warpAffine(arr, M, (640, 400), borderValue=255)
    return (rotated < 128).astype(np.uint8) * 255


def test_estimate_skew_default_covers_15deg():
    # Miring 15° harus ditemukan dengan parameter default (batas lama: 10°).
    ink = _tilted_text_ink(15.0)
    angle = estimate_skew(ink)
    assert abs(abs(angle) - 15.0) < 1.5


def test_binarize_speckle_relative_to_size():
    # Bintik 5x5 pada citra 2000x2000 harus dibuang (min area relatif),
    # padahal dengan min area absolut lama (4 px) ia bertahan.
    img = np.full((2000, 2000), 255, np.uint8)
    img[1000:1005, 1000:1005] = 0
    ocr = ClassicalOCR()
    _gray, ink = ocr._binarize_once(img)
    assert int((ink > 0).sum()) == 0
