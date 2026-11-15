"""Test untuk digit_templates.py (template matching angka)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import config as C
import features as F
from digit_templates import build_templates, match_digit
from render_synthetic import normalize_char


def _digit_patch(digit: str, font_name: str, size: int = 28) -> np.ndarray:
    """Render satu digit, potong tight bbox, normalisasi 32x32 (sama inferensi)."""
    font = ImageFont.truetype(str(C.FONT_DIR / font_name), size)
    img = Image.new("L", (100, 100), 255)
    ImageDraw.Draw(img).text((30, 20), digit, font=font, fill=0)
    arr = np.asarray(img)
    ys, xs = np.nonzero(arr < 128)
    return normalize_char(arr, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))


@pytest.fixture(scope="module")
def templates():
    # build penuh (semua font/ukuran/fill/JPEG, cap 60/digit)
    return build_templates()


def test_templates_diverse(templates):
    for digit in "0123456789":
        assert len(templates[C.CHAR_TO_IDX[digit]]) >= 10, f"template {digit} terlalu sedikit"


def test_match_digit_all_digits(templates):
    for digit in "0123456789":
        vec = F.hog(_digit_patch(digit, C.FONTS[0]))
        ch, _score = match_digit(vec, templates)
        assert ch == digit, f"{digit} terbaca {ch}"


def test_match_digit_across_fonts(templates):
    # query dirender font proporsional; template dari build penuh
    for digit in "0123456789":
        vec = F.hog(_digit_patch(digit, C.FONTS_PROPORSIONAL[0]))
        ch, _score = match_digit(vec, templates)
        assert ch == digit, f"{digit} (font proporsional) terbaca {ch}"
