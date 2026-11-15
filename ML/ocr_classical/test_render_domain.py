"""Test untuk perubahan data sintetis domain foto asli (render_synthetic)."""
from __future__ import annotations

import numpy as np
from PIL import ImageFont

import config as C
from render_synthetic import render_line


def test_render_line_fill_parameter():
    font = ImageFont.truetype(str(C.FONT_DIR / C.FONTS[0]), 28)
    img_black, boxes = render_line("AB", font, fill=0)
    img_gray, boxes_gray = render_line("AB", font, fill=100)
    a = np.asarray(img_black)
    b = np.asarray(img_gray)
    assert a.min() == 0
    # tinta abu-abu (tinta thermal pudar): piksel tergelap ~100, bukan 0
    assert b.min() >= 90
    assert b.min() < 200
    assert len(boxes) == 2 and len(boxes_gray) == 2


def test_config_has_proportional_fonts_and_fills():
    assert len(C.FONTS_PROPORSIONAL) >= 2
    assert 0 in C.TEXT_FILL_VALUES
    assert max(C.TEXT_FILL_VALUES) >= 140
    assert 40 in C.JPEG_QUALITIES
