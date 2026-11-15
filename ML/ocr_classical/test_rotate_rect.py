"""Test untuk rotate_rect.py (koreksi rotasi struk).

Kasus tegak diuji dengan sintetis (kasus umum); kasus 90° diuji dengan
foto ASLI dari dataset (sintetis terlalu bersih — gap karakter dan tepi
kertas menyesatkan skor, sesuatu yang tidak terjadi di foto kamera).
"""
from __future__ import annotations

import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config as C
import preprocess as PP
import segment as SG
from eval_real2 import load_manifest
from render_synthetic import degrade
from rotate_rect import estimate_upright_angle, rotate_to_upright


def _synthetic_upright(seed: int = 0) -> np.ndarray:
    """Struk sintetis tegak, resolusi kamera (8x), dengan degradasi."""
    scale = 8
    font = ImageFont.truetype(str(C.FONT_DIR / C.FONTS[0]), 20 * scale)
    paper = Image.new("L", (560 * scale, 400 * scale), 255)
    d = ImageDraw.Draw(paper)
    for i in range(6):
        d.text((20 * scale, 20 * scale + i * 42 * scale),
               f"TOTAL 25000 LINE {i}", font=font, fill=0)
    canvas = Image.new("L", (640 * scale, 640 * scale), 30)
    canvas.paste(paper, (40 * scale, 120 * scale))
    return np.asarray(degrade(canvas, random.Random(seed), allow_rotate=False))


def _real_90deg() -> np.ndarray:
    """Foto asli struk miring 90° (t4) dari dataset."""
    manifest = {e["id"]: e for e in load_manifest()}
    path = C.REAL_DATA_DIR / manifest["t4"]["file"]
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def test_upright_synthetic_stays_upright():
    for seed in range(3):
        angle = estimate_upright_angle(_synthetic_upright(seed))
        assert angle in (0.0, 180.0), f"seed={seed}: {angle}"


def test_90deg_real_photo_detected():
    img = _real_90deg()
    angle = estimate_upright_angle(img)
    assert angle in (90.0, 270.0)


def test_rotate_to_upright_90deg():
    img = _real_90deg()
    angle = estimate_upright_angle(img)
    upright = rotate_to_upright(img, angle)
    ink = PP.binarize_otsu(upright)
    assert len(SG.segment_lines(ink)) >= 1
