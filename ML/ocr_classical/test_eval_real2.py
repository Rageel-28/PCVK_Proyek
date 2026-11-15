"""Test untuk eval_real2.py (harness evaluasi foto asli)."""
from __future__ import annotations

from eval_real2 import evaluate, load_manifest, normalize_price
from ocr_pipeline import ClassicalOCR


def test_normalize_price():
    assert normalize_price("26.000") == 26000
    assert normalize_price("Rp 21.000") == 21000
    assert normalize_price("1,018,000") == 1018000
    assert normalize_price("325,000") == 325000
    assert normalize_price("12,200") == 12200
    assert normalize_price("3,800") == 3800
    assert normalize_price("abc") is None
    assert normalize_price("") is None


def test_evaluate_structure():
    manifest = [e for e in load_manifest() if e["id"] in ("t9", "v14", "v22")]
    ocr = ClassicalOCR()
    result = evaluate(ocr, manifest)
    assert result["n_images"] == 3
    assert 0.0 <= result["total_exact_rate"] <= 1.0
    assert 0.0 <= result["mean_cer"] <= 1.0
    assert len(result["per_image"]) == 3
    # t11 (lines kosong) tidak boleh crash dan tidak dihitung di mean_cer
    manifest2 = [e for e in load_manifest() if e["id"] == "t11"]
    r2 = evaluate(ocr, manifest2)
    assert r2["n_images"] == 1
