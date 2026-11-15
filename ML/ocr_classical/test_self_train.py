"""Test untuk self_train_real.py."""
from __future__ import annotations

from self_train_real import clean_words


def test_clean_words_keeps_charset_words():
    assert clean_words("ALFA K.HJ 250G") == ["ALFA", "K.HJ", "250G"]


def test_clean_words_drops_non_charset():
    # '!' tidak ada di charset -> kata 'OK!' dibuang utuh
    assert clean_words("100% OK!") == ["100%"]


def test_clean_words_uppercases():
    assert clean_words("alfa mart") == ["ALFA", "MART"]


def test_clean_words_empty():
    assert clean_words("") == []
    assert clean_words("   ") == []
