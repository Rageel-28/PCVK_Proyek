"""Test untuk leksikon nyata + gating koreksi."""
from __future__ import annotations

import json

import config as C
from lexicon import Lexicon


def test_from_file(tmp_path):
    p = tmp_path / "lex.json"
    p.write_text(json.dumps({"words": ["INDOMIE", "GULAKU"]}), encoding="utf-8")
    lex = Lexicon.from_file(p)
    assert "INDOMIE" in lex.words
    assert "GULAKU" in lex.words


def test_correct_clear_margin_accepted():
    lex = Lexicon({"KATA", "ZUBU"})
    # KATX: jarak 1 ke KATA, jauh ke ZUBU -> margin jelas, dikoreksi
    word, _dist, changed = lex.correct("KATX", max_dist=C.LEXICON_MAX_DIST)
    assert changed and word == "KATA"


def test_correct_margin_zero_rejected():
    lex = Lexicon({"KATA", "KATU"})
    # KATX: jarak 1 ke KATA dan 1 ke KATU -> ambigu (margin 0), tidak dikoreksi
    word, _dist, changed = lex.correct("KATX", max_dist=C.LEXICON_MAX_DIST)
    assert not changed


def test_correct_beyond_max_dist_rejected():
    lex = Lexicon({"KATA"})
    # KXXX: jarak 3 ke KATA > LEXICON_MAX_DIST (2) -> tidak dikoreksi
    word, _dist, changed = lex.correct("KXXX", max_dist=C.LEXICON_MAX_DIST)
    assert not changed


def test_correct_word_in_lexicon_unchanged():
    lex = Lexicon({"KATA"})
    word, _dist, changed = lex.correct("KATA", max_dist=C.LEXICON_MAX_DIST)
    assert not changed and word == "KATA"
