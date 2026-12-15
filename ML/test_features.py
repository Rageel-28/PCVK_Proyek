# ML/test_features.py
import math

import numpy as np
import pytest

import features as F

def test_union_has_two_named_blocks():
    union = F.build_features()
    names = [name for name, _ in union.transformer_list]
    assert names == ["word", "char_wb"]

def test_word_block_ignores_single_char_tokens():
    union = F.build_features().fit(["mie instan goreng", "sabun mandi"])
    word = dict(union.transformer_list)["word"]
    assert "a" not in word.vocabulary_

def test_transform_is_l2_normalised():
    union = F.build_features().fit(["mie instan goreng", "sabun lifebuoy"])
    row = union.transform(["mie instan goreng"]).toarray()[0]
    assert np.isclose(np.linalg.norm(row), 1.0, atol=1e-6)

def test_total_dimension_within_asset_budget():
    union = F.build_features().fit(["mie instan", "sabun lifebuoy", "bensin pertamax"])
    assert union.transform(["mie"]).shape[1] <= F.WORD_MAX_FEATURES + F.CHAR_MAX_FEATURES

def test_export_feature_config_covers_both_blocks():
    union = F.build_features().fit(
        ["mie instan goreng", "sabun lifebuoy", "bensin pertamax", "obat batuk"]
    )
    config = F.export_feature_config(union)
    assert set(config) == {"word", "char_wb"}
    for name in ("word", "char_wb"):
        block = config[name]
        assert block["vocabulary"], f"{name}: vocabulary kosong"
        assert block["idf"], f"{name}: idf kosong"
        assert len(block["vocabulary"]) == len(block["idf"])
        for index in block["vocabulary"].values():
            assert isinstance(index, int)
            assert 0 <= index < len(block["idf"])

def test_export_records_block_weights():
    union = F.build_features().fit(["mie instan goreng", "sabun lifebuoy"])
    config = F.export_feature_config(union)
    assert config["word"]["weight"] == pytest.approx(1 / math.sqrt(2))
    assert config["char_wb"]["weight"] == pytest.approx(1 / math.sqrt(2))

def test_weighted_concat_matches_unit_norm():
    """The exported weights must reproduce L2 norm 1.0 for the concatenation."""
    union = F.build_features().fit(["mie instan goreng", "sabun lifebuoy"])
    config = F.export_feature_config(union)
    word = dict(union.transformer_list)["word"]
    char = dict(union.transformer_list)["char_wb"]
    w = word.transform(["mie instan goreng"]).toarray()[0] * config["word"]["weight"]
    c = char.transform(["mie instan goreng"]).toarray()[0] * config["char_wb"]["weight"]
    assert np.isclose(np.linalg.norm(np.concatenate([w, c])), 1.0, atol=1e-9)
