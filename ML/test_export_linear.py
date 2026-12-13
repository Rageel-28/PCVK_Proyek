# ML/test_export_linear.py
"""Kontrak artefak JSON model linear dan oracle paritas `replay`."""

import json
import math

import numpy as np
import pandas as pd
import pytest

import training as T
import export_linear as E


def _fitted():
    # Minimal 3 kelas: dengan 2 kelas sklearn memakai regresi logistik biner
    # (sigmoid, coef_ 1 x D), sedangkan kontrak artefak ini adalah softmax
    # multinomial seperti model produksi 15 kelas.
    frame = pd.DataFrame(
        [("mie instan goreng", "Makanan"), ("nasi ayam", "Makanan"),
         ("air mineral", "Minuman"), ("teh botol", "Minuman"),
         ("sabun mandi", "Perawatan Diri"), ("sampo", "Perawatan Diri")],
        columns=["text", "kategori"])
    return T.build_model().fit(frame["text"], frame["kategori"])


def test_export_writes_required_keys(tmp_path):
    payload = E.export_linear_model(_fitted(), tmp_path / "m.json", 0.6)
    for key in ("model_type", "classes", "blocks", "coef", "intercept",
                "preprocessing", "review_threshold", "fallback_label"):
        assert key in payload
    assert payload["model_type"] == "linear_softmax"
    assert payload["preprocessing"] == "flutter_id_v1"
    assert payload["fallback_label"] == "Perlu Review"
    assert payload["review_threshold"] == pytest.approx(0.6)


def test_blocks_export_full_vectorizer_config(tmp_path):
    """Blok harus membawa semua parameter yang dibutuhkan inferensi Dart.

    `weight` wajib ada: tiap blok dinormalkan L2 lalu dikalikan bobotnya
    sebelum digabung (lihat `features.BLOCK_WEIGHT`). Tanpa itu skor tidak
    bisa direproduksi.
    """
    payload = E.export_linear_model(_fitted(), tmp_path / "m.json", 0.6)
    assert list(payload["blocks"]) == ["word", "char_wb"]
    expected = {
        "word": {"analyzer": "word", "ngram_range": [1, 2]},
        "char_wb": {"analyzer": "char_wb", "ngram_range": [2, 5]},
    }
    for name in ("word", "char_wb"):
        block = payload["blocks"][name]
        for key in ("analyzer", "ngram_range", "sublinear_tf", "lowercase",
                    "norm", "vocabulary", "idf", "weight"):
            assert key in block, f"{name}: kunci {key!r} hilang"
        assert block["analyzer"] == expected[name]["analyzer"]
        assert block["ngram_range"] == expected[name]["ngram_range"]
        assert block["sublinear_tf"] is True
        assert block["lowercase"] is True
        assert block["norm"] == "l2"
        assert block["weight"] == pytest.approx(1 / math.sqrt(2))
        assert block["vocabulary"]
        assert len(block["vocabulary"]) == len(block["idf"])
    # Tokenisasi kata harus dipatok, bukan diserahkan ke default sklearn.
    assert payload["blocks"]["word"]["token_pattern"] == r"(?u)\b\w\w+\b"


def test_export_reproduces_sklearn_probabilities(tmp_path):
    model = _fitted()
    payload = E.export_linear_model(model, tmp_path / "m.json", 0.6)
    replayed = E.replay(payload, "mie instan goreng")
    expected = model.predict_proba(["mie instan goreng"])[0]
    assert np.allclose(replayed, expected, atol=1e-4)


def test_replay_matches_unseen_ocr_noisy_text(tmp_path):
    """Replay tidak boleh sekadar menghafal baris latih.

    Teks ini tidak pernah dilihat model; `replay` harus tetap sama dengan
    sklearn setelah membaca payload dari disk (JSON bulat, tanpa objek Python).
    """
    model = _fitted()
    path = tmp_path / "m.json"
    E.export_linear_model(model, path, 0.6)
    payload = json.loads(path.read_text(encoding="utf-8"))
    text = "m1e instan gor3ng"
    replayed = E.replay(payload, text)
    expected = model.predict_proba([text])[0]
    assert np.allclose(replayed, expected, atol=1e-4)


def test_coef_shape_matches_class_count(tmp_path):
    payload = E.export_linear_model(_fitted(), tmp_path / "m.json", 0.6)
    assert len(payload["coef"]) == len(payload["classes"])
    assert all(len(row) == len(payload["blocks"]["word"]["idf"])
               + len(payload["blocks"]["char_wb"]["idf"])
               for row in payload["coef"])


def test_export_maps_every_class_to_app_category_id(tmp_path):
    """Artefak membawa pemetaan label -> id kategori aplikasi (1..9).

    Sumbernya `training.LABEL_TO_CATEGORY_ID`, bukan tabel kedua di exporter.
    `Pakaian & Fashion` harus 8: tanpa kunci ini Dart jatuh ke fallback 9 dan
    paritas Task 11 meleset.
    """
    frame = pd.DataFrame(
        [("mie instan goreng", "Makanan"), ("nasi ayam", "Makanan"),
         ("air mineral", "Minuman"), ("teh botol", "Minuman"),
         ("kaos polos", "Pakaian & Fashion"),
         ("celana jeans", "Pakaian & Fashion")],
        columns=["text", "kategori"])
    model = T.build_model().fit(frame["text"], frame["kategori"])
    payload = E.export_linear_model(model, tmp_path / "m.json", 0.6)

    mapping = payload["label_to_category_id"]
    assert set(mapping) == set(payload["classes"])
    assert len(mapping) == len(payload["classes"])
    assert all(type(value) is int and 1 <= value <= 9
               for value in mapping.values())
    assert mapping["Pakaian & Fashion"] == 8
    assert mapping == {
        label: T.LABEL_TO_CATEGORY_ID.get(label, 9)
        for label in payload["classes"]
    }


def test_review_threshold_is_a_probability(tmp_path):
    """Ambang review adalah probabilitas top-1, bukan margin log-odds."""
    frame = pd.DataFrame(
        [("mie instan goreng", "Makanan"), ("nasi ayam", "Makanan"),
         ("air mineral", "Minuman"), ("teh botol", "Minuman"),
         ("sabun mandi", "Perawatan Diri"), ("sampo", "Perawatan Diri")],
        columns=["text", "kategori"])
    model = T.build_model().fit(frame["text"], frame["kategori"])
    threshold, table = T.calibrate_review_threshold(model, frame)
    assert 0.0 <= threshold <= 1.0
    assert list(table.columns) == ["threshold", "coverage", "accuracy_accepted"]
    assert table["threshold"].min() == pytest.approx(0.0)
    assert table["threshold"].max() == pytest.approx(1.0)
    coverage, accuracy = T.review_report(model, frame, threshold)
    assert 0.0 <= coverage <= 1.0
    assert 0.0 <= accuracy <= 1.0


def test_calibration_warns_when_gate_is_unreachable():
    """Gate yang mustahil tidak boleh dilonggarkan diam-diam."""
    frame = pd.DataFrame(
        [("mie instan goreng", "Makanan"), ("nasi ayam", "Makanan"),
         ("air mineral", "Minuman"), ("teh botol", "Minuman"),
         ("sabun mandi", "Perawatan Diri"), ("sampo", "Perawatan Diri")],
        columns=["text", "kategori"])
    model = T.build_model().fit(frame["text"], frame["kategori"])
    with pytest.warns(UserWarning, match="Tidak ada ambang review"):
        threshold, _ = T.calibrate_review_threshold(
            model, frame, target_accuracy=1.01
        )
    assert 0.0 <= threshold <= 1.0


# ---------------------------------------------------------------------------
# Robustness / regression coverage
# ---------------------------------------------------------------------------
def test_replay_honours_sublinear_tf(tmp_path):
    """n-gram berulang membedakan `1 + log(tf)` dari `tf` mentah.

    Semua teks lain di modul ini punya n-gram unik, sehingga mematikan
    `sublinear_tf` tidak akan terdeteksi tanpa kasus ini.
    """
    model = _fitted()
    payload = E.export_linear_model(model, tmp_path / "m.json", 0.6)
    raw = "mie instan mie instan goreng"
    expected = model.predict_proba([T.TextPreprocessor().normalize(raw)])[0]
    assert np.allclose(E.replay(payload, raw), expected, atol=1e-4)


def _synthetic_table(rows):
    return pd.DataFrame(rows, columns=["threshold", "coverage", "accuracy_accepted"])


def test_calibration_picks_smallest_qualifying_threshold(monkeypatch):
    """Ambang terkecil yang lolos gate, bukan yang terbesar."""
    table = _synthetic_table(
        [
            (0.10, 0.90, 0.50),  # akurasi belum lolos
            (0.20, 0.85, 0.93),  # lolos — harus terpilih
            (0.30, 0.75, 0.94),
            (0.40, 0.70, 0.95),
            (0.50, 0.65, 0.96),
            (0.60, 0.50, 0.99),  # cakupan belum lolos
        ]
    )
    monkeypatch.setattr(T, "probability_table", lambda model, frame: table)
    threshold, _ = T.calibrate_review_threshold(None, None)
    assert threshold == pytest.approx(0.20)


def test_calibration_falls_back_to_most_accurate(monkeypatch):
    """Bila tak ada yang lolos, pakai akurasi tertinggi dan beri peringatan."""
    table = _synthetic_table(
        [
            (0.10, 0.90, 0.50),
            (0.20, 0.80, 0.80),
            (0.30, 0.70, 0.85),
            (0.40, 0.60, 0.88),  # akurasi tertinggi
        ]
    )
    monkeypatch.setattr(T, "probability_table", lambda model, frame: table)
    with pytest.warns(UserWarning, match="Tidak ada ambang review"):
        threshold, _ = T.calibrate_review_threshold(None, None)
    assert threshold == pytest.approx(0.40)


def test_calibration_without_finite_accuracy_returns_all_review(monkeypatch):
    """Tabel tanpa akurasi valid tidak boleh melempar IndexError."""
    nan = float("nan")
    table = _synthetic_table([(0.0, 1.0, nan), (0.5, 0.5, nan), (1.0, 0.0, nan)])
    monkeypatch.setattr(T, "probability_table", lambda model, frame: table)
    with pytest.warns(UserWarning):
        threshold, _ = T.calibrate_review_threshold(None, None)
    assert threshold == pytest.approx(1.0)


def test_export_rejects_binary_classifier(tmp_path):
    """Dua kelas memakai sigmoid (coef_ 1 x D); softmax butuh satu baris/kelas."""
    frame = pd.DataFrame(
        [("mie instan goreng", "Makanan"), ("nasi ayam", "Makanan"),
         ("air mineral", "Minuman"), ("teh botol", "Minuman")],
        columns=["text", "kategori"])
    model = T.build_model().fit(frame["text"], frame["kategori"])
    assert len(model.named_steps["clf"].coef_) == 1
    with pytest.raises(ValueError, match="multiclass only"):
        E.export_linear_model(model, tmp_path / "m.json", 0.6)
