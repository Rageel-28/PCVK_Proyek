"""Uji `model_loader`: joblib dan JSON harus bisa dipakai lewat antarmuka sama.

Jalankan dari folder ``ML``::

    .venv/Scripts/python -m unittest test_model_loader -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import model_loader

HERE = Path(__file__).resolve().parent
MODEL_JSON = HERE / "model_kategori_produk.json"
MODEL_JOBLIB = HERE / "model_kategori_produk.joblib"
EVAL_ASSET = HERE.parent / "smart_receipt" / "assets" / "eval_dataset_dummy.json"


def _sample_texts(limit: int = 200) -> list[str]:
    payload = json.loads(EVAL_ASSET.read_text(encoding="utf-8"))
    texts = [str(row["text"]) for row in payload["samples"] if "text" in row]
    return texts[:limit]


class ModelLoaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.texts = _sample_texts()
        cls.json_model = model_loader.load_model(MODEL_JSON)
        cls.joblib_model = model_loader.load_model(MODEL_JOBLIB)

    # -- loading ---------------------------------------------------------
    def test_json_model_loads_with_15_classes(self) -> None:
        self.assertEqual(self.json_model.source_format, "json")
        self.assertEqual(len(self.json_model.classes), 15)
        self.assertIsNone(self.json_model.pipeline)

    def test_joblib_model_loads_with_pipeline(self) -> None:
        self.assertEqual(self.joblib_model.source_format, "joblib")
        self.assertIsNotNone(self.joblib_model.pipeline)
        self.assertEqual(len(self.joblib_model.classes), 15)

    def test_both_formats_expose_the_same_classes(self) -> None:
        self.assertEqual(self.json_model.classes, self.joblib_model.classes)

    def test_predictions_have_valid_shape(self) -> None:
        predictions = self.json_model.predict(self.texts[:10])
        probabilities = self.json_model.predict_log_proba(self.texts[:10])
        self.assertEqual(len(predictions), 10)
        self.assertEqual(len(probabilities), 10)
        for label in predictions:
            self.assertIn(label, self.json_model.classes)
        for row in probabilities:
            self.assertEqual(len(row), len(self.json_model.classes))

    def test_margins_are_non_negative(self) -> None:
        for margin in self.json_model.margins(self.texts[:50]):
            self.assertGreaterEqual(margin, 0.0)

    # -- parity ----------------------------------------------------------
    def test_joblib_and_json_agree_on_the_same_texts(self) -> None:
        report = model_loader.compare_models(
            self.joblib_model, self.json_model, self.texts
        )
        self.assertEqual(report["samples"], len(self.texts))
        # The JSON is the rounded export of the same pipeline, so near-total
        # agreement is expected; anything below this means the artifacts have
        # drifted apart and one of them is stale.
        self.assertGreaterEqual(report["agreement_rate"], 0.95, report)

    # -- export ----------------------------------------------------------
    def test_export_from_joblib_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "from_joblib.json"
            payload = model_loader.export_app_json(self.joblib_model, output)

            self.assertEqual(payload["source_format"], "joblib")
            self.assertEqual(len(payload["vocabulary"]), len(payload["idf"]))
            self.assertIn("preprocessing", payload)
            self.assertIn("review_margin", payload)

            exported = model_loader.load_model(output)
            self.assertEqual(len(exported.classes), 15)

            report = model_loader.compare_models(
                self.joblib_model, exported, self.texts
            )
            self.assertGreaterEqual(report["agreement_rate"], 0.99, report)

    def test_export_from_json_marks_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "from_json.json"
            payload = model_loader.export_app_json(self.json_model, output)
            self.assertEqual(payload["source_format"], "json")
            reloaded = model_loader.load_model(output)
            report = model_loader.compare_models(
                self.json_model, reloaded, self.texts
            )
            self.assertEqual(report["agreement_rate"], 1.0)

    def test_export_respects_review_margin_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "margin.json"
            payload = model_loader.export_app_json(
                self.joblib_model, output, review_margin=2.5
            )
            self.assertEqual(payload["review_margin"], 2.5)

    # -- review gate -----------------------------------------------------
    def test_review_gate_matches_margin_rule(self) -> None:
        results = self.json_model.predict_with_review(self.texts[:50])
        for row in results:
            self.assertEqual(row["needsReview"], row["margin"] < self.json_model.review_margin)
            if row["needsReview"]:
                self.assertEqual(row["label"], self.json_model.fallback_label)
            else:
                self.assertEqual(row["label"], row["topLabel"])

    # -- errors ----------------------------------------------------------
    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            model_loader.load_model(HERE / "tidak_ada.joblib")

    def test_unknown_suffix_raises(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as handle:
            handle.write(b"bukan model")
            path = Path(handle.name)
        try:
            with self.assertRaises(model_loader.ModelFormatError):
                model_loader.load_model(path)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
