"""Memuat model Naive Bayes SmartReceipt dari ``.joblib`` **atau** ``.json``.

Dua format artefak hidup berdampingan di proyek ini:

* ``.joblib`` — pipeline scikit-learn (``TfidfVectorizer`` + ``MultinomialNB``)
  hasil ``train_real_model.py`` / notebook. Ini format latihan.
* ``.json`` — format ekspor aplikasi (``vocabulary``, ``idf``,
  ``class_log_prior``, ``feature_log_prob``). Ini yang dijalankan
  ``TfidfNaiveBayesEngine`` di Flutter.

Modul ini menyatukan keduanya di balik antarmuka ``NaiveBayesModel`` supaya
skrip evaluasi tidak peduli asal artefaknya::

    from model_loader import load_model
    model = load_model("model_kategori_produk.joblib")
    model.predict(["INDOMIE GRG 85G"])

**Kenapa perlu konversi untuk Flutter.** ``joblib`` menyimpan objek Python
dalam format pickle. Dart tidak punya parser pickle, dan menuliskannya sendiri
akan rapuh karena formatnya bergantung pada versi scikit-learn. Jembatannya
adalah ``export_app_json``: satu kali konversi di sisi Python menghasilkan JSON
yang sama persis dengan yang dibaca aplikasi. Jadi "model joblib bisa dipakai
di Flutter" berarti *joblib → JSON → Dart*, bukan Dart membaca pickle.

Modul ini hanya membutuhkan ``joblib`` dan ``scikit-learn`` saat memuat
``.joblib``. Jalur ``.json`` murni Python standar.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

FALLBACK_LABEL = "Perlu Review"
DEFAULT_REVIEW_MARGIN = 4.0

_JOBLIB_SUFFIXES = {".joblib", ".pkl", ".pickle"}


class ModelFormatError(ValueError):
    """Raised when an artifact cannot be interpreted as a model."""


# ---------------------------------------------------------------------------
# Replika mesin inferensi Dart, tanpa scikit-learn
# ---------------------------------------------------------------------------
class JsonNaiveBayes:
    """Menjalankan model dari JSON persis seperti ``TfidfNaiveBayesEngine``.

    Urutannya sama dengan Dart: char n-gram ``char_wb`` → sublinear TF →
    IDF → normalisasi L2 → skor ``class_log_prior + Σ tfidf·feature_log_prob``.
    Tidak memakai scikit-learn supaya angka yang diuji adalah angka yang benar
    benar tersimpan di JSON (sudah dibulatkan), bukan model Python aslinya.
    """

    def __init__(self, payload: dict):
        required = ("classes", "vocabulary", "idf", "class_log_prior",
                    "feature_log_prob")
        missing = [key for key in required if key not in payload]
        if missing:
            raise ModelFormatError(
                f"JSON model tidak lengkap, kunci hilang: {', '.join(missing)}"
            )

        self.payload = payload
        self.classes: list[str] = [str(item) for item in payload["classes"]]
        self._vocabulary = {
            str(term): int(index) for term, index in payload["vocabulary"].items()
        }
        self._idf = [float(value) for value in payload["idf"]]
        self._class_log_prior = [float(v) for v in payload["class_log_prior"]]
        self._feature_log_prob = [
            [float(value) for value in row] for row in payload["feature_log_prob"]
        ]

        ngram = payload.get("ngram_range", [2, 4])
        self._min_n, self._max_n = int(ngram[0]), int(ngram[1])

        self.review_margin = float(
            payload.get("review_margin", DEFAULT_REVIEW_MARGIN)
        )
        self.fallback_label = str(payload.get("fallback_label", FALLBACK_LABEL))

        self._validate()

    def _validate(self) -> None:
        n_features = len(self._vocabulary)
        if len(self._idf) != n_features:
            raise ModelFormatError(
                f"idf ({len(self._idf)}) tidak sama dengan vocabulary "
                f"({n_features})"
            )
        if len(self._class_log_prior) != len(self.classes):
            raise ModelFormatError(
                "class_log_prior tidak cocok dengan jumlah kelas"
            )
        if len(self._feature_log_prob) != len(self.classes):
            raise ModelFormatError(
                "feature_log_prob tidak cocok dengan jumlah kelas"
            )
        for row in self._feature_log_prob:
            if len(row) != n_features:
                raise ModelFormatError(
                    "setiap baris feature_log_prob harus sepanjang vocabulary"
                )

    # -- vectorisation ----------------------------------------------------
    def char_ngrams(self, text: str) -> list[str]:
        grams: list[str] = []
        for word in str(text).lower().split():
            padded = f" {word} "
            for n in range(self._min_n, self._max_n + 1):
                if len(padded) < n:
                    continue
                for i in range(len(padded) - n + 1):
                    grams.append(padded[i : i + n])
        return grams

    def vectorize(self, text: str) -> dict[int, float]:
        counts: Counter[str] = Counter(self.char_ngrams(text))
        weighted: dict[int, float] = {}
        for term, count in counts.items():
            index = self._vocabulary.get(term)
            if index is None:
                continue
            weighted[index] = weighted.get(index, 0.0) + (
                1 + math.log(count)
            ) * self._idf[index]
        total = sum(value * value for value in weighted.values())
        if total <= 0:
            return {}
        norm = math.sqrt(total)
        return {index: value / norm for index, value in weighted.items()}

    def _scores(self, text: str) -> list[float]:
        vector = self.vectorize(text)
        return [
            self._class_log_prior[c]
            + sum(value * self._feature_log_prob[c][i] for i, value in vector.items())
            for c in range(len(self.classes))
        ]

    # -- inference --------------------------------------------------------
    def predict(self, texts: Sequence[str]) -> list[str]:
        return [self.classes[_argmax(self._scores(text))] for text in texts]

    def predict_log_proba(self, texts: Sequence[str]) -> list[list[float]]:
        return [_log_softmax(self._scores(text)) for text in texts]


# ---------------------------------------------------------------------------
# Antarmuka seragam
# ---------------------------------------------------------------------------
class NaiveBayesModel:
    """Model yang bisa berasal dari joblib (sklearn) atau JSON.

    ``pipeline`` berisi objek scikit-learn asli bila artefaknya joblib, dan
    ``None`` bila artefaknya sudah JSON. ``json_engine`` sebaliknya.
    """

    def __init__(
        self,
        *,
        classes: list[str],
        predict_fn,
        log_proba_fn,
        source_format: str,
        source_path: Path,
        review_margin: float = DEFAULT_REVIEW_MARGIN,
        fallback_label: str = FALLBACK_LABEL,
        pipeline=None,
        json_engine: JsonNaiveBayes | None = None,
    ):
        self.classes = list(classes)
        self._predict_fn = predict_fn
        self._log_proba_fn = log_proba_fn
        self.source_format = source_format
        self.source_path = Path(source_path)
        self.review_margin = float(review_margin)
        self.fallback_label = fallback_label
        self.pipeline = pipeline
        self.json_engine = json_engine

    def predict(self, texts: Sequence[str]) -> list[str]:
        return self._predict_fn(list(texts))

    def predict_log_proba(self, texts: Sequence[str]) -> list[list[float]]:
        return self._log_proba_fn(list(texts))

    def margins(self, texts: Sequence[str]) -> list[float]:
        """Selisih skor peringkat 1 dan 2 — sinyal gerbang review."""
        margins: list[float] = []
        for row in self.predict_log_proba(texts):
            ordered = sorted(row)
            margins.append(
                ordered[-1] - ordered[-2] if len(ordered) > 1 else math.inf
            )
        return margins

    def predict_with_review(self, texts: Sequence[str]) -> list[dict]:
        """Prediksi plus kebijakan "Perlu Review" yang sama dengan aplikasi."""
        predictions = self.predict(texts)
        log_probabilities = self.predict_log_proba(texts)
        results: list[dict] = []
        others = max(1, len(self.classes) - 1)
        for text, label, row in zip(texts, predictions, log_probabilities):
            ordered = sorted(row)
            margin = ordered[-1] - ordered[-2] if len(ordered) > 1 else math.inf
            needs_review = margin < self.review_margin
            confidence = (
                1.0 / (1.0 + others * math.exp(-margin))
                if math.isfinite(margin)
                else 1.0
            )
            results.append(
                {
                    "text": text,
                    "label": self.fallback_label if needs_review else label,
                    "topLabel": label,
                    "margin": margin,
                    "confidence": confidence,
                    "needsReview": needs_review,
                }
            )
        return results

    def info(self) -> dict:
        return {
            "source_path": str(self.source_path),
            "source_format": self.source_format,
            "classes": len(self.classes),
            "review_margin": self.review_margin,
        }


# ---------------------------------------------------------------------------
# Pemuat
# ---------------------------------------------------------------------------
def load_model(path: str | Path) -> NaiveBayesModel:
    """Muat model dari ``.joblib``/``.pkl`` atau ``.json``.

    Format ditentukan dari ekstensi, bukan dari isi, supaya kesalahan nama file
    langsung terlihat alih-alih menghasilkan pesan pickle yang membingungkan.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model tidak ditemukan: {path}")

    suffix = path.suffix.lower()
    if suffix in _JOBLIB_SUFFIXES:
        return _load_joblib(path)
    if suffix == ".json":
        return _load_json(path)
    raise ModelFormatError(
        f"format tidak dikenal: {path.suffix} "
        f"(dukung {', '.join(sorted(_JOBLIB_SUFFIXES | {'.json'}))})"
    )


def _load_joblib(path: Path) -> NaiveBayesModel:
    import joblib

    try:
        pipeline = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - pesan asli tetap ditampilkan
        raise ModelFormatError(
            f"gagal memuat {path}: {exc}. Joblib bergantung pada versi "
            f"scikit-learn; pastikan requirements.txt dipakai."
        ) from exc

    steps = getattr(pipeline, "named_steps", None)
    if not steps or "tfidf" not in steps or "nb" not in steps:
        raise ModelFormatError(
            f"{path} bukan pipeline TfidfVectorizer + MultinomialNB"
        )

    classifier = steps["nb"]
    classes = [str(item) for item in classifier.classes_]

    def predict_fn(texts: list[str]) -> list[str]:
        return [str(item) for item in pipeline.predict(texts)]

    def log_proba_fn(texts: list[str]) -> list[list[float]]:
        return [
            [float(value) for value in row]
            for row in pipeline.predict_log_proba(texts)
        ]

    return NaiveBayesModel(
        classes=classes,
        predict_fn=predict_fn,
        log_proba_fn=log_proba_fn,
        source_format="joblib",
        source_path=path,
        pipeline=pipeline,
    )


def _load_json(path: Path) -> NaiveBayesModel:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelFormatError(f"{path} bukan JSON yang valid: {exc}") from exc

    engine = JsonNaiveBayes(payload)
    return NaiveBayesModel(
        classes=engine.classes,
        predict_fn=engine.predict,
        log_proba_fn=engine.predict_log_proba,
        source_format="json",
        source_path=path,
        review_margin=engine.review_margin,
        fallback_label=engine.fallback_label,
        json_engine=engine,
    )


# ---------------------------------------------------------------------------
# Ekspor ke format aplikasi
# ---------------------------------------------------------------------------
def export_app_json(
    model: NaiveBayesModel,
    path: str | Path,
    *,
    review_margin: float | None = None,
) -> dict:
    """Tulis [model] ke JSON yang bisa dijalankan mesin Dart.

    Untuk model joblib, bobot diekstrak dari pipeline scikit-learn lewat
    ``training.export_model`` supaya hanya ada satu implementasi ekspor.
    Untuk model yang sudah JSON, isinya ditulis ulang dengan penanda asal.
    """
    path = Path(path)
    margin = model.review_margin if review_margin is None else float(review_margin)

    if model.pipeline is not None:
        import training as T

        T.export_model(model.pipeline, path, margin, source_format="joblib")
    else:
        payload = dict(model.json_engine.payload)
        payload["review_margin"] = round(float(margin), 2)
        payload["source_format"] = "json"
        path.write_text(
            json.dumps(payload, separators=(",", ":")), encoding="utf-8"
        )

    return json.loads(path.read_text(encoding="utf-8"))


def compare_models(
    left: NaiveBayesModel,
    right: NaiveBayesModel,
    texts: Iterable[str],
) -> dict:
    """Bandingkan dua model pada teks yang sama.

    Dipakai untuk membuktikan bahwa JSON hasil konversi joblib berperilaku sama
    dengan joblib aslinya, dan bahwa joblib cocok dengan JSON yang sudah
    dikirim ke aplikasi.
    """
    samples = list(texts)
    left_predictions = left.predict(samples)
    right_predictions = right.predict(samples)
    agreements = sum(
        1 for a, b in zip(left_predictions, right_predictions) if a == b
    )
    total = len(samples)
    return {
        "samples": total,
        "agreements": agreements,
        "agreement_rate": agreements / total if total else 0.0,
        "mismatches": [
            {"text": text, "left": a, "right": b}
            for text, a, b in zip(samples, left_predictions, right_predictions)
            if a != b
        ][:20],
    }


# ---------------------------------------------------------------------------
# Util
# ---------------------------------------------------------------------------
def _argmax(values: Sequence[float]) -> int:
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


def _log_softmax(scores: Sequence[float]) -> list[float]:
    if not scores:
        return []
    peak = max(scores)
    shifted = [value - peak for value in scores]
    log_sum = math.log(sum(math.exp(value) for value in shifted))
    return [value - log_sum for value in shifted]
