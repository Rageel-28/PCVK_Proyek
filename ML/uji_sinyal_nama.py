"""Uji sinyal pemisah nama item asli vs nama sampah hasil OCR.

Task 11 dari ``docs/superpowers/plans/2026-11-23-ocr-rebuild.md``.

Skrip ini **hanya mengukur**. Ia tidak mengubah parser, tidak menulis aset, dan
tidak dipanggil aplikasi. Keluarannya adalah tabel presisi/recall untuk tiap
sinyal kandidat, plus vonis ``layak`` / ``tidak layak``.

Dua populasi:

* **positif** — 500 nama item asli (250 dari ``real_struk_train.csv``, 250 dari
  ``Dataset_SmartReceipt_Sintetis.csv``), diambil dengan seed tetap.
* **negatif** — nama sampah yang benar-benar muncul di keluaran parser (daftar
  dari ``OCR_TESTING.md`` + diagnosis Task 9), ditambah ~500 varian OCR-rusak
  yang dihasilkan dari nama positif dengan menghapus/menukar 1–2 karakter.

Definisi metrik (semua dihitung terhadap label "sampah"):

* ``recall`` = bagian populasi negatif yang berhasil ditandai sampah.
* ``precision`` = dari semua yang ditandai sampah, bagian yang memang sampah.
* ``retensi`` = bagian populasi positif yang **tidak** ditandai (1 - FPR).
  Inilah "presisi pada populasi positif" yang dimaksud rencana: sinyal layak
  bila retensi >= 0.95, yaitu membuang <= 5% nama item asli.

Vonis ``layak`` = ``recall >= 0.50`` **dan** ``retensi >= 0.95``.

Jalankan dari direktori ``ML``::

    .venv/bin/python uji_sinyal_nama.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

TRAIN_CSV = HERE / "real_struk_train.csv"
SYNTH_CSV = HERE / "Dataset_SmartReceipt_Sintetis.csv"
MODEL_JSON = HERE / "model_kategori_linear.json"
CATALOG_JSON = REPO / "smart_receipt" / "assets" / "katalog_produk.json"

SEED = 20261123
POSITIVE_PER_SOURCE = 250
CORRUPTED_NEGATIVES = 500

#: Nama sampah yang benar-benar lolos ke keluaran parser. Empat pertama dari
#: ``OCR_TESTING.md``; sisanya dari diagnosis Task 9 (``vald_05``, ``valc_08``)
#: dan daftar yang diberikan rencana Task 11.
JUNK_NAMES = [
    "GRAD TOTAL",
    "TUHAI",
    "KEEALI",
    "SUS TBTAL",
    "able",
    "ServiCharge ?700",
    "024-0T30773",
    "U SAM",
    "SEONNA",
    "BCA PAY... (100%)",
]

THRESHOLDS = (0.37, 0.5, 0.7)
VOWEL_MIN = 0.15
VOWEL_MAX = 0.85

_DIGIT_INSIDE_WORD = re.compile(r"[^\W\d_]\d[^\W\d_]", re.UNICODE)
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_VOWELS = set("aeiouAEIOU")


# ---------------------------------------------------------------------------
# Populasi
# ---------------------------------------------------------------------------
def _load_names() -> tuple[list[str], list[str]]:
    """Baca kolom ``receipt_text`` dari kedua CSV sebagai daftar unik."""
    real = pd.read_csv(TRAIN_CSV, dtype=str)["receipt_text"].dropna()
    synth = pd.read_csv(SYNTH_CSV, dtype=str)["receipt_text"].dropna()
    real_names = [n.strip() for n in real if n and n.strip()]
    synth_names = [n.strip() for n in synth if n and n.strip()]
    return real_names, synth_names


def _sample_unique(names: list[str], count: int, rng: random.Random) -> list[str]:
    unique = sorted(set(names))
    if len(unique) <= count:
        return unique
    return rng.sample(unique, count)


def build_positives() -> list[str]:
    """Ambil 500 nama unik: kuota 250 per sumber, kekurangan diisi dari sumber lain.

    ``real_struk_train.csv`` hanya punya 206 nama unik, jadi kuota 250 tidak
    selalu terpenuhi; sisa kuota diambil dari sintetis supaya totalnya tetap 500.
    """
    real_names, synth_names = _load_names()
    rng = random.Random(SEED)
    target = 2 * POSITIVE_PER_SOURCE
    positives = _sample_unique(real_names, POSITIVE_PER_SOURCE, rng)
    positives += _sample_unique(synth_names, POSITIVE_PER_SOURCE, rng)
    positives = list(dict.fromkeys(positives))
    if len(positives) < target:
        used = set(positives)
        spare = sorted(
            (set(real_names) | set(synth_names)) - used
        )
        rng.shuffle(spare)
        positives += spare[: target - len(positives)]
    return positives[:target]


def _corrupt(name: str, rng: random.Random) -> str | None:
    """Hapus atau tukar 1–2 karakter alfanumerik; hasil harus berbeda."""
    letters = [i for i, ch in enumerate(name) if ch.isalnum()]
    if len(letters) < 2:
        return None
    chars = list(name)
    operations = rng.randint(1, 2)
    for _ in range(operations):
        positions = [i for i, ch in enumerate(chars) if ch.isalnum()]
        if not positions:
            return None
        if rng.random() < 0.5 and len(positions) >= 2:
            a, b = rng.sample(positions, 2)
            chars[a], chars[b] = chars[b], chars[a]
        else:
            del chars[rng.choice(positions)]
    candidate = "".join(chars).strip()
    if not candidate or candidate == name:
        return None
    return candidate


def build_negatives(positives: list[str]) -> tuple[list[str], list[str]]:
    """Kembalikan (nama sampah nyata, varian OCR-rusak)."""
    rng = random.Random(SEED + 1)
    positive_set = set(positives)
    generated: list[str] = []
    attempts = 0
    while len(generated) < CORRUPTED_NEGATIVES and attempts < CORRUPTED_NEGATIVES * 20:
        attempts += 1
        name = positives[rng.randrange(len(positives))]
        candidate = _corrupt(name, rng)
        if candidate is None:
            continue
        if candidate in positive_set or candidate in generated:
            continue
        generated.append(candidate)
    return list(JUNK_NAMES), generated


# ---------------------------------------------------------------------------
# Sinyal
# ---------------------------------------------------------------------------
def load_model() -> dict:
    return json.loads(MODEL_JSON.read_text(encoding="utf-8"))


def confidences(payload: dict, names: list[str]) -> list[float]:
    from export_linear import replay

    return [float(np.max(replay(payload, name))) for name in names]


def has_digit_inside_word(name: str) -> bool:
    return bool(_DIGIT_INSIDE_WORD.search(name))


def vowel_ratio(name: str) -> float | None:
    letters = _LETTER.findall(name)
    if not letters:
        return None
    vowels = sum(1 for ch in letters if ch in _VOWELS)
    return vowels / len(letters)


def vowel_out_of_range(name: str) -> bool:
    ratio = vowel_ratio(name)
    if ratio is None:
        return True  # tanpa huruf sama sekali: tidak mungkin nama item
    return ratio < VOWEL_MIN or ratio > VOWEL_MAX


def catalog_matches(names: list[str]) -> list[tuple[str, int, float] | None]:
    sys.path.insert(0, str(HERE))
    from catalog_lookup import CatalogMatcher

    matcher = CatalogMatcher(CATALOG_JSON)
    return [matcher.match(name) for name in names]


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def score_signal(
    flag_positive: list[bool], flag_negative: list[bool]
) -> dict[str, float | int]:
    tp = sum(1 for flag in flag_negative if flag)
    fn = len(flag_negative) - tp
    fp = sum(1 for flag in flag_positive if flag)
    tn = len(flag_positive) - fp
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    retention = tn / (tn + fp) if tn + fp else 0.0
    verdict = "layak" if recall >= 0.5 and retention >= 0.95 else "tidak layak"
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "precision": precision,
        "retention": retention,
        "verdict": verdict,
    }


def main() -> None:
    for path in (TRAIN_CSV, SYNTH_CSV, MODEL_JSON, CATALOG_JSON):
        if not path.exists():
            print(f"BLOCKED: berkas tidak ditemukan: {path}")
            raise SystemExit(2)

    positives = build_positives()
    real_junk, corrupted = build_negatives(positives)
    negatives = real_junk + corrupted
    print(f"positif : {len(positives)} nama item asli")
    print(f"negatif : {len(negatives)} nama sampah "
          f"({len(real_junk)} nyata + {len(corrupted)} varian OCR-rusak)")
    print(f"seed    : {SEED} (positif), {SEED + 1} (varian negatif)")
    print()

    payload = load_model()
    model_threshold = float(payload.get("review_threshold", 0.37))
    print(f"model   : {MODEL_JSON.name}, review_threshold={model_threshold}")
    print(f"katalog : {CATALOG_JSON.name}")
    print()

    try:
        positive_conf = confidences(payload, positives)
        negative_conf = confidences(payload, negatives)
        positive_catalog = catalog_matches(positives)
        negative_catalog = catalog_matches(negatives)
    except Exception as exc:  # noqa: BLE001 - laporkan BLOCKED apa adanya
        print(f"BLOCKED: gagal memuat model/katalog: {type(exc).__name__}: {exc}")
        raise SystemExit(2)

    rows: list[tuple[str, dict]] = []

    for threshold in THRESHOLDS:
        rows.append((
            f"confidence < {threshold:.2f}",
            score_signal(
                [c < threshold for c in positive_conf],
                [c < threshold for c in negative_conf],
            ),
        ))

    rows.append((
        "hasDigitInsideWord",
        score_signal(
            [has_digit_inside_word(n) for n in positives],
            [has_digit_inside_word(n) for n in negatives],
        ),
    ))
    rows.append((
        f"vowelRatio luar [{VOWEL_MIN:.2f}, {VOWEL_MAX:.2f}]",
        score_signal(
            [vowel_out_of_range(n) for n in positives],
            [vowel_out_of_range(n) for n in negatives],
        ),
    ))

    # Katalog: sinyal "sampah" = tidak cocok pada tingkat itu. Exact adalah
    # tingkat paling ketat; "token-set+" dan "fuzzy+" memasukkan tingkat di
    # bawahnya karena pencocok berhenti pada tingkat pertama yang cocok.
    def catalog_tier(match: tuple[str, int, float] | None, min_score: float) -> bool:
        return match is not None and match[2] >= min_score

    for label, min_score in (
        ("katalog exact", 1.0),
        ("katalog token-set+", 0.9),
        ("katalog fuzzy+", 0.8),
    ):
        rows.append((
            f"{label} (tidak cocok = sampah)",
            score_signal(
                [not catalog_tier(m, min_score) for m in positive_catalog],
                [not catalog_tier(m, min_score) for m in negative_catalog],
            ),
        ))

    header = (
        f"{'sinyal':<40} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} "
        f"{'recall':>7} {'presisi':>8} {'retensi':>8}  vonis"
    )
    print(header)
    print("-" * len(header))
    for name, m in rows:
        print(
            f"{name:<40} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {m['tn']:>4} "
            f"{m['recall']:>7.3f} {m['precision']:>8.3f} {m['retention']:>8.3f}"
            f"  {m['verdict']}"
        )

    qualified = [name for name, m in rows if m["verdict"] == "layak"]

    def tier_counts(matches: list[tuple[str, int, float] | None]) -> dict[str, int]:
        counts = {"exact": 0, "token-set": 0, "fuzzy": 0, "tidak cocok": 0}
        for match in matches:
            if match is None:
                counts["tidak cocok"] += 1
            elif match[2] >= 1.0:
                counts["exact"] += 1
            elif match[2] >= 0.9:
                counts["token-set"] += 1
            else:
                counts["fuzzy"] += 1
        return counts

    print()
    print("Distribusi tingkat cocok katalog:")
    for label, matches in (
        ("positif", positive_catalog),
        ("negatif", negative_catalog),
    ):
        counts = tier_counts(matches)
        print(
            f"  {label:<8} exact={counts['exact']:>3} "
            f"token-set={counts['token-set']:>3} fuzzy={counts['fuzzy']:>3} "
            f"tidak cocok={counts['tidak cocok']:>3}"
        )

    print()
    if qualified:
        print("SINYAL LAYAK: " + ", ".join(qualified))
    else:
        print("TIDAK ADA SINYAL LAYAK: tidak ada kandidat yang mencapai "
              "recall >= 0.50 pada nama sampah sekaligus retensi >= 0.95 "
              "pada nama item asli.")


if __name__ == "__main__":
    main()
