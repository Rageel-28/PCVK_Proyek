"""Ekspor kontrak vektorisasi model linear ke biner `SRLR1`.

Aplikasi Flutter tidak lagi membaca `model_kategori_linear.json` (5,1 MB).
Yang dikirim hanya dua berkas:

* ``model_kategori_linear.bin`` — kontrak vektorisasi: kosakata, IDF, rentang
  n-gram, bobot blok, daftar kelas, peta label -> id kategori, ambang review,
  dan label fallback.
* ``model_kategori_linear.tflite`` — bobot model (lihat ``export_tflite.py``).

Berkas JSON sumber tetap tinggal di ``ML/model_kategori_linear.json`` sebagai
sumber kebenaran untuk ekspor ulang dan untuk skrip gate/evaluasi.

Format ``SRLR1`` (little-endian, tanpa padding)::

    magic            5 byte  "SRLR1"
    version          u16     1
    flags            u8      bit0 = preprocessing flutter_id_v1
    nBlocks          u16     harus 2
    per blok (urutan "word" lalu "char_wb"):
      nameLen        u8  + utf8
      analyzerLen    u8  + utf8 ("word" | "char_wb")
      minN           u16
      maxN           u16
      flags          u8      bit0 sublinearTf, bit1 lowercase
      weight         f64
      tokenPatternLen u16 + utf8 (0 = tidak ada)
      vocabSize      u32
      idfCount       u32     harus == vocabSize
      idf            f32 × idfCount
      entri vocab    × vocabSize: { index u32, termLen u16, term utf8 }
    nClasses         u16
    kelas            × nClasses: { len u8, utf8 }
    nLabelMap        u16
    labelMap         × nLabelMap: { len u8, label utf8, categoryId u8 }
    reviewThreshold  f32
    fallbackLen      u8 + utf8

Usage (dari ``ML/``)::

    .venv/bin/python export_binary.py            # tulis .bin + verify
    .venv/bin/python export_binary.py --verify   # verify saja
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE_JSON = HERE / "model_kategori_linear.json"
APP_ASSET = HERE.parent / "smart_receipt" / "assets" / "model_kategori_linear.bin"
EVAL_ASSET = HERE.parent / "smart_receipt" / "assets" / "eval_dataset_dummy.json"

MAGIC = b"SRLR1"
VERSION = 1
BLOCK_ORDER = ("word", "char_wb")
BLOCK_NAME_BYTES = {name: name.encode("utf-8") for name in BLOCK_ORDER}
PARITY_TOLERANCE = 1e-4


# ---------------------------------------------------------------------------
# Penulis
# ---------------------------------------------------------------------------

def _u8(value: int) -> bytes:
    return struct.pack("<B", value)


def _u16(value: int) -> bytes:
    return struct.pack("<H", value)


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _f32(value: float) -> bytes:
    return struct.pack("<f", value)


def _f64(value: float) -> bytes:
    return struct.pack("<d", value)


def _blob(text: str, *, length: str) -> bytes:
    data = text.encode("utf-8")
    if length == "u8":
        return _u8(len(data)) + data
    if length == "u16":
        return _u16(len(data)) + data
    raise ValueError(length)


def _write_block(block: dict) -> bytes:
    analyzer = block["analyzer"]
    min_n, max_n = block["ngram_range"]
    flags = 0
    if block.get("sublinear_tf"):
        flags |= 1 << 0
    if block.get("lowercase"):
        flags |= 1 << 1
    token_pattern = block.get("token_pattern") or ""
    vocabulary: dict[str, int] = block["vocabulary"]
    idf = block["idf"]

    out = bytearray()
    out += _blob(analyzer, length="u8")
    out += _u16(int(min_n))
    out += _u16(int(max_n))
    out += _u8(flags)
    out += _f64(float(block["weight"]))
    out += _blob(token_pattern, length="u16")
    out += _u32(len(vocabulary))
    out += _u32(len(idf))
    for value in idf:
        out += _f32(float(value))
    # Deterministik: urutkan menurut indeks, bukan urutan dict.
    for term, index in sorted(vocabulary.items(), key=lambda item: item[1]):
        term_bytes = term.encode("utf-8")
        out += _u32(int(index))
        out += _u16(len(term_bytes))
        out += term_bytes
    return bytes(out)


def write_contract(json_path: Path = SOURCE_JSON, bin_path: Path = APP_ASSET) -> Path:
    """Bangun `.bin` `SRLR1` dari payload JSON sumber."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    blocks = payload["blocks"]

    out = bytearray()
    out += MAGIC
    out += _u16(VERSION)
    flags = 0
    if payload.get("preprocessing") == "flutter_id_v1":
        flags |= 1 << 0
    out += _u8(flags)
    out += _u16(len(BLOCK_ORDER))

    for name in BLOCK_ORDER:
        block = blocks[name]
        out += _blob(name, length="u8")
        out += _write_block(block)

    classes = payload["classes"]
    out += _u16(len(classes))
    for label in classes:
        out += _blob(label, length="u8")

    label_map = payload["label_to_category_id"]
    out += _u16(len(label_map))
    for label, category_id in label_map.items():
        out += _blob(label, length="u8")
        out += _u8(int(category_id))

    out += _f32(float(payload["review_threshold"]))
    out += _blob(payload.get("fallback_label", "Perlu Review"), length="u8")

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_bytes(bytes(out))
    print(f"ditulis {bin_path} ({len(out)} bytes)")
    return bin_path


# ---------------------------------------------------------------------------
# Pembaca independen (verifikasi)
# ---------------------------------------------------------------------------

class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, size: int) -> bytes:
        if self.pos + size > len(self.data):
            raise ValueError("berkas terpotong")
        chunk = self.data[self.pos : self.pos + size]
        self.pos += size
        return chunk

    def u8(self) -> int:
        return struct.unpack("<B", self.take(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.take(8))[0]

    def blob(self, *, length: str) -> str:
        size = self.u8() if length == "u8" else self.u16()
        return self.take(size).decode("utf-8")


def read_contract(bin_path: Path = APP_ASSET) -> dict:
    """Parse `.bin` menjadi dict berbentuk payload JSON (tanpa coef/intercept)."""
    reader = _Reader(bin_path.read_bytes())
    if reader.take(5) != MAGIC:
        raise ValueError("magic SRLR1 tidak cocok")
    version = reader.u16()
    if version != VERSION:
        raise ValueError(f"versi {version} tidak didukung")
    flags = reader.u8()
    n_blocks = reader.u16()
    if n_blocks != 2:
        raise ValueError(f"nBlocks {n_blocks} tidak didukung")

    blocks: dict[str, dict] = {}
    for _ in range(n_blocks):
        name = reader.blob(length="u8")
        analyzer = reader.blob(length="u8")
        min_n = reader.u16()
        max_n = reader.u16()
        block_flags = reader.u8()
        weight = reader.f64()
        token_pattern = reader.blob(length="u16") or None
        vocab_size = reader.u32()
        idf_count = reader.u32()
        if idf_count != vocab_size:
            raise ValueError(f"idfCount {idf_count} != vocabSize {vocab_size}")
        idf = [reader.f32() for _ in range(idf_count)]
        vocabulary: dict[str, int] = {}
        for _ in range(vocab_size):
            index = reader.u32()
            term = reader.blob(length="u16")
            vocabulary[term] = index
        block = {
            "analyzer": analyzer,
            "ngram_range": [min_n, max_n],
            "sublinear_tf": bool(block_flags & 1),
            "lowercase": bool(block_flags & (1 << 1)),
            "norm": "l2",
            "vocabulary": vocabulary,
            "idf": idf,
            "weight": weight,
        }
        if token_pattern is not None:
            block["token_pattern"] = token_pattern
        blocks[name] = block

    n_classes = reader.u16()
    classes = [reader.blob(length="u8") for _ in range(n_classes)]
    n_labels = reader.u16()
    label_map = {}
    for _ in range(n_labels):
        label = reader.blob(length="u8")
        label_map[label] = reader.u8()
    review_threshold = reader.f32()
    fallback_label = reader.blob(length="u8")

    return {
        "model_type": "linear_softmax",
        "classes": classes,
        "label_to_category_id": label_map,
        "blocks": blocks,
        "preprocessing": "flutter_id_v1" if flags & 1 else None,
        "review_threshold": review_threshold,
        "fallback_label": fallback_label,
    }


# ---------------------------------------------------------------------------
# Verifikasi
# ---------------------------------------------------------------------------

def verify(json_path: Path = SOURCE_JSON, bin_path: Path = APP_ASSET) -> None:
    """Bandingkan fitur dari `.bin` dengan JSON sumber pada 300 sampel eval."""
    from export_linear import _replay_normalized
    from preprocessing import TextPreprocessor

    source = json.loads(json_path.read_text(encoding="utf-8"))
    contract = read_contract(bin_path)

    for name in BLOCK_ORDER:
        src = source["blocks"][name]
        got = contract["blocks"][name]
        for key in ("analyzer", "ngram_range", "sublinear_tf", "lowercase",
                    "norm", "token_pattern", "weight"):
            if src.get(key) != got.get(key):
                raise SystemExit(f"blok {name}: {key} berbeda ({src.get(key)!r} != {got.get(key)!r})")
        if set(src["vocabulary"]) != set(got["vocabulary"]):
            raise SystemExit(f"blok {name}: kosakata berbeda")
        if src["vocabulary"] != got["vocabulary"]:
            raise SystemExit(f"blok {name}: indeks kosakata berbeda")
        if not np.allclose(np.asarray(src["idf"], dtype=np.float32),
                           np.asarray(got["idf"], dtype=np.float32), atol=0, rtol=0):
            raise SystemExit(f"blok {name}: idf berbeda")

    if contract["classes"] != source["classes"]:
        raise SystemExit("daftar kelas berbeda")
    if contract["label_to_category_id"] != source["label_to_category_id"]:
        raise SystemExit("peta label berbeda")
    if abs(contract["review_threshold"] - float(source["review_threshold"])) > 1e-6:
        raise SystemExit("ambang review berbeda")
    if contract["fallback_label"] != source.get("fallback_label", "Perlu Review"):
        raise SystemExit("label fallback berbeda")

    reconstructed = {
        "blocks": contract["blocks"],
        "coef": source["coef"],
        "intercept": source["intercept"],
    }

    samples = json.loads(EVAL_ASSET.read_text(encoding="utf-8"))["samples"]
    preprocessor = TextPreprocessor()
    worst = 0.0
    argmax_mismatch = 0
    for sample in samples[:300]:
        normalized = preprocessor.normalize(sample["raw"])
        expected = _replay_normalized(source, normalized)
        actual = _replay_normalized(reconstructed, normalized)
        worst = max(worst, float(np.abs(expected - actual).max()))
        if int(np.argmax(expected)) != int(np.argmax(actual)):
            argmax_mismatch += 1

    print(f"max |proba diff| = {worst:.2e} pada {min(len(samples), 300)} sampel")
    print(f"argmax berbeda = {argmax_mismatch}")
    if worst > PARITY_TOLERANCE or argmax_mismatch:
        raise SystemExit("paritas biner vs JSON GAGAL")
    print("paritas biner vs JSON OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="hanya verifikasi")
    args = parser.parse_args()
    if not args.verify:
        write_contract()
    verify()


if __name__ == "__main__":
    main()
