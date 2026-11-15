"""Bangun leksikon dari kosakata struk ASLI.

Sumber:
  (a) semua baris ground truth (20 foto asli, transkripsi manual)
  (b) data/selftrain_words.json (kata level-baris, frekuensi >= 2)
  (c) leksikon lama (Lexicon.from_dataset)

Normalisasi: uppercase, sisakan karakter charset + spasi. Token angka
murni dibuang (konvensi leksikon lama — angka ditangani parser, bukan
leksikon).

Output: models/ocr_lexicon_real.json (skema {"words": [...]}).

Jalankan:
    python build_lexicon_real.py
"""
from __future__ import annotations

import json
import re

import config as C
from eval_real2 import load_manifest
from lexicon import Lexicon, _clean


def _words_from_lines(lines: list[str]) -> set[str]:
    out: set[str] = set()
    for line in lines:
        for tok in re.split(r"\s+", line.upper()):
            tok = _clean(tok)
            if len(tok) >= 2 and not tok.isdigit():
                out.add(tok)
    return out


def main() -> None:
    # (a) ground truth
    manifest = load_manifest()
    gt_lines = [line for e in manifest for line in e.get("lines", [])]
    gt_words = _words_from_lines(gt_lines)
    print(f"(a) ground truth: {len(gt_lines)} baris -> {len(gt_words)} kata")

    # (b) self-training words (frekuensi >= 2)
    st_path = C.DATA_DIR / "selftrain_words.json"
    st_words: set[str] = set()
    if st_path.exists():
        freq = json.loads(st_path.read_text(encoding="utf-8"))
        st_words = {w for w, n in freq.items() if n >= 2}
    print(f"(b) selftrain_words: {len(st_words)} kata (frekuensi >= 2)")

    # (c) leksikon lama
    old = Lexicon.from_dataset()
    old_words = set(old.words)
    print(f"(c) leksikon lama: {len(old_words)} kata")

    all_words = gt_words | st_words | old_words
    out_path = C.MODEL_DIR / "ocr_lexicon_real.json"
    out_path.write_text(
        json.dumps({"words": sorted(all_words)}, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    new_from_gt = len(gt_words - old_words)
    new_from_st = len(st_words - old_words - gt_words)
    print(f"total: {len(all_words)} kata "
          f"(+{new_from_gt} baru dari ground truth, +{new_from_st} baru dari selftrain)")
    print(f"tersimpan: {out_path}")


if __name__ == "__main__":
    main()
