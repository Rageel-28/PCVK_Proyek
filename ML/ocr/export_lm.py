"""Latih dan ekspor model bahasa karakter + leksikon untuk decoder.

Keduanya adalah yang menyelesaikan ambiguitas bentuk yang mustahil:
``0`` vs ``O`` pada font tanpa garis miring, ``1`` vs ``I``, dan kata yang
terpotong satu huruf.

Keluaran:

- ``ocr/models/lm.json``      model bahasa karakter 5-gram
- ``ocr/models/lexicon.json`` leksikon kata + biaya edit dari konfusi
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ocr.config as C
from ocr.corpus import boilerplate_lines, build_corpus
from ocr.lexicon import Lexicon, costs_from_confusion
from ocr.lm import CharLM
from ocr import real_data as RD
from ocr.templates import Templates


def _clean_for_charset(line: str) -> str:
    """Normalisasi baris nyata ke karakter yang ada di ``C.CHARSET`` + spasi."""
    allowed = set(C.CHARSET) | {" "}
    out = []
    for ch in line.upper():
        if ch == ",":
            ch = "."
        elif ch in ":;()":
            ch = " "
        if ch in allowed:
            out.append(ch)
    return " ".join("".join(out).split())


def load_real_train_lines() -> list[str]:
    """Muat baris transkripsi struk asli (split train+valid saja, bukan test)."""
    if not RD.TRANSCRIPTS.exists():
        return []
    lines: list[str] = []
    for im, _path, entry in RD.transcribed_images():
        if RD.is_test(im):
            continue
        for key in ("full", "items"):
            for raw in entry.get(key, []):
                cleaned = _clean_for_charset(raw)
                if len(cleaned) >= 3:
                    lines.append(cleaned)
    return lines


def load_catalog_words() -> list[str]:
    """Kosa kata produk Indonesia umum dari katalog ML (tanpa bocor test)."""
    cat_path = C.ML_DIR / "katalog_produk_indonesia_v1.json"
    if not cat_path.exists():
        return []
    data = json.loads(cat_path.read_text(encoding="utf-8"))
    words: set[str] = set()
    for p in data.get("products", []):
        for field in [p.get("name", "")] + list(p.get("aliases", [])):
            cleaned = _clean_for_charset(field)
            for tok in cleaned.split():
                tok = tok.strip(".,:-/%&")
                if len(tok) >= 3 and any(ch.isalpha() for ch in tok):
                    words.add(tok)
    return sorted(words)


REAL_BOILERPLATE = [
    "PT.SUMBER ALFARIA TRIJAYA TBK",
    "ALFA TOWER LT.12 ALAM SUTERA TANGERANG",
    "TERIMA KASIH. SELAMAT BELANJA KEMBALI",
    "LAYANAN KONSUMEN INDOMARET",
    "INFO LENGKAP PROMOSI",
    "BARANG YANG SUDAH DIBELI TIDAK DAPAT DITUKAR",
    "TOTAL BELANJA",
    "TOTAL ITEM",
    "TOTAL DISC.",
    "KEMBALIAN",
    "HARGA JUAL",
    "ANDA HEMAT",
    "KRITIK&SARAN 1500959",
]


def collect_words(lines: list[str]) -> list[str]:
    """Ambil semua kata unik dari korpus, tanpa tanda baca pinggir."""
    words: set[str] = set()
    for line in lines:
        for token in line.split():
            cleaned = token.strip(".,:")
            if cleaned:
                words.add(cleaned)
    return sorted(words)


def load_confusion_costs(path: Path) -> dict[tuple[str, str], float]:
    """Biaya edit dari laporan konfusi classifier, bila tersedia."""
    if not path.exists():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    pairs = report.get("top_confusions_test", [])
    return costs_from_confusion([tuple(p) for p in pairs])


def main() -> None:
    ap = argparse.ArgumentParser(description="Latih LM + leksikon.")
    ap.add_argument("--n-lines", type=int, default=15000)
    ap.add_argument("--order", type=int, default=C.LM_ORDER)
    ap.add_argument(
        "--report",
        type=str,
        default=str(C.OUTPUT_DIR / "char_report.json"),
    )
    args = ap.parse_args()

    synth_lines = build_corpus(args.n_lines, seed=C.RANDOM_SEED)
    real_lines = load_real_train_lines()
    # Untuk LM, hanya tambahkan baris boilerplate/ringkasan bersih agar jumlah
    # konteks tetap ringkas (~0.6 MB) dan tidak tercemar kode seri/NPWP acak.
    clean_real_lm = [
        ln for ln in real_lines
        if len(ln) >= 5 and sum(ch.isalpha() for ch in ln) >= len(ln) * 0.5
    ]
    lm_lines = synth_lines + clean_real_lm + REAL_BOILERPLATE * 10
    print(
        f"korpus LM: {len(synth_lines)} sintetis + {len(clean_real_lm)} asli bersih"
    )

    lm = CharLM.train(lm_lines, order=args.order)
    lm_path = lm.save(C.MODEL_DIR / "lm.json")
    print(
        f"LM: {lm_path} ({lm_path.stat().st_size / 1e6:.2f} MB, "
        f"{len(lm.ngrams)} konteks)"
    )

    costs = load_confusion_costs(Path(args.report))
    print(f"biaya konfusi: {len(costs) // 2} pasangan")

    # Kata untuk leksikon: korpus sintetis + kata bersih berfrekuensi tinggi
    # dari struk asli (>= 3 kali) + kata kunci baku struk Indonesia.
    # Katalog luas sengaja tidak dimasukkan seluruhnya agar kata umum seperti
    # "CELANA"/"ANGIN"/"CAT" tidak menimpa nama produk/label ("CAFELA"/"EMAIL"/"FAT").
    from collections import Counter

    lex_words = set(collect_words(synth_lines))
    real_word_freq = Counter(
        w
        for w in collect_words(real_lines)
        if len(w) >= 4 and w.isalpha()
    )
    for w, cnt in real_word_freq.items():
        if cnt >= 3:
            lex_words.add(w)
    lex_words.update(
        {
            "ALFAMART", "ALFAMIDI", "INDOMARET", "SUMBER", "ALFARIA", "TRIJAYA",
            "BELANJA", "KEMBALIAN", "KASIR", "BON", "DISC", "DISKON", "TUNAI",
            "TOTAL", "ITEM", "HARGA", "JUAL", "HEMAT", "MEMBER", "POIN",
            "KRITIK", "SARAN", "SHOPEEPAY", "QRIS", "DEBIT", "KREDIT", "NPWP",
            "PLASTIK", "BRANDING", "REGULER", "LUNAS", "PROMOSI", "KONSUMEN",
            "LAYANAN", "TERIMA", "KASIH", "SELAMAT", "KEMBALI", "TANGERANG",
            "SUTERA", "TOWER", "EMAIL", "CALL", "SMS", "EXPRESO", "BERRY",
            "VANILLA", "COKLAT", "PUTIH", "MERAH", "PUCUK", "MINERALE",
            "CIMORY", "FRISIAN", "FLAG", "INDOMIE", "SAORI",
        }
    )

    lexicon = Lexicon.from_words(sorted(lex_words), costs=costs)
    lex_path = lexicon.save(C.MODEL_DIR / "lexicon.json")
    print(
        f"leksikon: {lex_path} ({lex_path.stat().st_size / 1e6:.2f} MB, "
        f"{lexicon.size} kata)"
    )

    templates = Templates(boilerplate_lines() + REAL_BOILERPLATE)
    tpl_path = templates.save(C.MODEL_DIR / "templates.json")
    print(
        f"templat: {tpl_path} ({tpl_path.stat().st_size / 1e6:.2f} MB, "
        f"{len(templates)} baris)"
    )


if __name__ == "__main__":
    main()
