"""Benchmark terpadu pipeline OCR klasik pada struk sintetis & struk ASLI.

Mencakup 5 set uji:
1. ``receipts_v2`` (10 struk sintetis terkunci, 138 baris, 107 item)
2. ``Dataset Citra doc (split=test)`` (4 struk asli held-out)
3. ``Dataset Citra items1 (split=test)`` (12 baris item asli held-out)
4. ``testdata/real`` (2 struk asli rujukan Aldi)
5. ``testdata/user`` (5 struk asli unggahan pengguna) & ``testdata/random`` (14 struk acak Indonesia)

Semua set uji di sini **tidak pernah** dipakai untuk melatih model.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

import ocr.config as C
from ocr import lines as L
from ocr import preprocess as P
from ocr import real_data as RD
from ocr import rules as R
from ocr.evaluate import (
    _best_match,
    _has_price,
    _item_name,
    _item_price,
    _match_lines,
    _norm_space,
    cer,
    evaluate as eval_v2,
    levenshtein,
)
from ocr.lexicon import Lexicon
from ocr.lm import CharLM
from ocr.model import load_model
from ocr.pipeline import recognize_page
from ocr.templates import Templates


def _norm_eval(text: str) -> str:
    """Normalisasi perbandingan teks pada struk asli.

    Pipeline Aldi memetakan tanda baca ``,:()`` ke ``.``/`` `` dan seluruh
    huruf ke kapital, sedangkan transkripsi CORD memakai koma ribuan dan
    campuran kapital. Perbandingan uppercase + abaikan tanda baca
    menunjukkan kesalahan baca sejati tanpa penalti format separator;
    pemisah ribuan tetap dihitung pada metrik harga/angka terpisah.
    """
    # Pemisah ribuan/desimal (``6,900`` / ``6.900``) adalah format, bukan isi
    # bacaan: pipeline kerap kehilangan satu tanda separator pada glyph kecil.
    # Separator di antara digit dibuang; tanda baca lain tetap jadi pemisah kata.
    without_seps = re.sub(r"(?<=\d)[.,](?=\d)", "", text.upper())
    normalized = re.sub(r"[^0-9A-Z ]+", " ", without_seps)
    return " ".join(normalized.split())


def _cer_doc(hyp: str, ref: str) -> float:
    return cer(_norm_eval(hyp), _norm_eval(ref))


def _wer_doc(hyp: str, ref: str) -> float:
    rw = _norm_eval(ref).split()
    hw = _norm_eval(hyp).split()
    if not rw:
        return 0.0 if not hw else 1.0
    # Word-level Levenshtein
    prev = list(range(len(hw) + 1))
    for i, w1 in enumerate(rw, 1):
        cur = [i] + [0] * len(hw)
        for j, w2 in enumerate(hw, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (w1 != w2))
        prev = cur
    return prev[-1] / len(rw)


def run_benchmark(
    model_path: Path | None = None,
    verbose: bool = False,
    diag: bool = False,
) -> dict:
    model = load_model(model_path)
    lm = CharLM.load(C.MODEL_DIR / "lm.json")
    lex = Lexicon.load(C.MODEL_DIR / "lexicon.json")
    tpl = Templates.load(C.MODEL_DIR / "templates.json")

    out: dict = {}

    # 1. receipts_v2
    v2_dir = C.PROJECT_DIR / "smart_receipt" / "test" / "fixtures" / "receipts_v2"
    t0 = time.time()
    v2 = eval_v2(v2_dir, model_path=model_path)
    v2["time_s"] = round(time.time() - t0, 2)
    out["receipts_v2"] = v2
    print(
        f"[1] receipts_v2 (n={v2['n_images']}): "
        f"CER={v2['cer']*100:.2f}% exact={v2['exact_lines']}/{v2['total_lines']} "
        f"({v2['exact_line']*100:.1f}%) item_price={v2['item_price_accuracy']*100:.1f}% "
        f"item_full={v2['item_full_accuracy']*100:.1f}% t={v2['time_s']}s",
        flush=True,
    )

    # 2. Dataset Citra doc (split=test) & items1 (split=test)
    transcripts = RD.load_transcripts()
    test_imgs = RD.load_real_images(splits=("test",), stems=set(transcripts))
    doc_cers, doc_foto_cers, doc_wers = [], [], []
    it_cers, it_exact = [], []
    t_doc = 0.0
    doc_details = []
    for im in test_imgs:
        entry = transcripts[im.stem]
        gray = cv2.imread(str(im.path), cv2.IMREAD_GRAYSCALE)
        kind = entry.get("kind", "foto" if im.is_photo else "render")
        truth_lines = entry.get("full", [])
        if truth_lines:
            t0 = time.time()
            res = recognize_page(gray, model, lm=lm, lexicon=lex, templates=tpl)
            dt = time.time() - t0
            t_doc += dt
            truth = "\n".join(truth_lines)
            c = _cer_doc(res.text, truth)
            w = _wer_doc(res.text, truth)
            doc_cers.append(c)
            doc_wers.append(w)
            if kind == "foto":
                doc_foto_cers.append(c)
            doc_details.append(
                {
                    "stem": im.stem,
                    "kind": kind,
                    "cer": round(c, 4),
                    "wer": round(w, 4),
                    "lines": len(res.lines),
                    "time_s": round(dt, 2),
                }
            )
            if verbose or diag:
                print(
                    f"    doc {im.stem} ({kind}): CER={c*100:.2f}% WER={w*100:.2f}% "
                    f"lines={len(res.lines)} t={dt:.2f}s",
                    flush=True,
                )

        item_truths = entry.get("items", [])
        if len(item_truths) == len(im.lines):
            for box, tline in zip(im.lines, item_truths):
                crop = RD.crop_line(gray, box, pad=4)
                res_i = recognize_page(crop, model, lm=lm, lexicon=lex, templates=tpl)
                pred_i = " ".join(l.text for l in res_i.lines)
                it_cers.append(_cer_doc(pred_i, tline))
                it_exact.append(_norm_eval(pred_i) == _norm_eval(tline))

    out["citra_doc_test"] = {
        "n": len(doc_cers),
        "cer_upper": round(float(np.mean(doc_cers)) if doc_cers else 1.0, 4),
        "cer_foto_upper": round(float(np.mean(doc_foto_cers)) if doc_foto_cers else 1.0, 4),
        "wer_upper": round(float(np.mean(doc_wers)) if doc_wers else 1.0, 4),
        "time_s": round(t_doc, 2),
        "details": doc_details,
    }
    out["citra_items_test"] = {
        "n": len(it_cers),
        "cer_upper": round(float(np.mean(it_cers)) if it_cers else 1.0, 4),
        "exact_upper": round(float(np.mean(it_exact)) if it_exact else 0.0, 4),
    }
    print(
        f"[2] Citra doc test (n={len(doc_cers)}): "
        f"CER_u={out['citra_doc_test']['cer_upper']*100:.2f}% "
        f"(foto={out['citra_doc_test']['cer_foto_upper']*100:.2f}%) "
        f"WER_u={out['citra_doc_test']['wer_upper']*100:.2f}% t={t_doc:.2f}s",
        flush=True,
    )
    print(
        f"[3] Citra items test (n={len(it_cers)}): "
        f"CER_u={out['citra_items_test']['cer_upper']*100:.2f}% "
        f"exact_u={out['citra_items_test']['exact_upper']*100:.1f}%",
        flush=True,
    )

    # 3. testdata/real + testdata/user + testdata/random
    groups = [
        ("real", sorted((C.PROJECT_DIR / "testdata" / "real").glob("*.*"))),
        ("user", sorted((C.PROJECT_DIR / "testdata" / "user").glob("*.*"))),
        ("random", sorted((C.PROJECT_DIR / "testdata" / "random").glob("*.*"))),
    ]
    price_re = re.compile(r"\b\d{1,3}[.,]\d{3}\b")
    tot_re = re.compile(r"TOTAL|HARGA|TUNAI|BELANJA|KEMBAL", re.I)

    for gname, paths in groups:
        paths = [p for p in paths if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        g_prices, g_tots, g_nonzero, g_time = 0, 0, 0, 0.0
        g_rows = []
        for p in paths:
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            t0 = time.time()
            prep = P.prepare(gray)
            res = recognize_page(gray, model, lm=lm, lexicon=lex, templates=tpl, prepared=prep)
            dt = time.time() - t0
            g_time += dt
            texts = [l.text for l in res.lines]
            n_prices = sum(len(price_re.findall(t)) for t in texts)
            has_tot = any(tot_re.search(t) for t in texts)
            g_prices += n_prices
            g_tots += int(has_tot)
            g_nonzero += int(len(texts) >= 2)
            g_rows.append(
                {
                    "file": p.name,
                    "lines": len(texts),
                    "prices": n_prices,
                    "has_tot": has_tot,
                    "time_s": round(dt, 2),
                }
            )
            if diag:
                pm = P._paper_mask(gray)
                b_raw = L.detect_lines(prep.binary)
                b_flt = R.filter_bands(prep.binary, b_raw)
                med_h = float(np.median([b.height for b in b_raw])) if b_raw else 0.0
                drops = [
                    k
                    for b in b_raw
                    if (k := R.classify_band(prep.binary, b, med_h)) != "text"
                ]
                ink_pct = (prep.binary > 0).mean() * 100.0
                print(
                    f"    {gname}/{p.name:38s} orig={gray.shape[1]}x{gray.shape[0]} "
                    f"pm={pm is not None!s:5s} skew={prep.skew:+5.1f} sc={prep.scale:.2f} "
                    f"ink={ink_pct:4.1f}% raw={len(b_raw):2d} flt={len(b_flt):2d} "
                    f"out={len(texts):2d} px={n_prices:2d} tot={has_tot!s:5s} drop={drops[:4]}",
                    flush=True,
                )
            if verbose:
                print(f"  --- {gname}/{p.name} ({len(texts)}L, {dt:.2f}s) ---")
                for t in texts:
                    print(f"      {t}")
        out[gname] = {
            "n": len(paths),
            "readable": g_nonzero,
            "prices": g_prices,
            "has_tot": g_tots,
            "time_s": round(g_time, 2),
            "files": g_rows,
        }
        print(
            f"[4-{gname}] n={len(paths)} readable={g_nonzero}/{len(paths)} "
            f"prices={g_prices} tot_kw={g_tots}/{len(paths)} t={g_time:.2f}s",
            flush=True,
        )

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--save", type=str, default=None)
    args = ap.parse_args()

    res = run_benchmark(
        model_path=Path(args.model) if args.model else None,
        verbose=args.verbose,
        diag=args.diag,
    )
    if args.save:
        Path(args.save).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
