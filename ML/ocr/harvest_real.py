"""Panen karakter **asli** dari ``ML/Dataset Citra`` untuk melatih classifier OCR.

Berbeda dari self-training, seluruh label berasal dari transkripsi manual
(``ML/Dataset Citra/transcripts_real.json``). Model dasar hanya dipakai untuk
mencocokkan baris hasil segmentasi dengan baris ground truth-nya; tidak ada
label buatan model.

Higiene data ketat:
- Split ``test`` dari COCO **tidak pernah** disentuh (4 struk held-out).
- Hanya 53 struk ``train`` + ``valid`` yang dipanen.
- Seluruh praproses, deteksi baris, segmentasi kata/glyph, dan normalisasi
  32x32 memakai fungsi **persis sama** dengan pipeline inferensi (`ocr.preprocess`,
  `ocr.lines`, `ocr.words`, `ocr.chars`, `ocr.render_dataset.normalize_char`).

Jalankan:
    cd ML && python -m ocr.harvest_real
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import ocr.config as C
from ocr import chars as CH
from ocr import lines as L
from ocr import preprocess as P
from ocr import real_data as RD
from ocr import rules as R
from ocr import words as W
from ocr.evaluate import levenshtein
from ocr.features import extract_features_batch
from ocr.model import LinearCharModel, load_model
from ocr.pipeline import _line_metrics
from ocr.render_dataset import augment, normalize_char


def _map_char(ch: str) -> int | None:
    """Petakan karakter ground truth ke indeks ``C.CHARSET`` atau ``None``."""
    if ch == "l":
        # Sama seperti render_dataset: huruf kecil 'l' identik dengan 'I',
        # melatihnya sebagai 'L' membuat 'TOTAL' kapital terbaca 'TOTAI'.
        return None
    if ch == ",":
        ch = "."
    return C.CHAR_TO_IDX.get(ch.upper())


def _extract_word_glyphs(
    binary: np.ndarray, band: L.LineBox
) -> list[tuple[W.Word, list[CH.Glyph]]]:
    """Segmentasi kata dan glyph di dalam satu pita baris."""
    crop = binary[band.top : band.bottom, band.left : band.right]
    words = W.segment_words(crop, band.top, band.left)
    if not words:
        return []
    ref_w, _med_h = _line_metrics(crop, band.top, band.left)
    out: list[tuple[W.Word, list[CH.Glyph]]] = []
    for word in words:
        wband = crop[
            word.top - band.top : word.bottom - band.top,
            word.left - band.left : word.right - band.left,
        ]
        glyphs = CH.segment_glyphs(wband, word.top, word.left, reference_width=ref_w)
        if glyphs:
            out.append((word, glyphs))
    return out


def _quick_predict(
    binary: np.ndarray, glyphs: list[CH.Glyph], model: LinearCharModel
) -> str:
    """Prediksi argmax cepat untuk satu daftar glyph (hanya untuk alignment)."""
    imgs = []
    for g in glyphs:
        c = binary[g.top : g.bottom, g.left : g.right]
        if c.size == 0:
            return ""
        imgs.append(normalize_char(c))
    if not imgs:
        return ""
    F = extract_features_batch(np.stack(imgs))
    preds = model.predict(F)
    return "".join(C.IDX_TO_CHAR[int(i)] for i in preds)


def _emit_glyphs(
    binary: np.ndarray,
    glyphs: list[CH.Glyph],
    truth_chars: str,
    line_id: int,
    augment_rounds: int,
    rng: np.random.Generator,
    samples: list[tuple[np.ndarray, int, int, int]],
) -> int:
    """Tambahkan crop biner asli (bersih + augmentasi) ke daftar sampel."""
    added = 0
    for g, ch in zip(glyphs, truth_chars):
        idx = _map_char(ch)
        if idx is None:
            continue
        crop = binary[g.top : g.bottom, g.left : g.right]
        if crop.size == 0 or not crop.any():
            continue
        clean = normalize_char(crop)
        if not clean.any():
            continue
        # variant=10 menandai glyph asli bersih, 11.. = glyph asli teraugmentasi.
        samples.append((clean, idx, line_id, 10))
        added += 1
        for r in range(1, augment_rounds + 1):
            aug = normalize_char(
                augment(crop, seed=int(rng.integers(0, 2**31 - 1)))
            )
            if aug.any():
                samples.append((aug, idx, line_id, 10 + r))
    return added


def _norm_compare(s: str) -> str:
    return "".join(
        "." if ch == "," else ch.upper()
        for ch in s
        if ch.isalnum() or ch in ".,&-/%+"
    )


def harvest(
    model: LinearCharModel,
    augment_rounds: int = 2,
    seed: int = C.RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Panen karakter asli dari seluruh struk ``train`` + ``valid``."""
    rng = np.random.default_rng(seed)
    entries = RD.transcribed_images()

    samples: list[tuple[np.ndarray, int, int, int]] = []
    # ID baris negatif supaya tidak bertabrakan dengan baris sintetis (>= 0).
    # Baris dari split 'valid' diberi rentang khusus agar bisa dipantau.
    next_line_id = -1000
    stats = {
        "receipts_used": 0,
        "receipts_test_skipped": 0,
        "item_lines_matched": 0,
        "item_words_matched": 0,
        "full_lines_matched": 0,
        "full_words_matched": 0,
        "clean_real_glyphs": 0,
    }

    for im, path, entry in entries:
        if RD.is_test(im):
            stats["receipts_test_skipped"] += 1
            continue

        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        stats["receipts_used"] += 1

        # --- Tahap 1: COCO items (lokasi baris dijamin anotator) ---
        item_truths = entry.get("items", [])
        if im is not None and item_truths and len(item_truths) == len(im.lines):
            for box, truth in zip(im.lines, item_truths):
                truth_s = truth.strip()
                if not truth_s or truth_s == "-":
                    continue
                crop_g = RD.crop_line(gray, box, pad=4)
                if crop_g.size == 0:
                    continue
                prep = P.prepare(crop_g)
                bands = L.detect_lines(prep.binary)
                if not bands:
                    continue
                # Pilih pita utama (paling tinggi).
                band = max(bands, key=lambda b: b.height)
                wglyphs = _extract_word_glyphs(prep.binary, band)
                if not wglyphs:
                    continue
                all_glyphs = [g for _, gs in wglyphs for g in gs]
                truth_nospace = "".join(truth_s.split())
                line_id = next_line_id
                next_line_id -= 1

                if len(all_glyphs) == len(truth_nospace):
                    n = _emit_glyphs(
                        prep.binary,
                        all_glyphs,
                        truth_nospace,
                        line_id,
                        augment_rounds,
                        rng,
                        samples,
                    )
                    if n > 0:
                        stats["item_lines_matched"] += 1
                        stats["clean_real_glyphs"] += n
                    continue

                # Fallback per kata bila jumlah kata sama persis.
                twords = truth_s.split()
                if len(wglyphs) == len(twords):
                    matched_any = False
                    for (_w, gs), tw in zip(wglyphs, twords):
                        if len(gs) == len(tw):
                            n = _emit_glyphs(
                                prep.binary,
                                gs,
                                tw,
                                line_id,
                                augment_rounds,
                                rng,
                                samples,
                            )
                            if n > 0:
                                stats["item_words_matched"] += 1
                                stats["clean_real_glyphs"] += n
                                matched_any = True
                    if matched_any:
                        stats["item_lines_matched"] += 1

        # --- Tahap 2: Halaman penuh (`full`) ---
        full_lines = [
            ln.strip()
            for ln in entry.get("full", [])
            if ln.strip() and ln.strip() != "-"
        ]
        if not full_lines:
            continue

        prep_doc = P.prepare(gray)
        bands_doc = R.filter_bands(prep_doc.binary, L.detect_lines(prep_doc.binary))
        if not bands_doc:
            continue

        # Prediksi cepat tiap pita untuk mencocokkan posisi ke ground truth.
        band_data: list[tuple[L.LineBox, list[tuple[W.Word, list[CH.Glyph]]], str]] = []
        for b in bands_doc:
            wg = _extract_word_glyphs(prep_doc.binary, b)
            if not wg:
                band_data.append((b, [], ""))
                continue
            pred_words = [
                _quick_predict(prep_doc.binary, gs, model) for _, gs in wg
            ]
            band_data.append((b, wg, " ".join(pred_words)))

        used_bands: set[int] = set()
        n_full = len(full_lines)
        n_bands = len(band_data)

        for fi, fline in enumerate(full_lines):
            ref_norm = _norm_compare(fline)
            if len(ref_norm) < 3:
                continue
            truth_nospace = "".join(fline.split())
            twords = fline.split()

            # Cari pita terbaik yang konsisten posisinya.
            best_bi = -1
            best_sim = 0.0
            for bi, (_b, wg, pred_text) in enumerate(band_data):
                if bi in used_bands or not wg:
                    continue
                rel_diff = abs(
                    fi / max(1, n_full - 1) - bi / max(1, n_bands - 1)
                )
                if rel_diff > 0.25:
                    continue
                pred_norm = _norm_compare(pred_text)
                if not pred_norm:
                    continue
                dist = levenshtein(pred_norm, ref_norm)
                sim = 1.0 - dist / max(len(ref_norm), len(pred_norm), 1)
                if sim > best_sim:
                    best_sim = sim
                    best_bi = bi

            if best_bi < 0 or best_sim < 0.35:
                continue

            _b, wg, pred_text = band_data[best_bi]
            all_glyphs = [g for _, gs in wg for g in gs]
            line_id = next_line_id
            next_line_id -= 1

            # Kasus 2a: jumlah glyph seluruh baris cocok persis.
            if len(all_glyphs) == len(truth_nospace) and best_sim >= 0.40:
                n = _emit_glyphs(
                    prep_doc.binary,
                    all_glyphs,
                    truth_nospace,
                    line_id,
                    augment_rounds,
                    rng,
                    samples,
                )
                if n > 0:
                    used_bands.add(best_bi)
                    stats["full_lines_matched"] += 1
                    stats["clean_real_glyphs"] += n
                continue

            # Kasus 2b: jumlah kata sama persis — ambil kata yang panjangnya cocok.
            if len(wg) == len(twords) and best_sim >= 0.45:
                pred_words = pred_text.split()
                matched_any = False
                for wi, ((_w, gs), tw) in enumerate(zip(wg, twords)):
                    if len(gs) != len(tw):
                        continue
                    pw = pred_words[wi] if wi < len(pred_words) else ""
                    tw_n = _norm_compare(tw)
                    pw_n = _norm_compare(pw)
                    if not tw_n:
                        continue
                    wsim = 1.0 - levenshtein(pw_n, tw_n) / max(len(tw_n), len(pw_n), 1)
                    if wsim >= 0.40 or best_sim >= 0.65:
                        n = _emit_glyphs(
                            prep_doc.binary,
                            gs,
                            tw,
                            line_id,
                            augment_rounds,
                            rng,
                            samples,
                        )
                        if n > 0:
                            stats["full_words_matched"] += 1
                            stats["clean_real_glyphs"] += n
                            matched_any = True
                if matched_any:
                    used_bands.add(best_bi)
                    stats["full_lines_matched"] += 1
                continue

            # Kasus 2c: pencocokan kata-per-kata (panjang >= 3, urutan monoton).
            if best_sim >= 0.50:
                pred_words = pred_text.split()
                w_cursor = 0
                matched_any = False
                for tw in twords:
                    if len(tw) < 3:
                        continue
                    tw_n = _norm_compare(tw)
                    if len(tw_n) < 3:
                        continue
                    for wi in range(w_cursor, len(wg)):
                        _w, gs = wg[wi]
                        if len(gs) != len(tw):
                            continue
                        pw = pred_words[wi] if wi < len(pred_words) else ""
                        pw_n = _norm_compare(pw)
                        wsim = 1.0 - levenshtein(pw_n, tw_n) / max(len(tw_n), len(pw_n), 1)
                        if wsim >= 0.55:
                            n = _emit_glyphs(
                                prep_doc.binary,
                                gs,
                                tw,
                                line_id,
                                augment_rounds,
                                rng,
                                samples,
                            )
                            if n > 0:
                                stats["full_words_matched"] += 1
                                stats["clean_real_glyphs"] += n
                                matched_any = True
                                w_cursor = wi + 1
                            break
                if matched_any:
                    used_bands.add(best_bi)
                    stats["full_lines_matched"] += 1

    if not samples:
        raise RuntimeError("Tidak ada karakter asli yang berhasil dipanen.")

    X = np.stack([img for img, _, _, _ in samples]).astype(np.uint8)
    y = np.asarray([lbl for _, lbl, _, _ in samples], dtype=np.int64)
    text_index = np.asarray([tid for _, _, tid, _ in samples], dtype=np.int64)
    variant = np.asarray([v for _, _, _, v in samples], dtype=np.int8)

    counts = Counter(C.IDX_TO_CHAR[int(v)] for v in y)
    stats["total_samples_with_aug"] = int(len(X))
    stats["classes_covered"] = len(counts)
    stats["class_counts"] = dict(sorted(counts.items()))
    return X, y, text_index, variant, stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Panen karakter asli dari ML/Dataset Citra (train+valid)."
    )
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--augment-rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    ap.add_argument(
        "--out", type=str, default=str(C.DATA_DIR / "chars_real.npz")
    )
    args = ap.parse_args()

    model = load_model(args.model)
    X, y, text_index, variant, stats = harvest(
        model, augment_rounds=args.augment_rounds, seed=args.seed
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, text_index=text_index, variant=variant)

    meta_path = C.OUTPUT_DIR / "real_harvest_stats.json"
    meta_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Tersimpan: {out} ({out.stat().st_size / 1e6:.2f} MB)")
    print(
        f"  struk dipakai={stats['receipts_used']} "
        f"(test dilewati={stats['receipts_test_skipped']})"
    )
    print(
        f"  baris item={stats['item_lines_matched']} "
        f"baris full={stats['full_lines_matched']} "
        f"glyph bersih={stats['clean_real_glyphs']} "
        f"total (+aug)={stats['total_samples_with_aug']} "
        f"kelas={stats['classes_covered']}/{len(C.CHARSET)}"
    )
    print(
        "  distribusi:",
        " ".join(f"{k}:{v}" for k, v in stats["class_counts"].items()),
    )


if __name__ == "__main__":
    main()
