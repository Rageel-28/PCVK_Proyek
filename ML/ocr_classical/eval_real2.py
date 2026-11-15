"""Harness evaluasi pipeline OCR pada foto struk ASLI.

Berbeda dengan evaluate.py (sintetis) dan eval_real.py (manifest baris),
skrip ini mengukur hal yang benar-benar dibutuhkan aplikasi:
  - CER per baris item (best-match terhadap baris OCR)
  - total harga terbaca persis (angka dinormalisasi)
  - nama toko terbaca (fuzzy match)
  - foto "readable" (teks non-kosong + confidence cukup)

Ground truth: ML/dataset_struk_belanja/ground_truth.json (20 foto, transkripsi manual).

Jalankan:
    python eval_real2.py [--manifest PATH] [--out PATH] [--show]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

import config as C
from eval_real import cer, levenshtein
from ocr_pipeline import ClassicalOCR, OcrResult


def normalize_price(s: str) -> int | None:
    """Normalisasi harga struk Indonesia ke integer.

    "26.000" -> 26000, "Rp 21.000" -> 21000, "1,018,000" -> 1018000.
    Titik dan koma diperlakukan sebagai pemisah ribuan (dibuang semua);
    hasil bukan angka -> None.
    """
    if not s:
        return None
    t = s.upper().replace("RP", "").replace(" ", "")
    t = t.replace(".", "").replace(",", "")
    if not t.isdigit():
        return None
    return int(t)


def load_manifest(path: Path | None = None) -> list[dict]:
    """Muat ground truth foto asli."""
    p = path or (C.REAL_DATA_DIR / "ground_truth.json")
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
_PRICE_RE = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+")


def _line_has_total(line: str) -> bool:
    """Baris mengandung kata TOTAL (fuzzy: Levenshtein <= 1 per token)."""
    for tok in line.upper().split():
        tok = re.sub(r"[^A-Z0-9]", "", tok)
        if 3 <= len(tok) <= 7 and levenshtein(tok, "TOTAL") <= 1:
            return True
    return False


def _norm_text(s: str) -> str:
    """Uppercase + rapatkan spasi (untuk perbandingan baris)."""
    return " ".join(s.upper().split())


def _norm_alnum(s: str) -> str:
    """Uppercase + buang semua non-alnum (untuk fuzzy match toko)."""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def evaluate(ocr: ClassicalOCR, manifest: list[dict]) -> dict:
    """Jalankan pipeline pada tiap gambar manifest dan hitung metrik.

    Return:
        {
          "mean_cer": float,          # rata-rata CER baris gt (best-match)
          "total_exact_rate": float,  # fraksi gambar yang totalnya terbaca persis
          "store_exact_rate": float,  # fraksi gambar yang nama tokonya terbaca (fuzzy)
          "readable_rate": float,     # fraksi gambar dengan teks non-kosong + conf >= ambang
          "n_images": int,
          "per_image": [
            {"id", "line_cer", "n_gt_lines", "total_exact", "store_exact",
             "readable", "mean_conf"}, ...
          ],
        }
    """
    per_image: list[dict] = []
    all_line_cers: list[float] = []
    total_hits = total_applicable = 0
    store_hits = store_applicable = 0
    readable_count = 0

    for e in manifest:
        img = cv2.imread(str(C.REAL_DATA_DIR / e["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            per_image.append({"id": e["id"], "error": "gagal baca gambar"})
            continue
        result = ocr.run(img)
        ocr_lines = [_norm_text(l) for l in result.text.splitlines() if l.strip()]

        # --- CER per baris ground truth (best-match) ----------------------
        line_cers: list[float] = []
        for gt_line in e.get("lines", []):
            ref = _norm_text(gt_line)
            if not ref:
                continue
            # Cap 1.0: Levenshtein bisa > len(ref) bila baris OCR lebih panjang.
            best = min((min(cer(ref, h), 1.0) for h in ocr_lines), default=1.0)
            line_cers.append(best)
        all_line_cers.extend(line_cers)

        # --- total harga (ekstraksi longgar, cermin parser aplikasi) ------
        total_ok: bool | None = None
        if e.get("total") is not None:
            gt_total = normalize_price(e["total"])
            if gt_total is not None:
                total_applicable += 1
                tokens = [t for t in (normalize_price(x) for x in _PRICE_RE.findall(result.text))
                          if t is not None]
                # Ekstraksi longgar dari baris TOTAL: token dengan >= 3 digit
                # (non-digit dibuang) — OCR noisy, parser aplikasi longgar.
                for line in result.text.splitlines():
                    if _line_has_total(line):
                        for tok in line.split():
                            digits = re.sub(r"[^0-9]", "", tok)
                            if len(digits) >= 3:
                                tokens.append(int(digits))
                total_ok = gt_total in tokens
                if total_ok:
                    total_hits += 1

        # --- nama toko (fuzzy Levenshtein) ---------------------------------
        store_ok: bool | None = None
        if e.get("store") is not None:
            ref = _norm_alnum(e["store"])
            if ref:
                store_applicable += 1
                store_ok = False
                for h in ocr_lines:
                    hn = _norm_alnum(h)
                    if not hn:
                        continue
                    d = levenshtein(ref, hn)
                    if d <= 0.2 * max(len(ref), len(hn)):
                        store_ok = True
                        break
                if store_ok:
                    store_hits += 1

        readable = (len(result.text.strip()) > 0
                    and result.mean_confidence >= C.CONFIDENCE_THRESHOLD)
        if readable:
            readable_count += 1

        per_image.append({
            "id": e["id"],
            "line_cer": round(float(np.mean(line_cers)), 4) if line_cers else None,
            "n_gt_lines": len(line_cers),
            "total_exact": total_ok,
            "store_exact": store_ok,
            "readable": readable,
            "mean_conf": round(result.mean_confidence, 3),
            "text_head": result.text[:300].replace("\n", " | "),
        })

    n = len(manifest)
    return {
        "mean_cer": float(np.mean(all_line_cers)) if all_line_cers else 1.0,
        "total_exact_rate": total_hits / total_applicable if total_applicable else 0.0,
        "store_exact_rate": store_hits / store_applicable if store_applicable else 0.0,
        "readable_rate": readable_count / n if n else 0.0,
        "n_images": n,
        "per_image": per_image,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluasi OCR pada foto struk asli")
    ap.add_argument("--manifest", default=None,
                    help="path JSON ground truth (default: dataset_struk_belanja/ground_truth.json)")
    ap.add_argument("--out", default=None, help="simpan hasil JSON ke path ini")
    ap.add_argument("--show", action="store_true", help="cetak teks OCR tiap gambar")
    args = ap.parse_args()

    manifest = load_manifest(Path(args.manifest) if args.manifest else None)
    ocr = ClassicalOCR()
    result = evaluate(ocr, manifest)

    for row in result["per_image"]:
        line_cer = f"{row['line_cer']*100:6.1f}%" if row.get("line_cer") is not None else "   n/a"
        tot = {True: "  OK", False: " GAGAL", None: "  n/a"}[row.get("total_exact")]
        sto = {True: "  OK", False: " GAGAL", None: "  n/a"}[row.get("store_exact")]
        rd = "ya" if row.get("readable") else "tidak"
        print(f"{row['id']:5s} CER={line_cer}  total={tot}  toko={sto}  "
              f"readable={rd}  conf={row.get('mean_conf', 0):.2f}")
        if args.show and "error" not in row:
            e = next(x for x in manifest if x["id"] == row["id"])
            img = cv2.imread(str(C.REAL_DATA_DIR / e["file"]), cv2.IMREAD_GRAYSCALE)
            print(ocr.run(img).text[:400])
            print("-" * 60)

    print(f"\nRATA-RATA  CER={result['mean_cer']*100:.2f}%  "
          f"total persis={result['total_exact_rate']*100:.1f}%  "
          f"toko={result['store_exact_rate']*100:.1f}%  "
          f"readable={result['readable_rate']*100:.1f}%  (n={result['n_images']})")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"tersimpan: {out}")


if __name__ == "__main__":
    main()
