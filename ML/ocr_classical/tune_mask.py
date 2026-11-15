"""Grid search parameter pembersihan mask tinta + blok adaptive.

Mencoba kombinasi SPECKLE_AREA_RATIO x MASK_OPEN_KERNEL x blok adaptive
pada 20 foto evaluasi, lalu mencetak tabel hasil. Tidak mengubah apa pun
— parameter terbaik dipilih manual dan ditulis ke config.py.

Jalankan:
    python tune_mask.py
"""
from __future__ import annotations

import cv2
import numpy as np

import config as C
import preprocess as PP
from eval_real2 import evaluate, load_manifest
from ocr_pipeline import ClassicalOCR


def main() -> None:
    manifest = load_manifest()
    images = []
    for e in manifest:
        img = cv2.imread(str(C.REAL_DATA_DIR / e["file"]), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images.append((e, img))

    rows = []
    for ratio in (0.0, 0.000005, 0.00002, 0.00008, 0.0002):
        for open_k in (0, 2):
            for block in (15, 21, 31):
                C.SPECKLE_AREA_RATIO = ratio
                C.MASK_OPEN_KERNEL = open_k
                C.ADAPTIVE_BLOCK = block
                ocr = ClassicalOCR()
                result = evaluate(ocr, [e for e, _ in images])
                # kepadatan tinta rata-rata
                dens = []
                for _e, img in images:
                    g = PP.denoise(img, 3)
                    ink = PP.binarize(g, "adaptive")
                    dens.append(float((ink > 0).mean()))
                rows.append({
                    "ratio": ratio, "open": open_k, "block": block,
                    "readable": result["readable_rate"],
                    "total": result["total_exact_rate"],
                    "cer": result["mean_cer"],
                    "ink%": float(np.mean(dens)) * 100,
                })
                print(f"ratio={ratio:<9} open={open_k} block={block:<3} "
                      f"readable={result['readable_rate']*100:5.1f}% "
                      f"total={result['total_exact_rate']*100:5.1f}% "
                      f"CER={result['mean_cer']*100:5.1f}% "
                      f"ink={float(np.mean(dens))*100:5.2f}%")

    rows.sort(key=lambda r: (-r["readable"], -r["total"], r["cer"]))
    print("\n=== 5 TERBAIK (readable desc, total desc, CER asc) ===")
    for r in rows[:5]:
        print(r)


if __name__ == "__main__":
    main()
