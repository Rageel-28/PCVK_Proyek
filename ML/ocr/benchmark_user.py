"""Benchmark exact-line pada 5 foto target pengguna (``testdata/user``).

Ground truth ada di ``testdata/user/transcripts.json`` (transkripsi manual
dari foto). Skrip ini mengukur metrik yang diminta sejak awal: berapa persen
baris struk yang terbaca **persis sama** setelah normalisasi tanda baca.

Jalankan::

    cd ML && python3 -m ocr.benchmark_user

Keluaran: exact-line per foto + total, CER dokumen, dan daftar baris yang
masih salah agar tiap perbaikan bisa diuji apakah benar-benar menambah akurasi.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

import ocr.config as C
from ocr.benchmark_real import _cer_doc, _norm_eval, load_model
from ocr.evaluate import _match_lines
from ocr.lexicon import Lexicon
from ocr.lm import CharLM
from ocr.pipeline import recognize_page
from ocr.templates import Templates

USER_DIR = C.PROJECT_DIR / "testdata" / "user"


def _load_transcripts() -> dict:
    raw = json.loads((USER_DIR / "transcripts.json").read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def run(model_path: Path | None = None, verbose: bool = True) -> dict:
    model = load_model(model_path)
    lm = CharLM.load(C.MODEL_DIR / "lm.json")
    lex = Lexicon.load(C.MODEL_DIR / "lexicon.json")
    tpl = Templates.load(C.MODEL_DIR / "templates.json")

    transcripts = _load_transcripts()
    total_lines = 0
    exact_lines = 0
    cers: list[float] = []
    per_file: dict = {}

    for name, entry in sorted(transcripts.items()):
        path = USER_DIR / name
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        truth = entry["full"]
        res = recognize_page(gray, model, lm=lm, lexicon=lex, templates=tpl)
        got = [line.text for line in res.lines]

        truth_n = [_norm_eval(t) for t in truth]
        got_n = [_norm_eval(g) for g in got]
        pairs = _match_lines(truth_n, got_n)
        exact = sum(1 for t, g in pairs if g is not None and t == g)
        total_lines += len(truth)
        exact_lines += exact
        cer = _cer_doc("\n".join(got), "\n".join(truth))
        cers.append(cer)
        per_file[name] = {
            "lines": len(truth),
            "read": len(got),
            "exact": exact,
            "cer": round(cer, 4),
        }
        if verbose:
            print(f"{name}: exact {exact}/{len(truth)}  CER {cer*100:.1f}%  "
                  f"(terbaca {len(got)} baris)")
            for t, g in pairs:
                if g is None or t != g:
                    print(f"    T: {t}")
                    print(f"    P: {g}")
    exact_rate = exact_lines / total_lines if total_lines else 0.0
    print(f"\nTOTAL exact-line {exact_lines}/{total_lines} "
          f"({exact_rate*100:.1f}%)  mean CER {np.mean(cers)*100:.2f}%")
    return {
        "files": per_file,
        "exact_lines": exact_lines,
        "total_lines": total_lines,
        "exact_line": round(exact_rate, 4),
        "cer": round(float(np.mean(cers)) if cers else 1.0, 4),
    }


if __name__ == "__main__":
    run()
    sys.exit(0)