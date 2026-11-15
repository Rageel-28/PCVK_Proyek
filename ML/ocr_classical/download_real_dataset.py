"""Unduh dataset struk_belanja (Roboflow Universe) ke ML/dataset_struk_belanja/.

Dataset: halimahs-workspace-tbrsb/struk_belanja versi 1 (526 gambar 640x640,
3 kelas: struk-belanja, nama_toko, total_harga). Lisensi CC BY 4.0.
Sumber: https://universe.roboflow.com/halimahs-workspace-tbrsb/struk_belanja

API key dibaca dari env var ROBOFLOW_API_KEY (jangan hardcode key di repo).

Jalankan:
    export ROBOFLOW_API_KEY="..."
    python download_real_dataset.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import config as C


def main() -> None:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("Env var ROBOFLOW_API_KEY belum di-set.")

    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    ws = rf.workspace("halimahs-workspace-tbrsb")
    proj = ws.project("struk_belanja")
    ds = proj.version(1)

    out = C.REAL_DATA_DIR
    out.mkdir(parents=True, exist_ok=True)
    ds.download("coco", location=str(out))

    for split in ("train", "valid", "test"):
        n = len(list((out / split).glob("*.jpg")))
        print(f"  {split}: {n} gambar")
    print(f"selesai: {out}")


if __name__ == "__main__":
    main()
