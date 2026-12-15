"""Akses dataset struk **asli** (``ML/Dataset Citra``) beserta anotasinya.

Sumber data (dibawa dari branch ``main``):

    ML/Dataset Citra/                          622 foto struk Indomaret/Alfamart
    ML/Dataset Citra/transcripts_real.json     transkripsi manual 57 struk
    ML/Receipt Indomaret.v1i.coco.zip          500 gambar, 2.157 bbox baris
    ML/Alfamart Indomaret Struk.v1i.coco.zip   122 gambar, 630 bbox baris

Kenapa modul ini ada
--------------------
Classifier karakter awalnya dilatih **hanya** dari font sintetis. Itu sangat
akurat pada struk bersih, tetapi pada foto struk sungguhan (kertas kusut,
tinta thermal pudar, font printer yang sempit) CER-nya melonjak. Modul ini
menyediakan citra + label asli supaya:

1. glyph asli bisa dipanen sebagai data latih tambahan
   (lihat :mod:`ocr.harvest_real`), dan
2. evaluasi dilakukan pada struk sungguhan, bukan hanya fixture render
   (lihat :mod:`ocr.benchmark`).

Split ``test`` dari COCO **tidak pernah** dipakai untuk melatih apa pun.

Catatan soal dua export
-----------------------
Folder ``Dataset Citra`` dan kedua ZIP berasal dari project Roboflow yang sama
tetapi diekspor berbeda, sehingga akhiran ``.rf.<hash>`` tidak sama.
Pencocokan dilakukan lewat *stem* sebelum ``.rf.``. ``Receipt Indomaret``
diekspor dengan *Resize 640x640 (Stretch)*, jadi bbox dipetakan balik ke
ukuran piksel asli (stretch terpisah per sumbu, pemetaan tetap eksak).
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import ocr.config as C

REAL_ROOT = C.ML_DIR / "Dataset Citra"
TRANSCRIPTS = REAL_ROOT / "transcripts_real.json"

SOURCES = {
    "receipt_indomaret": C.ML_DIR / "Receipt Indomaret.v1i.coco.zip",
    "alfamart_indomaret": C.ML_DIR / "Alfamart Indomaret Struk.v1i.coco.zip",
}

SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class LineBox:
    """Satu bbox baris teks dalam koordinat piksel citra lokal."""

    left: int
    top: int
    right: int
    bottom: int
    category: str


@dataclass(frozen=True)
class RealImage:
    """Satu foto struk asli + anotasi barisnya."""

    path: Path
    stem: str
    source: str
    split: str
    width: int
    height: int
    lines: tuple[LineBox, ...]

    @property
    def is_photo(self) -> bool:
        return self.stem.startswith("CamScanner")


def stem_of(name: str) -> str:
    """Buang akhiran ``.rf.<hash>`` dan ekstensi."""
    base = Path(name).name
    idx = base.find(".rf.")
    if idx >= 0:
        base = base[:idx]
    return base


def local_index() -> dict[str, Path]:
    """Peta stem -> path gambar lokal."""
    if not REAL_ROOT.exists():
        return {}
    out: dict[str, Path] = {}
    for p in REAL_ROOT.iterdir():
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            out.setdefault(stem_of(p.name), p)
    return out


def load_transcripts() -> dict[str, dict]:
    """Transkripsi manual: ``{stem: {"kind", "items", "full"}}``."""
    data = json.loads(TRANSCRIPTS.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def load_real_images(
    splits: tuple[str, ...] = SPLITS,
    stems: set[str] | None = None,
    require_lines: bool = False,
) -> list[RealImage]:
    """Muat foto asli beserta bbox baris COCO-nya (dalam piksel lokal)."""
    local = local_index()
    out: list[RealImage] = []
    seen: set[str] = set()
    for source_name, zip_path in SOURCES.items():
        if not zip_path.exists():
            continue
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            for split in splits:
                member = f"{split}/_annotations.coco.json"
                if member not in names:
                    continue
                coco = json.loads(zf.read(member).decode("utf-8"))
                cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
                by_image: dict[int, list[dict]] = {}
                for ann in coco.get("annotations", []):
                    by_image.setdefault(ann["image_id"], []).append(ann)
                for info in coco.get("images", []):
                    stem = stem_of(info["file_name"])
                    if stems is not None and stem not in stems:
                        continue
                    if stem in seen:
                        continue
                    path = local.get(stem)
                    if path is None:
                        continue
                    with Image.open(path) as im_hdr:
                        w, h = im_hdr.size
                    sx = w / float(info.get("width", w))
                    sy = h / float(info.get("height", h))
                    boxes: list[LineBox] = []
                    for ann in by_image.get(info["id"], []):
                        x, y, bw, bh = ann["bbox"]
                        left = max(0, min(int(round(x * sx)), w - 1))
                        top = max(0, min(int(round(y * sy)), h - 1))
                        right = max(left, min(int(round((x + bw) * sx)) - 1, w - 1))
                        bottom = max(top, min(int(round((y + bh) * sy)) - 1, h - 1))
                        if right - left < 4 or bottom - top < 3:
                            continue
                        boxes.append(
                            LineBox(left, top, right, bottom, cats.get(ann["category_id"], "?"))
                        )
                    if require_lines and not boxes:
                        continue
                    boxes.sort(key=lambda b: b.top)
                    seen.add(stem)
                    out.append(
                        RealImage(path, stem, source_name, split, w, h, tuple(boxes))
                    )
    out.sort(key=lambda r: (r.source, r.split, r.stem))
    return out


def transcribed_images() -> list[tuple[RealImage | None, Path, dict]]:
    """Semua struk bertranskripsi: ``(RealImage|None, path, entry)``.

    ``RealImage`` bisa ``None`` bila struk tidak punya anotasi COCO; struk
    seperti itu dianggap bukan split ``test``.
    """
    data = load_transcripts()
    images = {im.stem: im for im in load_real_images(stems=set(data))}
    local = local_index()
    out = []
    for stem, entry in data.items():
        im = images.get(stem)
        path = im.path if im is not None else local.get(stem)
        if path is None:
            continue
        out.append((im, path, entry))
    return out


def is_test(im: RealImage | None) -> bool:
    return im is not None and im.split == "test"


def crop_line(gray: np.ndarray, box: LineBox, pad: int = 4) -> np.ndarray:
    """Potong satu baris dari citra grayscale dengan sedikit margin."""
    h, w = gray.shape[:2]
    l = max(0, box.left - pad)
    t = max(0, box.top - pad)
    r = min(w - 1, box.right + pad)
    b = min(h - 1, box.bottom + pad)
    if r <= l or b <= t:
        return np.full((1, 1), 255, np.uint8)
    return gray[t : b + 1, l : r + 1]
