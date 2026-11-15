"""Konfigurasi bersama pipeline OCR klasik.

Semua parameter yang memengaruhi hasil dikumpulkan di sini supaya
eksperimen dapat direproduksi dan ablasi mudah dilakukan.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Lokasi
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
ML_DIR = ROOT.parent
PROJECT_DIR = ML_DIR.parent

DATASET_CSV = ML_DIR / "Dataset_SmartReceipt_Sintetis.csv"
COCO_DIR = ML_DIR / "OCR Struk Belanja.v2i.coco"
REAL_DATA_DIR = ML_DIR / "dataset_struk_belanja"
ASSET_DIR = PROJECT_DIR / "smart_receipt" / "assets"

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"

for _d in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Karakter yang dikenali
# ---------------------------------------------------------------------------
# Huruf besar saja: struk thermal hampir selalu kapital, dan menyatukan
# huruf besar/kecil membuat kelas saling tumpang tindih (O vs o, C vs c).
DIGITS = "0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SYMBOLS = ".&-/%+"
CHARSET = DIGITS + UPPER + SYMBOLS
CHAR_TO_IDX = {c: i for i, c in enumerate(CHARSET)}
IDX_TO_CHAR = {i: c for c, i in CHAR_TO_IDX.items()}
DIGIT_SET = set(DIGITS)

# Template matching digit: skor margin minimal agar template dipakai
# (mengganti prediksi SVM). Skor = (jarak digit ke-2 - jarak digit terbaik)
# / jarak terbaik — makin tinggi makin yakin.
DIGIT_TEMPLATE_MIN_SCORE = 0.5

# ---------------------------------------------------------------------------
# Ukuran kanvas karakter
# ---------------------------------------------------------------------------
CHAR_SIZE = 32          # kanvas normalisasi 32x32
HOG_CELL = 8            # 32/8 = 4 sel per sisi
HOG_BINS = 9
HOG_BLOCK = 2           # 3x3 blok bertumpuk

# 324 dimensi: (4-2+1)^2 blok x 2x2 sel x 9 bin
HOG_DIM = ((CHAR_SIZE // HOG_CELL) - HOG_BLOCK + 1) ** 2 * HOG_BLOCK ** 2 * HOG_BINS

# ---------------------------------------------------------------------------
# Binarisasi
# ---------------------------------------------------------------------------
SAUVOLA_WINDOW = 25
SAUVOLA_K = 0.2
SAUVOLA_R = 128.0

# Pembersihan mask tinta: bintik noise dibuang bila lebih kecil dari
# max(CHAR_MIN_INK, SPECKLE_AREA_RATIO * luas citra) — relatif agar sama
# efektifnya di foto 640 px maupun 4000 px. Nilai dari grid search
# tune_mask.py pada 20 foto evaluasi (2026-11-15).
SPECKLE_AREA_RATIO = 0.00008
# Opening morfologi setelah binarisasi (0 = off; k = kernel kxk).
MASK_OPEN_KERNEL = 0
# Blok adaptive mean (grid search tune_mask.py).
ADAPTIVE_BLOCK = 21

# Deskew: rentang pencarian sudut (derajat).
DESKEW_MAX_ANGLE = 20.0

# Koreksi leksikon: jarak edit maksimal dan margin minimal antar kandidat.
# Koreksi hanya diterapkan bila kandidat terbaik JAUH lebih dekat dari
# kandidat kedua (margin >= LEXICON_MARGIN) — anti "memperbaiki jadi salah".
LEXICON_MAX_DIST = 2
LEXICON_MARGIN = 1

# Self-training: ambang penerimaan pseudo-label dari foto asli.
SELFTRAIN_MIN_CONF = 0.75   # confidence minimal karakter
SELFTRAIN_MIN_MARGIN = 0.3  # margin skor top-1 vs top-2 minimal
# Cap per kelas: model lemah cenderung overconfident pada kelas mudah
# (mis. '-'), jadi tiap kelas hanya menyumbang patch teratas (skor
# conf+margin) agar data gabungan tidak didominasi satu kelas.
SELFTRAIN_MAX_PER_CLASS = 300

# Upscale adaptif: teks kecil sulit disegmentasi, jadi citra diperbesar
# sampai tinggi baris mendekati target. Ini menaikkan akurasi segmentasi
# secara signifikan tanpa mengubah model klasifikasi.
TARGET_LINE_HEIGHT = 26.0
MAX_UPSCALE = 3.0

# Deteksi area kertas struk
PAPER_MIN_ASPECT = 0.8      # tinggi/lebar minimal
PAPER_MAX_ASPECT = 6.0      # tinggi/lebar maksimal (struk panjang)

# Koreksi rotasi struk (keputusan orientasi berbasis struktur teks)
ROTATE_DECIDE_SMALL = 512     # ukuran keputusan utk input <= 1024 px (px)
ROTATE_DECIDE_LARGE = 1024    # ukuran keputusan utk input > 1024 px (px)
ROTATE_MIN_HEIGHT = 4         # tinggi komponen minimal (buang dash, px)
ROTATE_SCORE_FRAC = 0.40      # fraksi maksimum profil untuk menghitung run
ROTATE_MARGIN = 3.0           # margin gate: putar 90° hanya bila skor > 3x

# ---------------------------------------------------------------------------
# Segmentasi
# ---------------------------------------------------------------------------
LINE_MIN_INK_RATIO = 0.01   # baris dianggap berisi bila tinta > 1% lebar
LINE_PHOTO_EMPTY_RATIO = 0.05  # <5% baris kosong -> dianggap foto (pakai Otsu 1D)
LINE_GAP_MERGE = 2          # gabungkan celah baris <= 2 px
CHAR_MIN_WIDTH = 2
CHAR_MAX_WIDTH_RATIO = 0.35  # karakter lebih lebar dari 35% baris -> gabung
CHAR_MIN_INK = 4
CHAR_CLOSE_KERNEL = 2        # closing adaptif bila huruf terpecah
CHAR_SPLIT_RATIO = 1.6       # bbox > 1.6x lebar median -> dipecah
CHAR_OVERSPLIT_RATIO = 1.6   # komponen > 1.6x perkiraan -> coba closing
SPACE_GAP_RATIO = 2.0        # celah > 2x median celah baris -> batas kata

# ---------------------------------------------------------------------------
# Klasifikasi
# ---------------------------------------------------------------------------
SVM_C = 1.0
SVM_MAX_ITER = 20000
CONFIDENCE_THRESHOLD = 0.55  # di bawah ini -> tandai tidak yakin

# ---------------------------------------------------------------------------
# Render data sintetis
# ---------------------------------------------------------------------------
FONTS = [
    "OCRAEXT.TTF",
    "consola.ttf",
    "consolab.ttf",
    "cour.ttf",
    "courbd.ttf",
    "lucon.ttf",
    "CascadiaMono.ttf",
]

# --- Font per platform ---------------------------------------------------
# Font di atas adalah font Windows. Di macOS/Unix tidak ada satu pun, jadi
# dipakai padanan monospace yang tersedia di sana. Semua kandidat dicoba;
# yang tidak ada otomatis dilewati oleh render_synthetic.py.
FONTS_MACOS = [
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/System/Library/Fonts/Supplemental/PTMono.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
]

FONTS_UNIX = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]

# Font proporsional: struk asli banyak memakai font non-monospace
# (kafe, toko, GoFood). Campuran monospace + proporsional membuat model
# tidak bergantung pada satu keluarga font.
FONTS_PROP_MACOS = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
]
FONTS_PROP_WINDOWS = ["arial.ttf", "tahoma.ttf", "verdanab.ttf"]
FONTS_PROP_UNIX = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _detect_fonts() -> tuple[Path, list[str], list[str]]:
    """Pilih direktori font dan daftar nama berkas (monospace + proporsional)."""
    import sys

    if sys.platform == "win32":
        return Path(r"C:\Windows\Fonts"), FONTS, FONTS_PROP_WINDOWS
    if sys.platform == "darwin":
        # Penunjuk absolut; FONT_DIR sengaja diarahkan ke root agar
        # "FONT_DIR / name" tetap menghasilkan path absolut yang benar.
        return Path("/"), [p.lstrip("/") for p in FONTS_MACOS], \
            [p.lstrip("/") for p in FONTS_PROP_MACOS]
    return Path("/"), [p.lstrip("/") for p in FONTS_UNIX], \
        [p.lstrip("/") for p in FONTS_PROP_UNIX]


FONT_DIR, FONTS, FONTS_PROPORSIONAL = _detect_fonts()

# Warna tinta (0 = hitam pekat ... 160 = thermal pudar). Struk asli sering
# punya tinta abu-abu, bukan hitam.
TEXT_FILL_VALUES = [0, 20, 40, 60, 80, 100, 120, 140, 160]
# Kualitas JPEG (artefak kompresi kamera HP).
JPEG_QUALITIES = [40, 50, 60, 70, 80]

RENDER_SIZES = [22, 26, 30, 34]
RENDER_SCALE = 2          # render 2x lalu turunkan -> anti-aliasing mirip thermal
RENDER_MARGIN = 8
