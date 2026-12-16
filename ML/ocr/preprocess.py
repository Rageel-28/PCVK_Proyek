"""Praproses citra struk: grayscale → denoise → binarisasi Sauvola → upscale.

Kenapa Sauvola, bukan Otsu global? Foto struk punya pencahayaan tidak rata
(bayangan tangan, lampu dari satu sisi). Otsu memilih satu ambang untuk
seluruh gambar, sehingga sisi yang gelap jadi tinta semua dan sisi terang
jadi kertas semua. Sauvola menghitung ambang per jendela lokal, jadi
keduanya tertangani.

Konvensi keluaran: ``255 = tinta``, ``0 = kertas``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import ocr.config as C


def to_gray(image: np.ndarray) -> np.ndarray:
    """Pastikan citra menjadi grayscale uint8."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.uint8) if arr.dtype != np.uint8 else arr
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        code = cv2.COLOR_BGR2GRAY if arr.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        return cv2.cvtColor(arr.astype(np.uint8), code)
    raise ValueError(f"bentuk citra tidak didukung: {arr.shape}")


def denoise(gray: np.ndarray) -> np.ndarray:
    """Redam noise sensor tanpa menggerus goresan tipis.

    Median 3x3 membunuh salt & pepper, lalu bilateral halus menjaga tepi
    huruf tetap tajam — penting karena binarisasi berikutnya sangat
    bergantung pada tepi.
    """
    out = cv2.medianBlur(gray, 3)
    out = cv2.bilateralFilter(out, d=5, sigmaColor=40, sigmaSpace=40)
    return out


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Ratakan bayangan dan pencahayaan tak merata memakai rasio latar lokal.

    Hanya aktif untuk halaman utuh (``min(h, w) >= ILLUM_MIN_SIDE``) supaya
    crop baris tunggal dan gambar uji kecil tidak berubah. Estimasi latar
    memakai max-filter separabel + box-filter integer yang identik dengan
    port Dart.
    """
    h, w = gray.shape
    if min(h, w) < C.ILLUM_MIN_SIDE:
        return gray
    k = min(51, max(15, (min(h, w) // 25) | 1))
    half = k // 2

    p = np.pad(gray, ((0, 0), (half, half)), mode="edge")
    hmax = p[:, :w].copy()
    for d in range(1, k):
        np.maximum(hmax, p[:, d : d + w], out=hmax)

    pv = np.pad(hmax, ((half, half), (0, 0)), mode="edge")
    bg = pv[:h, :].copy()
    for d in range(1, k):
        np.maximum(bg, pv[d : d + h, :], out=bg)

    pb = np.pad(bg.astype(np.int64), ((half, half), (half, half)), mode="edge")
    cs = np.zeros((h + 2 * half + 1, w + 2 * half + 1), dtype=np.int64)
    cs[1:, 1:] = pb.cumsum(axis=0).cumsum(axis=1)
    bsum = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    area = k * k
    out = (gray.astype(np.int64) * (area * 255)) // np.maximum(bsum, 1)
    return np.clip(out, 0, 255).astype(np.uint8)


def gentle_contrast_lift(gray: np.ndarray, orig_p90: float | None = None) -> np.ndarray:
    """Perkuat kontras lembut khusus foto kamera bertinta pudar (p1 > 45).

    Dilewati pada scan/render berlatar putih murni (``orig_p90 >= 248``) agar
    piksel anti-aliasing di antara angka berdekatan (``00``) tidak ikut
    menghitam dan menyatu.
    """
    if gray.size == 0:
        return gray
    if orig_p90 is not None and orig_p90 >= 248.0:
        return gray
    lo = float(np.percentile(gray, 1))
    hi = float(np.percentile(gray, 90))
    if hi - lo < 25.0 or lo <= C.CONTRAST_LIFT_P1_MIN:
        return gray
    shift = lo * 0.75
    scale = 250.0 / max(1.0, hi - shift)
    out = np.rint((gray.astype(np.float32) - shift) * scale)
    return np.clip(out, 0, 255).astype(np.uint8)


def _close_2x2(binary: np.ndarray) -> np.ndarray:
    """Closing biner 2x2 simetris (menutup putus 1 px pada goresan thermal)."""
    h, w = binary.shape
    if h < 2 or w < 2:
        return binary
    ink = binary > 0
    # Dilasi 2x2 dengan jangkar kiri-atas (0, 0).
    d = ink.copy()
    d[:, :-1] |= ink[:, 1:]
    d[:-1, :] |= ink[1:, :]
    d[:-1, :-1] |= ink[1:, 1:]
    # Erosi 2x2 dengan jangkar komplementer kanan-bawah (1, 1) -> bebas geser.
    e = d.copy()
    e[:, 1:] &= d[:, :-1]
    e[1:, :] &= d[:-1, :]
    e[1:, 1:] &= d[:-1, :-1]
    return (e.astype(np.uint8)) * C.INK


def sauvola(
    gray: np.ndarray,
    window: int | None = None,
    k: float | None = None,
    r: float | None = None,
) -> np.ndarray:
    """Binarisasi Sauvola: ambang lokal dari mean dan stddev jendela.

    Rumus: ``T = m * (1 + k * (s / R - 1))`` dengan ``m`` rata-rata lokal,
    ``s`` simpangan baku lokal, ``R`` rentang dinamis (128 untuk 8-bit),
    dan ``k`` sekitar 0.2.

    Returns:
        uint8 dengan 255 = tinta, 0 = kertas.
    """
    if window is None:
        window = C.SAUVOLA_WINDOW
    if k is None:
        k = C.SAUVOLA_K
    if r is None:
        r = C.SAUVOLA_R

    img = gray.astype(np.float32)
    # Jendela harus ganjil dan tidak lebih besar dari citra.
    window = int(window)
    if window % 2 == 0:
        window += 1
    max_side = min(img.shape)
    if max_side >= 3:
        window = max(3, min(window, max_side if max_side % 2 else max_side - 1))
    else:
        return np.zeros(img.shape, dtype=np.uint8)

    mean = cv2.blur(img, (window, window))
    mean_sq = cv2.blur(img * img, (window, window))
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(var)

    threshold = mean * (1.0 + k * (std / r - 1.0))
    # Piksel lebih gelap dari ambang lokal = tinta.
    local = img < threshold

    # Sauvola gagal di daerah gelap yang lebar dan seragam: di situ mean
    # lokal ikut turun, jadi ambangnya berada di bawah piksel itu sendiri.
    # Barcode dan blok tinta padat jadi berlubang. Tambal hanya pada piksel
    # yang benar-benar sangat gelap (bukan bayangan/lipatan kertas) agar
    # foto dengan pencahayaan tidak merata tidak berubah jadi tinta penuh.
    if img.size:
        paper = float(np.percentile(img, 80))
        ink_ref = float(np.percentile(img, 2))
        if paper - ink_ref > 20:
            solid_thr = min(
                C.SAUVOLA_SOLID_MAX,
                ink_ref + C.SAUVOLA_SOLID_FRAC * (paper - ink_ref),
            )
            solid = img < solid_thr
            local = local | solid

    return (local.astype(np.uint8)) * C.INK


def binarize(gray: np.ndarray, window: int | None = None) -> np.ndarray:
    """Denoise + Sauvola. Keluaran 255 = tinta, 0 = kertas."""
    return sauvola(denoise(gray), window=window)


@dataclass(frozen=True)
class Prepared:
    """Hasil praproses lengkap beserta faktor skala yang dipakai."""

    gray: np.ndarray        # grayscale asli (sebelum upscale)
    binary: np.ndarray      # biner setelah upscale, 255 = tinta
    scale: float            # faktor upscale yang diterapkan
    skew: float = 0.0       # sudut koreksi yang diterapkan (derajat)
    char_height: float = 0.0  # perkiraan tinggi glyph (px) pada citra biner final


def _profile_score(binary: np.ndarray) -> float:
    """Ketajaman profil horizontal; maksimum saat baris sejajar sumbu-x.

    Dipakai sebagai fungsi objektif pencarian sudut. Jumlah kuadrat selisih
    antar baris besar ketika tinta terkumpul di pita sempit dan nol di
    antaranya — persis kondisi saat teks lurus.
    """
    profile = (binary == C.INK).sum(axis=1).astype(np.float64)
    if profile.size < 3:
        return 0.0
    diff = np.diff(profile)
    return float((diff * diff).sum())


def estimate_skew(
    binary: np.ndarray,
    max_angle: float | None = None,
    coarse_step: float = 0.5,
    fine_step: float = 0.1,
) -> float:
    """Taksir sudut kemiringan halaman dari citra biner.

    Metode projection profile: putar citra pada berbagai sudut, pilih sudut
    yang membuat profil horizontal paling tajam (baris paling terpisah).
    Ini klasik, deterministik, dan tidak butuh deteksi tepi yang rapuh.

    Returns:
        Sudut koreksi dalam derajat yang harus **ditambahkan** agar lurus.
        Nol bila halaman sudah lurus atau tidak ada tinta.
    """
    import cv2

    arr = np.asarray(binary)
    if arr.ndim != 2:
        raise ValueError(f"citra harus 2-d, dapat {arr.shape}")
    if not (arr == C.INK).any():
        return 0.0

    if max_angle is None:
        max_angle = C.DESKEW_MAX_ANGLE

    # Perkiraan sudut dilakukan pada citra kecil: cukup akurat, jauh lebih
    # cepat, dan tidak terpengaruh noise resolusi tinggi.
    scale = min(1.0, C.DESKEW_WORKING_HEIGHT / max(1, arr.shape[0]))
    small = cv2.resize(
        arr, (max(1, int(arr.shape[1] * scale)), max(1, int(arr.shape[0] * scale))),
        interpolation=cv2.INTER_NEAREST,
    )

    def score_at(angle: float) -> float:
        center = (small.shape[1] / 2 - 0.5, small.shape[0] / 2 - 0.5)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            small, matrix, (small.shape[1], small.shape[0]),
            flags=cv2.INTER_NEAREST, borderValue=C.PAPER,
        )
        return _profile_score(rotated)

    coarse = np.arange(-max_angle, max_angle + 1e-9, coarse_step)
    best_coarse = max(coarse, key=score_at)

    fine = np.arange(
        best_coarse - coarse_step, best_coarse + coarse_step + 1e-9, fine_step
    )
    best_fine = max(fine, key=score_at)

    # ``best_fine`` adalah rotasi yang membuat baris paling sejajar sumbu-x,
    # jadi itulah sudut koreksi yang harus diterapkan.
    return float(best_fine)


def deskew(binary: np.ndarray, max_angle: float | None = None) -> tuple[np.ndarray, float]:
    """Luruskan halaman biner.

    Returns:
        ``(citra_lurus, sudut_yang_dipakai)``. Bila koreksi lebih kecil dari
        ambang, citra asli dikembalikan apa adanya supaya tidak ada
        interpolasi yang tidak perlu.
    """
    import cv2

    arr = np.asarray(binary)
    if arr.ndim != 2:
        raise ValueError(f"citra harus 2-d, dapat {arr.shape}")

    angle = estimate_skew(arr, max_angle=max_angle)
    if abs(angle) < C.DESKEW_MIN_ANGLE:
        return arr, 0.0

    center = (arr.shape[1] / 2 - 0.5, arr.shape[0] / 2 - 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        arr, matrix, (arr.shape[1], arr.shape[0]),
        flags=cv2.INTER_NEAREST, borderValue=C.PAPER,
    )
    return rotated, angle


def estimate_line_height(binary: np.ndarray) -> float:
    """Perkiraan tinggi baris dari persentil-75 tinggi komponen glyph.

    Menyaring bintik noise (<6 px / luas <10) dan blob non-karakter (>15%
    tinggi citra) supaya tekstur kertas kusut tidak menyeret skala upscale
    ke 4-5x. Bila seluruh komponen kecil (citra sangat kecil), fallback ke
    seluruh kontur dengan luas >= 3.
    """
    h_img, _w_img = binary.shape
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return 0.0

    heights: list[int] = []
    fallback: list[int] = []
    max_ch = max(12.0, 0.15 * h_img)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 3:
            continue
        ch = cv2.boundingRect(c)[3]
        fallback.append(ch)
        if ch >= 6 and ch <= max_ch and area >= 10:
            heights.append(ch)
    picked = heights if heights else fallback
    if not picked:
        return 0.0
    return float(np.percentile(picked, 75))


def _extract_paper_blob(
    gray: np.ndarray, threshold: float, close_k: int
) -> np.ndarray | None:
    """Cari blob kertas terbesar di atas ``threshold`` dan tutup lubang dalamnya."""
    mask = (gray > threshold).astype(np.uint8) * C.INK
    open_k = C.PAPER_MASK_OPEN | 1
    close_k = close_k | 1
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k))
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    )

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    area = int(stats[best, cv2.CC_STAT_AREA])
    if area < mask.shape[0] * mask.shape[1] * C.PAPER_MASK_MIN_AREA_FRAC:
        return None

    out = np.zeros_like(mask)
    out[labels == best] = C.INK

    # Isi rentang horizontal per baris: kertas struk utuh di bagian dalam,
    # jadi lubang karena teks gelap/bayangan tipis tidak boleh menghapus huruf.
    for row in range(out.shape[0]):
        xs = np.flatnonzero(out[row])
        if xs.size >= 2:
            out[row, xs[0] : xs[-1] + 1] = C.INK

    # Anggap menyentuh tepi hanya bila >= 10% panjang tepi tsb tertutup kertas,
    # supaya ujung sudut kecil (mis. 6% tepi bawah) tidak membuang masker kertas
    # tahap 1 yang sudah bersih memisahkan latar gelap.
    edge_min = 0.10
    touches_all = (
        float((out[0, :] == C.INK).mean()) >= edge_min
        and float((out[-1, :] == C.INK).mean()) >= edge_min
        and float((out[:, 0] == C.INK).mean()) >= edge_min
        and float((out[:, -1] == C.INK).mean()) >= edge_min
    )
    if touches_all:
        return None
    return out


def _paper_mask(gray: np.ndarray) -> np.ndarray | None:
    """Mask daerah kertas (blob terang terbesar) bila ada latar gelap/objek luar.

    Tahap 1 memakai ambang ``0.60 * p90`` untuk foto struk di atas kain/meja
    gelap. Bila ambang itu menyentuh keempat tepi (mis. kertas putih di atas
    meja abu-abu terang yang diapit printer hitam), namun citra jelas punya
    >= 12% piksel gelap, tahap 2 mengisolasi kertas putih dengan ``0.85 * p95``.
    Tahap 2 hanya diterima jika benar-benar menyempitkan lebar kertas
    (``<= 85%`` lebar citra) sambil mempertahankan tinggi (``>= 65%``), agar
    tidak memotong separuh atas struk penuh yang bercahaya lebih redup.
    """
    if gray.size == 0:
        return None
    paper_tone = float(np.percentile(gray, 90))
    primary = _extract_paper_blob(
        gray, paper_tone * C.PAPER_MASK_THRESHOLD_FRAC, C.PAPER_MASK_CLOSE
    )
    if primary is not None:
        return primary

    p95 = float(np.percentile(gray, 95))
    dark_ratio = float((gray < p95 * C.PAPER_MASK_DARK_FRAC).mean())
    if dark_ratio >= C.PAPER_MASK_DARK_MIN_RATIO:
        secondary = _extract_paper_blob(
            gray, p95 * C.PAPER_MASK_BRIGHT_FRAC, C.PAPER_MASK_BRIGHT_CLOSE
        )
        if secondary is not None:
            _x, _y, bw, bh = _largest_bbox(secondary)
            if bw <= 0.85 * gray.shape[1] and bh >= 0.65 * gray.shape[0]:
                return secondary
    return None


def _rotate_mask(mask: np.ndarray, angle: float) -> np.ndarray:
    """Putar mask biner mengikuti koreksi sudut (tetap biner)."""
    center = (mask.shape[1] / 2 - 0.5, mask.shape[0] / 2 - 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        mask, matrix, (mask.shape[1], mask.shape[0]),
        flags=cv2.INTER_NEAREST, borderValue=0,
    )


def artifact_mask(binary: np.ndarray) -> np.ndarray:
    """Masker piksel yang termasuk komponen artefak (``255`` = artefak).

    Foto struk sering membawa latar gelap atau bayangan di tepi bingkai.
    Sauvola menandai daerah itu sebagai tinta, dan karena komponennya
    menyambung dari atas ke bawah, **setiap** baris citra tetap punya tinta.
    Proyeksi horizontal lalu tidak pernah turun ke nol, semua baris menyatu
    menjadi satu pita raksasa, dan pita itu dibuang sebagai "graphic" — struk
    yang jelas terbaca menghasilkan nol baris.

    Komponen yang lebih lebar dari ``ARTIFACT_MAX_WIDTH_FRAC`` **dan** lebih
    tinggi dari ``ARTIFACT_MAX_HEIGHT_FRAC`` tidak mungkin satu karakter atau
    satu baris teks, jadi ditandai. Strip tipis yang menjulang lebih dari
    ``ARTIFACT_FULL_HEIGHT_FRAC`` tinggi citra juga ditandai.
    """
    h, w = binary.shape
    mask = np.zeros((h, w), np.uint8)
    if w == 0 or h == 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )
    drop = np.zeros(n, bool)
    is_page = h >= w * 0.5 and h >= 120
    for label in range(1, n):
        lx = int(stats[label, cv2.CC_STAT_LEFT])
        ty = int(stats[label, cv2.CC_STAT_TOP])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        touches_border = (
            lx == 0 or ty == 0 or (lx + cw) >= w or (ty + ch) >= h
        )
        huge = (
            cw > C.ARTIFACT_MAX_WIDTH_FRAC * w
            and ch > C.ARTIFACT_MAX_HEIGHT_FRAC * h
        )
        tall = (
            ch > C.ARTIFACT_FULL_HEIGHT_FRAC * h
            and cw < C.ARTIFACT_THIN_WIDTH_FRAC * w
        )
        border_tall = (
            is_page and touches_border and ch > C.ARTIFACT_BORDER_HEIGHT_FRAC * h
        )
        too_tall = is_page and ch > C.ARTIFACT_ANY_HEIGHT_FRAC * h
        # Garis tepi kertas yang putus-putus: tinggi hampir setinggi halaman
        # tetapi tintanya hanya beberapa piksel per baris.
        sparse = (
            ch >= C.ARTIFACT_SPARSE_MIN_HEIGHT_FRAC * h
            and cw < C.ARTIFACT_THIN_WIDTH_FRAC * w
            and (int(stats[label, cv2.CC_STAT_AREA]) / max(1, ch))
            < C.ARTIFACT_SPARSE_AREA_PER_ROW
        )
        if huge or tall or border_tall or too_tall or sparse:
            drop[label] = True
    mask[drop[labels]] = 255
    return mask


def artifact_mask_at_scale(binary: np.ndarray) -> np.ndarray:
    """``artifact_mask`` yang hemat memori untuk citra besar.

    Pelabelan komponen pada citra hasil upscale (bisa >9 juta piksel) butuh
    memori besar. Artefak selalu jauh lebih besar daripada karakter, jadi
    pencarian dilakukan pada versi diperkecil lalu maskernya dibesarkan lagi.
    """
    h, w = binary.shape
    factor = int(np.ceil(max(w, h) / 800.0))
    if factor <= 1:
        return artifact_mask(binary)
    small = cv2.resize(
        binary,
        (int(np.ceil(w / factor)), int(np.ceil(h / factor))),
        interpolation=cv2.INTER_NEAREST,
    )
    mask = artifact_mask(small)
    if not mask.any():
        # Masker kecil bisa kehilangan garis putus-putus (bukti tingginya
        # hilang saat diperkecil). Ulangi pada skala penuh sebelum menyerah.
        full = artifact_mask(binary)
        return full if full.any() else np.zeros((0, 0), np.uint8)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def _strip_artifacts(binary: np.ndarray) -> None:
    """Hapus artefak dari ``binary`` di tempat."""
    mask = artifact_mask_at_scale(binary)
    if mask.size == 0:
        return
    binary[mask != 0] = 0


def prepare(gray: np.ndarray, target_line_height: float | None = None) -> Prepared:
    """Jalur praproses lengkap: [potong kertas] → deskew → binarisasi → upscale.

    Urutan ini penting. Kemiringan harus dikoreksi **sebelum** upscale dan
    sebelum deteksi baris; kalau tidak, satu baris teks tersebar ke puluhan
    baris piksel dan proyeksi horizontal tidak bisa memisahkannya.

    Bila struk berada di atas latar gelap, citra dipotong dulu ke daerah
    kertas (lihat :func:`_paper_mask`) supaya patch solid Sauvola tidak
    salah mengklasifikasikan latar sebagai tinta.

    Upscale dihitung dari tinggi baris hasil binarisasi, bukan ditebak. Kalau
    teks sudah cukup besar, tidak ada upscale sama sekali — upscale yang
    tidak perlu hanya memperbesar noise.
    """
    if target_line_height is None:
        target_line_height = C.TARGET_LINE_HEIGHT

    base = to_gray(gray)
    orig_scale = 1.0
    if max(base.shape) > C.MAX_INPUT_SIDE:
        f = C.MAX_INPUT_SIDE / float(max(base.shape))
        base = cv2.resize(
            base,
            (int(round(base.shape[1] * f)), int(round(base.shape[0] * f))),
            interpolation=cv2.INTER_AREA,
        )
        orig_scale = f
    elif base.shape[1] > base.shape[0] * 3 and base.shape[0] > 64:
        # Crop baris tunggal beresolusi tinggi (mis. 1300x90 dari foto 3000px):
        # perkecil ke tinggi ~56px agar jendela Sauvola 25px tidak melubangi huruf.
        f = 56.0 / float(base.shape[0])
        base = cv2.resize(
            base,
            (int(round(base.shape[1] * f)), int(round(base.shape[0] * f))),
            interpolation=cv2.INTER_AREA,
        )
        orig_scale = f

    paper = _paper_mask(base)

    # 0. Potong ke daerah kertas bila ada latar gelap di sekelilingnya.
    if paper is not None:
        x, y, w, h = _largest_bbox(paper)
        margin = max(4, int(0.015 * max(w, h)))
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(base.shape[1], x + w + margin)
        y1 = min(base.shape[0], y + h + margin)
        if (x1 - x0) >= 60 and (y1 - y0) >= 60:
            base = base[y0:y1, x0:x1]
            paper = paper[y0:y1, x0:x1]
        else:
            paper = None

    # 0b. Normalisasi iluminasi & peregangan kontras lembut untuk foto kamera
    #     berbayangan atau bertinta thermal pudar (scan putih murni tidak di-lift).
    orig_p90 = float(np.percentile(base, 90)) if base.size else 255.0
    base = gentle_contrast_lift(normalize_illumination(base), orig_p90=orig_p90)

    # 1. Binarisasi awal, hanya untuk menaksir sudut: buang area di luar
    #    masker kertas dan artefak tepi dulu supaya objek latar (mis. tepi
    #    horizontal printer/meja) tidak menarik sudut ke 0° alih-alih sudut teks.
    probe = binarize(base)
    if paper is not None and min(probe.shape) >= 60:
        kp = int(max(3, round(C.PAPER_MASK_ERODE_FRAC * min(probe.shape))))
        if kp % 2 == 0:
            kp += 1
        probe_paper = cv2.erode(
            paper, cv2.getStructuringElement(cv2.MORPH_RECT, (kp, kp))
        )
        masked_probe = probe.copy()
        masked_probe[probe_paper == 0] = 0
        if (masked_probe == C.INK).any():
            probe = masked_probe
    _strip_artifacts(probe)
    angle = estimate_skew(probe)

    # 2. Putar citra grayscale (bukan biner): rotasi pada grayscale dengan
    #    interpolasi kubik menghasilkan tepi yang jauh lebih halus.
    if abs(angle) >= C.DESKEW_MIN_ANGLE:
        base = _rotate_gray(base, angle)
        if paper is not None:
            paper = _rotate_mask(paper, angle)

    # 3. Binarisasi final.
    binary = binarize(base)

    # 3b. Buang artefak latar/tepi. Harus sebelum estimasi tinggi baris:
    #     artefak setinggi citra membuat tinggi baris terukur terlalu besar
    #     (upscale jadi 1.0) sekaligus menyatukan semua baris.
    _strip_artifacts(binary)

    height = estimate_line_height(binary)
    scale = 1.0
    if height > 0:
        scale = float(np.clip(target_line_height / height, C.MIN_SCALE, C.MAX_UPSCALE))

    if abs(scale - 1.0) > 0.05:
        size = (
            int(round(base.shape[1] * scale)),
            int(round(base.shape[0] * scale)),
        )
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        up = cv2.resize(base, size, interpolation=interp)
        # Jendela Sauvola ikut membesar secara terbatas saat upscale agar huruf
        # tidak berlubang pada skala 3-5x, namun dibatasi <= SAUVOLA_WINDOW_MAX
        # supaya angka berdekatan ("00") tidak menyatu.
        win = min(
            C.SAUVOLA_WINDOW_MAX,
            max(C.SAUVOLA_WINDOW, int(round(C.SAUVOLA_WINDOW * max(1.0, scale)))),
        )
        binary = binarize(up, window=win)
        # Binarisasi ulang memperkenalkan lagi latar gelap sebagai tinta.
        _strip_artifacts(binary)
        if paper is not None:
            paper = cv2.resize(paper, size, interpolation=cv2.INTER_NEAREST)

    # 4. Buang tinta di luar kertas: erode mask dulu agar garis transisi di
    #    tepi (yang Sauvola tandai sebagai tinta) ikut hilang, lalu nol-kan
    #    daerah di luar mask. Tanpa ini garis tepi vertikal menjaga profil
    #    horizontal tetap di atas ambang dan semua baris menyatu.
    if paper is not None:
        k = int(max(3, round(C.PAPER_MASK_ERODE_FRAC * min(binary.shape))))
        if k % 2 == 0:
            k += 1
        paper = cv2.erode(
            paper, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        )
        binary[paper == 0] = 0

    # 5. Closing 2x2 ringan: menyambung celah 1 px pada goresan thermal pudar.
    binary = _close_2x2(binary)

    return Prepared(
        gray=base,
        binary=binary,
        scale=scale * orig_scale,
        skew=angle,
        char_height=height * scale,
    )


def _largest_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box ``(x, y, w, h)`` dari blob terang terbesar dalam mask."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return 0, 0, mask.shape[1], mask.shape[0]
    best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    return (
        int(stats[best, cv2.CC_STAT_LEFT]),
        int(stats[best, cv2.CC_STAT_TOP]),
        int(stats[best, cv2.CC_STAT_WIDTH]),
        int(stats[best, cv2.CC_STAT_HEIGHT]),
    )


def _rotate_gray(gray: np.ndarray, angle: float) -> np.ndarray:
    center = (gray.shape[1] / 2 - 0.5, gray.shape[0] / 2 - 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (gray.shape[1], gray.shape[0]),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
