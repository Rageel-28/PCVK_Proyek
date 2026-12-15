"""Lapisan pencocokan katalog produk sebelum pengklasifikasi dipanggil.

Nama produk yang persis ada di katalog jauh lebih akurat daripada model apa pun,
jadi alur inferensi aplikasi adalah **katalog dulu, model belakangan**::

    hasil = matcher.match(nama_item)          # (label, category_id, skor) | None
    if hasil is None:
        hasil = model.predict(nama_item)      # jatuh ke pengklasifikasi

Modul ini adalah **oracle Python** untuk mesin Dart: bentuk aset, urutan
pencocokan, dan aturan tie-break di sini harus direproduksi apa adanya di Dart.

Bentuk aset (`smart_receipt/assets/katalog_produk.json`)::

    {"version": 1,
     "matching": {"exact_score": 1.0, "token_set_score": 0.9,
                  "fuzzy_score": 0.8, "max_edit_distance": 1,
                  "min_fuzzy_token_length": 6},
     "entries": [{"name": "...", "label": "...", "category_id": 1}]}

`entries[].name` sudah dinormalisasi `TextPreprocessor.normalize` saat aset
dibangun, jadi mesin Dart hanya perlu menormalkan teks kueri — bukan isi aset.
Skor tiap tingkat dan `max_edit_distance` **dibaca dari aset**, bukan
di-hardcode, supaya Python dan Dart memakai angka yang sama persis.

Urutan pencocokan (berhenti pada tingkat pertama yang menghasilkan kandidat):

1. **exact** — teks ternormalisasi sama dengan `name` entri (skor
   ``exact_score``),
2. **token-set** — himpunan token kueri sama dengan himpunan token entri
   (skor ``token_set_score``). Ini kesamaan himpunan, bukan himpunan bagian:
   ``"beras ramos premium"`` TIDAK cocok dengan entri ``"beras ramos"``,
   sedangkan ``"ramos beras"`` cocok. Aturan ini mencegah entri katalog
   menelan item lain yang kebetulan memuat namanya,
3. **fuzzy** — hanya bila kueri **satu token** dan tidak ada hit exact/token-set:
   entri satu token dengan jarak Levenshtein <= ``max_edit_distance``
   (skor ``fuzzy_score``). Pengaman panjang: tier ini hanya berjalan bila kueri
   dan entri sama-sama >= ``min_fuzzy_token_length`` huruf. Tanpa itu, jarak 1
   pada token pendek terlalu murah ("tea" -> "tes", "bat" -> "obat") dan tier
   fuzzy justru merusak akurasi.

**Tie-break deterministik.** Bila beberapa entri cocok pada tingkat yang sama,
yang menang adalah entri dengan ``category_id`` terkecil; bila masih seri,
``name`` terkecil secara leksikografis (urutan byte/Unicode). Dart wajib
mereproduksi urutan ini agar hasil kedua implementasi identik.

Sumber data mentah: ``ML/katalog_produk_indonesia_v1.json`` (170 produk, tiap
produk punya ``name``, ``category``, dan ``aliases``). Alias menjadi entri
tersendiri dengan ``label``/``category_id`` induknya, karena struk nyata sering
menyingkat nama produk.
"""

from __future__ import annotations

import json
from pathlib import Path

import training as T
from preprocessing import TextPreprocessor

#: Versi format aset. Naikkan bila bentuk payload berubah.
ASSET_VERSION = 1

#: Aturan pencocokan bawaan, ditulis apa adanya ke aset. Nilai inilah yang
#: dibaca `CatalogMatcher` (dan nanti mesin Dart) saat mencocokkan.
#:
#: ``min_fuzzy_token_length`` adalah pengaman fuzzy: jarak edit 1 pada token
#: pendek terlalu murah ("tea" -> "tes", "bat" -> "obat"), jadi tier fuzzy hanya
#: berjalan bila kueri dan entri sama-sama satu token dan sama-sama >= 6 huruf.
#: Pada token sepanjang itu, jarak 1 hampir selalu salah baca OCR
#: ("indomiee" -> "indomie"), bukan produk berbeda.
MATCHING_RULES: dict[str, float | int] = {
    "exact_score": 1.0,
    "token_set_score": 0.9,
    "fuzzy_score": 0.8,
    "max_edit_distance": 1,
    "min_fuzzy_token_length": 6,
}

#: Lokasi aset bawaan di aplikasi, dihitung dari file ini (bukan cwd).
DEFAULT_ASSET_PATH = (
    Path(__file__).resolve().parent.parent
    / "smart_receipt"
    / "assets"
    / "katalog_produk.json"
)


def _entry_order(entry: dict) -> tuple[int, str]:
    """Kunci tie-break: id kategori terkecil, lalu nama terkecil."""
    return (entry["category_id"], entry["name"])


def _levenshtein(a: str, b: str, limit: int | None = None) -> int:
    """Jarak edit Levenshtein dua string.

    Bila ``limit`` diberikan dan jarak minimum sudah pasti melebihi ``limit``,
    kembalikan ``limit + 1`` lebih awal (cukup untuk uji ambang, tidak perlu
    angka persisnya).
    """
    if a == b:
        return 0
    if limit is not None and abs(len(a) - len(b)) > limit:
        return limit + 1
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
        if limit is not None and min(previous) > limit:
            return limit + 1
    return previous[-1]


def _resolve_entries(
    products: list[dict], preprocessor: TextPreprocessor
) -> tuple[dict[str, dict], dict[str, int]]:
    """Normalisasi nama + alias menjadi ``{name: entry}`` tanpa duplikat.

    Mengembalikan entri dan statistik pembangunan (``raw``, ``dropped_empty``,
    ``duplicates``); :func:`build_catalog_asset` meneruskan statistik itu ke
    pemanggilnya di bawah kunci ``stats``.

    ``category_id`` diambil dari :data:`training.LABEL_TO_CATEGORY_ID` agar
    katalog dan model memakai tabel yang sama. Kategori yang tidak ada di tabel
    itu adalah bug data: dilempar sebagai ``ValueError`` yang menyebut nilainya
    dan produknya, bukan diam-diam dijadikan 9.
    """
    resolved: dict[str, dict] = {}
    stats = {"raw": 0, "dropped_empty": 0, "duplicates": 0}

    for product in products:
        raw_name = product.get("name", "")
        category = str(product["category"])
        if category not in T.LABEL_TO_CATEGORY_ID:
            raise ValueError(
                f"kategori katalog {category!r} untuk produk {raw_name!r} tidak "
                "ada di training.LABEL_TO_CATEGORY_ID; perbaiki data katalog "
                "atau tabel pemetaan"
            )
        category_id = T.LABEL_TO_CATEGORY_ID[category]

        for raw in (raw_name, *product.get("aliases", [])):
            stats["raw"] += 1
            name = preprocessor.normalize(raw)
            if not name:
                stats["dropped_empty"] += 1
                continue
            candidate = {
                "name": name,
                "label": category,
                "category_id": category_id,
            }
            existing = resolved.get(name)
            if existing is None:
                resolved[name] = candidate
                continue
            stats["duplicates"] += 1
            if _entry_order(candidate) < _entry_order(existing):
                resolved[name] = candidate

    return resolved, stats


def build_catalog_asset(
    source: Path, preprocessor: TextPreprocessor, output: Path
) -> dict:
    """Bangun aset katalog dari katalog mentah dan tulis ke ``output``.

    Semua ``name`` (termasuk alias) dinormalisasi lewat
    ``preprocessor.normalize``; entri yang hasil normalisasinya kosong dibuang;
    nama yang bentrok diselesaikan dengan ``category_id`` terkecil (lalu label
    terkecil) agar hasilnya deterministik. Entri diurutkan menurut nama supaya
    file stabil antar-jalan.

    Mengembalikan isi aset (``version``, ``matching``, ``entries``) ditambah
    kunci ``stats`` berisi hitungan pembangunan (``raw``, ``dropped_empty``,
    ``duplicates``) untuk dilaporkan pemanggil. ``stats`` **tidak** ditulis ke
    file: skema aset tetap hanya tiga kunci itu, karena file adalah kontrak
    dengan mesin Dart.
    """
    raw = json.loads(Path(source).read_text(encoding="utf-8"))
    resolved, stats = _resolve_entries(raw.get("products", []), preprocessor)
    asset = {
        "version": ASSET_VERSION,
        "matching": dict(MATCHING_RULES),
        "entries": [resolved[name] for name in sorted(resolved)],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(asset, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    return {**asset, "stats": stats}


class CatalogMatcher:
    """Pencocok nama item ke katalog, dibangun sekali lalu dipakai berulang.

    ``__init__`` membangun indeks ``dict`` untuk exact dan token-set (bukan
    memindai daftar tiap panggilan); ``match`` dipanggil per item struk, jadi
    jalur panasnya harus O(1) untuk exact/token-set. Pemindaian Levenshtein
    dibatasi ke entri satu token yang panjangnya >= ``min_fuzzy_token_length``,
    dan hanya dijalankan bila kueri satu token (juga >= ambang itu) serta tidak
    ada hit exact/token-set.

    Tie-break: ``category_id`` terkecil, lalu ``name`` terkecil secara
    leksikografis — lihat docstring modul.
    """

    def __init__(
        self,
        asset_path: Path | str | None = None,
        preprocessor: TextPreprocessor | None = None,
    ) -> None:
        self.preprocessor = preprocessor or TextPreprocessor()
        payload = json.loads(
            Path(asset_path or DEFAULT_ASSET_PATH).read_text(encoding="utf-8")
        )
        matching = payload["matching"]
        self.version = int(payload["version"])
        self.exact_score = float(matching["exact_score"])
        self.token_set_score = float(matching["token_set_score"])
        self.fuzzy_score = float(matching["fuzzy_score"])
        self.max_edit_distance = int(matching["max_edit_distance"])
        self.min_fuzzy_token_length = int(matching["min_fuzzy_token_length"])
        self.entries: list[dict] = list(payload["entries"])

        self._exact: dict[str, dict] = {}
        self._token_sets: dict[frozenset[str], list[dict]] = {}
        self._single_token: list[dict] = []
        for entry in self.entries:
            self._exact[entry["name"]] = entry
            key = frozenset(entry["name"].split())
            self._token_sets.setdefault(key, []).append(entry)
            if len(key) == 1:
                self._single_token.append(entry)

        # Urutkan sekali di depan supaya tie-break di jalur panas hanya "ambil
        # yang pertama", tanpa pengurutan ulang per panggilan.
        for bucket in self._token_sets.values():
            bucket.sort(key=_entry_order)
        # Kandidat fuzzy dibatasi ke entri yang cukup panjang: jarak edit 1 pada
        # token pendek hampir selalu produk berbeda, bukan salah baca OCR.
        self._single_token = [
            entry
            for entry in self._single_token
            if len(entry["name"]) >= self.min_fuzzy_token_length
        ]
        self._single_token.sort(key=_entry_order)

    def match(self, text: str) -> tuple[str, int, float] | None:
        """Cocokkan ``text`` mentah ke katalog.

        Mengembalikan ``(label, category_id, score)`` atau ``None`` bila tidak
        ada entri yang cocok.

        Teks dinormalkan **sekali** di sini, pada masukan mentah. Kirim teks
        mentah, bukan teks yang sudah dinormalkan, supaya aturan tidak berjalan
        dua kali; idempotensi ``TextPreprocessor.normalize`` tidak dijamin untuk
        semua masukan, jadi pemanggil tidak boleh mengandalkannya.

        Pada tier fuzzy, kandidat pertama dalam urutan tie-break (id kategori
        terkecil, lalu nama terkecil) yang jaraknya <= ``max_edit_distance``
        yang dipakai — **bukan** kandidat dengan jarak edit paling kecil. Untuk
        Dart: jangan mengurutkan menurut jarak, karena dengan
        ``max_edit_distance`` > 1 itu akan mengubah hasil dan menyimpang dari
        oracle ini.
        """
        normalized = self.preprocessor.normalize(str(text))
        if not normalized:
            return None

        entry = self._exact.get(normalized)
        if entry is not None:
            return (entry["label"], entry["category_id"], self.exact_score)

        tokens = normalized.split()
        bucket = self._token_sets.get(frozenset(tokens))
        if bucket:
            entry = bucket[0]
            return (entry["label"], entry["category_id"], self.token_set_score)

        if len(tokens) == 1:
            query = tokens[0]
            if len(query) < self.min_fuzzy_token_length:
                return None
            for entry in self._single_token:
                if (
                    _levenshtein(query, entry["name"], self.max_edit_distance)
                    <= self.max_edit_distance
                ):
                    return (entry["label"], entry["category_id"], self.fuzzy_score)

        return None
