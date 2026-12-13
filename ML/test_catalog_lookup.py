# ML/test_catalog_lookup.py
"""Kontrak lapisan pencocokan katalog produk.

Aset katalog adalah oracle Python untuk mesin Dart (Task lanjutan), jadi
bentuk aset dan aturan pencocokan diuji di sini: nama ternormalisasi, duplikat
diselesaikan dengan id kategori terkecil, dan skor tiap tingkat pencocokan
dibaca dari blok ``matching`` di aset — bukan dari konstanta di kode.
"""

import json

import pytest

import catalog_lookup as C
from preprocessing import TextPreprocessor

PRE = TextPreprocessor()


def _write_source(tmp_path, products):
    path = tmp_path / "src.json"
    path.write_text(json.dumps({"products": products}), encoding="utf-8")
    return path


def _build(tmp_path, products):
    """Bangun aset dari ``products``; kembalikan (payload, isi file aset).

    ``payload`` adalah nilai balik ``build_catalog_asset``: isi aset ditambah
    kunci ``stats``. ``asset`` adalah isi file yang sebenarnya ditulis.
    """
    source = _write_source(tmp_path, products)
    output = tmp_path / "out.json"
    payload = C.build_catalog_asset(source, PRE, output)
    return payload, json.loads(output.read_text(encoding="utf-8"))


def _matcher(tmp_path, products):
    _build(tmp_path, products)
    return C.CatalogMatcher(tmp_path / "out.json", PRE)


def test_duplicate_names_resolve_to_smallest_category_id(tmp_path):
    """Nama dan alias yang bentrok memilih id kategori terkecil."""
    payload, asset = _build(
        tmp_path,
        [
            {"name": "Aqua", "category": "Minuman", "aliases": ["AQUA"]},
            {"name": "Aqua", "category": "Rumah Tangga", "aliases": []},
        ],
    )
    # "Aqua"/"AQUA" semuanya ternormalisasi menjadi "air mineral".
    aqua = [entry for entry in asset["entries"] if entry["name"] == "air mineral"]
    assert len(aqua) == 1
    assert aqua[0]["category_id"] == 2
    assert aqua[0]["label"] == "Minuman"
    # Statistik pembangunan ikut dikembalikan, bukan hanya dihitung internal.
    assert payload["stats"] == {"raw": 3, "dropped_empty": 0, "duplicates": 2}


def test_collision_prefers_smallest_id_even_when_it_comes_second(tmp_path):
    """Tabrakan nama: produk kedua (id lebih kecil) tetap yang menang.

    Urutan masukan dibalik dari uji sebelumnya, sehingga implementasi
    "yang pertama menang" akan gagal di sini.
    """
    _, asset = _build(
        tmp_path,
        [
            {"name": "Aqua", "category": "Rumah Tangga", "aliases": []},
            {"name": "Aqua", "category": "Minuman", "aliases": []},
        ],
    )
    assert len(asset["entries"]) == 1
    entry = asset["entries"][0]
    assert entry["name"] == "air mineral"
    assert entry["category_id"] == 2
    assert entry["label"] == "Minuman"


def test_alias_collision_prefers_smallest_id_even_when_it_comes_second(tmp_path):
    """Tabrakan lewat alias, id lebih kecil datang belakangan.

    Dua produk berbeda berbagi alias "SABUN MANDI"; produk kedua berlabel
    Minuman (id 2). Alias bersama harus memakai id 2, bukan id 3 dari produk
    pertama — aturan yang sama dengan nama, dan yang akan diporting ke Dart.
    """
    _, asset = _build(
        tmp_path,
        [
            {
                "name": "Sabun Batang",
                "category": "Rumah Tangga",
                "aliases": ["SABUN MANDI"],
            },
            {
                "name": "Sabun Cair",
                "category": "Minuman",
                "aliases": ["SABUN MANDI"],
            },
        ],
    )
    by_name = {entry["name"]: entry for entry in asset["entries"]}
    assert sorted(by_name) == ["sabun batang", "sabun cair", "sabun mandi"]
    assert by_name["sabun mandi"]["category_id"] == 2
    assert by_name["sabun mandi"]["label"] == "Minuman"
    # Produk induknya sendiri tidak ikut berubah.
    assert by_name["sabun batang"]["category_id"] == 3
    assert by_name["sabun cair"]["category_id"] == 2


def test_aliases_are_normalised_and_kept(tmp_path):
    """Alias menjadi entri tersendiri dengan label/id induknya."""
    _, asset = _build(
        tmp_path,
        [
            {
                "name": "Beras Ramos",
                "category": "Makanan",
                "aliases": ["BRAS RAMOS"],
            }
        ],
    )
    by_name = {entry["name"]: entry for entry in asset["entries"]}
    assert "beras ramos" in by_name
    assert "brs ramos" in by_name or "bras ramos" in by_name
    for entry in by_name.values():
        assert entry["label"] == "Makanan"
        assert entry["category_id"] == 1


def test_asset_has_version_matching_rules_and_unique_names(tmp_path):
    payload, asset = _build(
        tmp_path,
        [{"name": "Beras Ramos", "category": "Makanan", "aliases": ["BRAS RAMOS"]}],
    )
    # File aset hanya memuat skema kontrak Dart; `stats` hanya di nilai balik.
    assert set(asset) == {"version", "matching", "entries"}
    assert {key: value for key, value in payload.items() if key != "stats"} == asset
    assert payload["stats"] == {"raw": 2, "dropped_empty": 0, "duplicates": 0}
    assert asset["version"] == 1
    assert asset["matching"] == {
        "exact_score": 1.0,
        "token_set_score": 0.9,
        "fuzzy_score": 0.8,
        "max_edit_distance": 1,
        "min_fuzzy_token_length": 6,
    }
    names = [entry["name"] for entry in asset["entries"]]
    assert len(names) == len(set(names)), "nama ternormalisasi harus unik"
    assert names == sorted(names), "urutan aset harus deterministik"


def test_unknown_category_raises_clear_error(tmp_path):
    source = _write_source(
        tmp_path,
        [{"name": "Kopi Susu", "category": "Kategori Aneh", "aliases": []}],
    )
    with pytest.raises(ValueError) as excinfo:
        C.build_catalog_asset(source, PRE, tmp_path / "out.json")
    message = str(excinfo.value)
    assert "Kategori Aneh" in message
    assert "Kopi Susu" in message


def test_entries_normalising_to_empty_are_dropped(tmp_path):
    _, asset = _build(
        tmp_path,
        [
            {"name": "123", "category": "Makanan", "aliases": ["!!!"]},
            {"name": "Beras Ramos", "category": "Makanan", "aliases": [""]},
        ],
    )
    assert [entry["name"] for entry in asset["entries"]] == ["beras ramos"]


def test_exact_match_returns_score_and_category_id(tmp_path):
    matcher = _matcher(
        tmp_path,
        [{"name": "Beras Ramos", "category": "Makanan", "aliases": []}],
    )
    assert matcher.match("BERAS RAMOS") == ("Makanan", 1, 1.0)


def test_token_set_match_ignores_token_order(tmp_path):
    """Himpunan token sama (urutan bebas) -> skor token-set.

    Aturannya kesamaan himpunan, bukan himpunan bagian: kueri dengan token
    tambahan ("beras ramos premium") TIDAK cocok. Keputusan ini disengaja agar
    entri katalog tidak menelan item lain yang kebetulan memuat namanya.
    """
    matcher = _matcher(
        tmp_path,
        [{"name": "Beras Ramos", "category": "Makanan", "aliases": []}],
    )
    assert matcher.match("ramos beras") == ("Makanan", 1, 0.9)
    assert matcher.match("beras ramos premium") is None


def test_fuzzy_match_single_token_within_one_edit(tmp_path):
    matcher = _matcher(
        tmp_path,
        [{"name": "Bimoli", "category": "Makanan", "aliases": []}],
    )
    assert matcher.match("bimolii") == ("Makanan", 1, 0.8)
    # Fuzzy hanya untuk kueri satu token.
    assert matcher.match("bimolii ekstra") is None
    # Di luar jarak maksimum ("bimolixx" -> jarak 2 dari "bimoli").
    assert matcher.match("bimolixx") is None


def test_fuzzy_skips_tokens_shorter_than_min_length(tmp_path):
    """Pengaman sisi kueri: token 3 huruf tidak boleh cocok fuzzy.

    "tea" bukan salah baca "tes". (Penolakan "teaa" di sini berasal dari
    pengaman kueri, karena "teaa" hanya 4 huruf; pengaman sisi entri diuji
    terpisah di bawah.)
    """
    matcher = _matcher(
        tmp_path,
        [{"name": "Tes", "category": "Kesehatan", "aliases": []}],
    )
    assert matcher.match("tea") is None
    assert matcher.match("teaa") is None


def test_fuzzy_requires_entry_token_to_meet_min_length(tmp_path):
    """Pengaman sisi entri: entri < 6 huruf tidak boleh jadi kandidat fuzzy.

    "sabunn" (6 huruf) vs entri "sabun" (5 huruf) berjarak 1 dan kuerinya lolos
    pengaman panjang, jadi satu-satunya alasan penolakan adalah filter panjang
    di sisi entri. Tanpa filter itu, uji ini gagal.
    """
    matcher = _matcher(
        tmp_path,
        [{"name": "Sabun", "category": "Perawatan Diri", "aliases": []}],
    )
    assert matcher.match("sabunn") is None


def test_fuzzy_matches_long_single_token_near_miss(tmp_path):
    """Token >= 6 huruf masih boleh cocok dalam jarak 1 (koreksi OCR).

    "Indomie" sendiri tidak bisa dipakai sebagai fixture: tabel singkatan
    menormalkannya menjadi "mie instan" (dua token). "Indomilk" tidak terkena
    ekspansi, jadi ia menguji tier fuzzy apa adanya.
    """
    matcher = _matcher(
        tmp_path,
        [{"name": "Indomilk", "category": "Minuman", "aliases": []}],
    )
    assert matcher.match("indomilkk") == ("Minuman", 2, 0.8)


def test_min_fuzzy_token_length_is_read_from_asset(tmp_path):
    """Ambang panjang dibaca dari aset, bukan di-hardcode."""
    _, asset = _build(
        tmp_path,
        [
            {"name": "Indomilk", "category": "Minuman", "aliases": []},
            {"name": "Soklin", "category": "Rumah Tangga", "aliases": []},
        ],
    )
    asset["matching"]["min_fuzzy_token_length"] = 9
    asset_path = tmp_path / "out.json"
    asset_path.write_text(json.dumps(asset), encoding="utf-8")
    matcher = C.CatalogMatcher(asset_path, PRE)
    # Dengan ambang bawaan 6 pasangan "soklinn"/"soklin" cocok; dengan ambang
    # 9 tidak, karena kuerinya hanya 7 huruf.
    assert matcher.match("soklinn") is None
    # Exact match tetap berjalan tanpa pengaman panjang.
    assert matcher.match("indomilk") == ("Minuman", 2, 1.0)


def test_max_edit_distance_is_read_from_asset(tmp_path):
    """``max_edit_distance`` dibaca dari aset: jarak 2 hanya cocok bila diizinkan.

    "indomilxx" berjarak 2 dari "indomilk" (keduanya 9 huruf, jadi lolos
    pengaman panjang); implementasi yang meng-hardcode 1 akan gagal di sini.
    """
    _, asset = _build(
        tmp_path,
        [{"name": "Indomilk", "category": "Minuman", "aliases": []}],
    )
    assert C.CatalogMatcher(tmp_path / "out.json", PRE).match("indomilxx") is None
    asset["matching"]["max_edit_distance"] = 2
    asset_path = tmp_path / "out.json"
    asset_path.write_text(json.dumps(asset), encoding="utf-8")
    matcher = C.CatalogMatcher(asset_path, PRE)
    assert matcher.match("indomilxx") == ("Minuman", 2, 0.8)


def test_min_fuzzy_token_length_default_allows_six_characters(tmp_path):
    """Kontrol untuk uji ambang: pada ambang bawaan 6, pasangan 6/7 cocok."""
    matcher = _matcher(
        tmp_path,
        [{"name": "Soklin", "category": "Rumah Tangga", "aliases": []}],
    )
    assert matcher.match("soklinn") == ("Rumah Tangga", 3, 0.8)


def test_tie_break_prefers_smallest_category_id(tmp_path):
    """Dua entri dengan himpunan token sama: id kategori terkecil menang."""
    matcher = _matcher(
        tmp_path,
        [
            {"name": "Alfa Beta Gama", "category": "Minuman", "aliases": []},
            {"name": "Gama Alfa Beta", "category": "Makanan", "aliases": []},
        ],
    )
    # Kueri bukan nama entri mana pun, tetapi himpunan tokennya sama.
    assert matcher.match("beta alfa gama") == ("Makanan", 1, 0.9)


def test_tie_break_then_prefers_smallest_name(tmp_path):
    """Id kategori sama: nama terkecil secara leksikografis menang."""
    matcher = _matcher(
        tmp_path,
        [
            {"name": "Alfa Beta Gama", "category": "Pakaian", "aliases": []},
            {
                "name": "Gama Alfa Beta",
                "category": "Pakaian & Fashion",
                "aliases": [],
            },
        ],
    )
    # Keduanya id 8; "alfa beta gama" < "gama alfa beta".
    assert matcher.match("beta gama alfa") == ("Pakaian", 8, 0.9)


def test_scores_are_read_from_asset_not_hardcoded(tmp_path):
    """Skor tiap tingkat harus berasal dari blok ``matching`` aset."""
    _, asset = _build(
        tmp_path,
        [{"name": "Beras Ramos", "category": "Makanan", "aliases": []}],
    )
    asset["matching"] = {
        "exact_score": 0.5,
        "token_set_score": 0.4,
        "fuzzy_score": 0.3,
        "max_edit_distance": 1,
        "min_fuzzy_token_length": 6,
    }
    asset_path = tmp_path / "out.json"
    asset_path.write_text(json.dumps(asset), encoding="utf-8")
    matcher = C.CatalogMatcher(asset_path, PRE)
    assert matcher.match("beras ramos") == ("Makanan", 1, 0.5)
    assert matcher.match("ramos beras") == ("Makanan", 1, 0.4)


def test_unknown_text_returns_none(tmp_path):
    matcher = _matcher(
        tmp_path,
        [{"name": "Beras Ramos", "category": "Makanan", "aliases": []}],
    )
    assert matcher.match("buku tulis") is None
    assert matcher.match("") is None
