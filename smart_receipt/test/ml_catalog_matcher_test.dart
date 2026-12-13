import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/catalog_matcher.dart';

/// Fixture kecil tanpa blok `matching`, jadi `fromJson` memakai nilai bawaan
/// aset: exact 1.0, token-set 0.9, fuzzy 0.8, jarak 1, ambang 6 huruf.
///
/// Entri sengaja mencakup tiap cabang aturan: `air mineral` (dua token, exact
/// dan token-set), `beras ramos` (dua token), `indomie` (tujuh huruf, satu
/// token, kandidat fuzzy), `tes` (tiga huruf, kueri `tea` di bawah ambang), dan
/// `sabun` (lima huruf, entri di bawah ambang walau kuerinya cukup panjang).
CatalogMatcher _matcher() => CatalogMatcher.fromJson(<String, dynamic>{
      'version': 1,
      'entries': <Map<String, dynamic>>[
        <String, dynamic>{
          'name': 'air mineral',
          'label': 'Minuman',
          'category_id': 2,
        },
        <String, dynamic>{
          'name': 'beras ramos',
          'label': 'Makanan',
          'category_id': 1,
        },
        <String, dynamic>{
          'name': 'indomie',
          'label': 'Makanan',
          'category_id': 1,
        },
        <String, dynamic>{
          'name': 'sabun',
          'label': 'Perawatan Diri',
          'category_id': 4,
        },
        <String, dynamic>{
          'name': 'tes',
          'label': 'Minuman',
          'category_id': 2,
        },
      ],
    });

/// Fixture bebas untuk kasus tie-break dan blok `matching` khusus.
CatalogMatcher _fixture(
  List<Map<String, dynamic>> entries, {
  Map<String, dynamic>? matching,
}) {
  return CatalogMatcher.fromJson(<String, dynamic>{
    'matching': ?matching,
    'entries': entries,
  });
}

/// Blok `matching` lengkap dengan `max_edit_distance` yang bisa diubah.
Map<String, dynamic> _matching({required int maxEditDistance}) {
  return <String, dynamic>{
    'exact_score': 1.0,
    'token_set_score': 0.9,
    'fuzzy_score': 0.8,
    'max_edit_distance': maxEditDistance,
    'min_fuzzy_token_length': 6,
  };
}

void main() {
  test('cocok persis mengembalikan label, categoryId, nama, dan skor exact', () {
    final CatalogHit hit = _matcher().match('air mineral')!;
    expect(hit.label, 'Minuman');
    expect(hit.categoryId, 2);
    expect(hit.matchedName, 'air mineral');
    expect(hit.score, 1.0);
  });

  test('cocok lewat himpunan token', () {
    final CatalogHit hit = _matcher().match('mineral air')!;
    expect(hit.label, 'Minuman');
    expect(hit.matchedName, 'air mineral');
    expect(hit.score, 0.9);
  });

  test('himpunan token adalah kesamaan himpunan, bukan himpunan bagian', () {
    // `frozenset({'air', 'mineral', 'dingin'})` tidak sama dengan
    // `frozenset({'air', 'mineral'})`, jadi entri katalog tidak boleh menelan
    // item lain yang kebetulan memuat namanya.
    expect(_matcher().match('air mineral dingin'), isNull);
  });

  test('salah ketik satu huruf pada satu token tetap cocok lewat fuzzy', () {
    final CatalogHit hit = _matcher().match('indomiee')!;
    expect(hit.label, 'Makanan');
    expect(hit.categoryId, 1);
    expect(hit.matchedName, 'indomie');
    expect(hit.score, 0.8);
  });

  test('kueri dua token tidak pernah masuk tier fuzzy', () {
    // `beras ramso` punya dua token, jadi jarak edit tidak pernah dihitung
    // walau `ramso` hanya satu huruf dari `ramos`.
    expect(_matcher().match('beras ramso'), isNull);
  });

  test('token kueri lebih pendek dari ambang tidak masuk fuzzy', () {
    // `tea` (3 huruf) hanya berjarak 1 dari entri `tes`, tetapi di bawah
    // ambang 6 huruf.
    expect(_matcher().match('tea'), isNull);
  });

  test('entri lebih pendek dari ambang tidak menjadi kandidat fuzzy', () {
    // `sabunn` (6 huruf) berjarak 1 dari entri `sabun` (5 huruf), tetapi
    // entrinya di bawah ambang. `indomiee` tetap cocok, jadi tier fuzzy
    // memang berjalan — yang menolak adalah pengaman panjang entri.
    expect(_matcher().match('sabunn'), isNull);
    expect(_matcher().match('indomiee'), isNotNull);
  });

  test('teks asing tidak cocok', () {
    expect(_matcher().match('bulgogi rice'), isNull);
  });

  test('teks kosong tidak cocok', () {
    expect(_matcher().match(''), isNull);
    expect(_matcher().match('   '), isNull);
  });

  test('katalog kosong tidak melempar', () {
    final CatalogMatcher matcher = CatalogMatcher.empty();
    expect(matcher.size, 0);
    expect(matcher.match('air mineral'), isNull);
  });

  test('tie-break memakai category_id terkecil', () {
    // `sabuni` (kategori 3) didaftarkan lebih dulu dan sama-sama berjarak 1,
    // tetapi `sabuna` (kategori 1) yang menang.
    final CatalogMatcher matcher = _fixture(<Map<String, dynamic>>[
      <String, dynamic>{
        'name': 'sabuni',
        'label': 'Perawatan Diri',
        'category_id': 3,
      },
      <String, dynamic>{
        'name': 'sabuna',
        'label': 'Kebersihan',
        'category_id': 1,
      },
    ]);
    final CatalogHit hit = matcher.match('sabunx')!;
    expect(hit.matchedName, 'sabuna');
    expect(hit.categoryId, 1);
  });

  test('tie-break memakai nama terkecil bila category_id seri', () {
    final CatalogMatcher matcher = _fixture(<Map<String, dynamic>>[
      <String, dynamic>{
        'name': 'sabunz',
        'label': 'Z',
        'category_id': 2,
      },
      <String, dynamic>{
        'name': 'sabuna',
        'label': 'A',
        'category_id': 2,
      },
    ]);
    final CatalogHit hit = matcher.match('sabunx')!;
    expect(hit.matchedName, 'sabuna');
    expect(hit.label, 'A');
  });

  test('kandidat pertama urutan tie-break menang, bukan yang terdekat', () {
    // Dengan `max_edit_distance` 2, `sabxxx` (jarak 2, kategori 1) menang atas
    // `sabuny` (jarak 1, kategori 2) karena urutan tie-break didahulukan.
    // Mengurutkan kandidat menurut jarak akan menyimpang dari oracle Python.
    final CatalogMatcher matcher = _fixture(
      <Map<String, dynamic>>[
        <String, dynamic>{
          'name': 'sabxxx',
          'label': 'Jauh',
          'category_id': 1,
        },
        <String, dynamic>{
          'name': 'sabuny',
          'label': 'Dekat',
          'category_id': 2,
        },
      ],
      matching: _matching(maxEditDistance: 2),
    );
    final CatalogHit hit = matcher.match('sabunx')!;
    expect(hit.matchedName, 'sabxxx');
    expect(hit.categoryId, 1);

    // Jarak 2 tetap ditolak oleh `max_edit_distance` bawaan 1.
    expect(_matcher().match('indomieee'), isNull);
  });

  test('nilai matching dibaca dari aset, bukan di-hardcode', () {
    final CatalogMatcher matcher = _fixture(
      <Map<String, dynamic>>[
        <String, dynamic>{
          'name': 'air mineral',
          'label': 'Minuman',
          'category_id': 2,
        },
        <String, dynamic>{
          'name': 'tes',
          'label': 'Minuman',
          'category_id': 2,
        },
      ],
      matching: <String, dynamic>{
        'exact_score': 0.75,
        'token_set_score': 0.5,
        'fuzzy_score': 0.25,
        'max_edit_distance': 1,
        'min_fuzzy_token_length': 3,
      },
    );
    expect(matcher.match('air mineral')!.score, 0.75);
    expect(matcher.match('mineral air')!.score, 0.5);
    final CatalogHit hit = matcher.match('tea')!;
    expect(hit.matchedName, 'tes');
    expect(hit.score, 0.25);
  });

  test('matching absen memakai nilai bawaan aset', () {
    // Fixture `_matcher()` sengaja tidak punya blok `matching`; fixture kecil
    // seperti ini harus tetap berjalan dengan nilai bawaan 1.0 / 0.9 / 0.8 / 6.
    final CatalogMatcher matcher = _matcher();
    expect(matcher.match('air mineral')!.score, 1.0);
    expect(matcher.match('mineral air')!.score, 0.9);
    expect(matcher.match('indomiee')!.score, 0.8);
    expect(matcher.match('tea'), isNull);
  });

  group('aset nyata', () {
    late CatalogMatcher matcher;

    setUpAll(() {
      final Map<String, dynamic> payload =
          jsonDecode(File('assets/katalog_produk.json').readAsStringSync())
              as Map<String, dynamic>;
      matcher = CatalogMatcher.fromJson(payload);
    });

    test('memuat seluruh 470 entri', () {
      expect(matcher.size, 470);
    });

    test('beras ramos cocok persis', () {
      final CatalogHit hit = matcher.match('beras ramos')!;
      expect(hit.label, 'Makanan');
      expect(hit.categoryId, 1);
      expect(hit.matchedName, 'beras ramos');
      expect(hit.score, 1.0);
    });

    test('ramos beras cocok lewat himpunan token', () {
      final CatalogHit hit = matcher.match('ramos beras')!;
      expect(hit.label, 'Makanan');
      expect(hit.categoryId, 1);
      expect(hit.score, 0.9);
    });

    test('bulgogi rice tidak cocok', () {
      expect(matcher.match('bulgogi rice'), isNull);
    });

    test('katalog kosong tidak cocok dengan apa pun', () {
      final CatalogMatcher empty = CatalogMatcher.empty();
      expect(empty.size, 0);
      expect(empty.match('air mineral'), isNull);
    });
  });
}
