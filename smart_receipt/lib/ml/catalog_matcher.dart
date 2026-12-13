import 'dart:math' as math;

/// Satu hasil pencocokan katalog.
///
/// [score] menandai tingkat yang menang: `exactScore` untuk kecocokan persis,
/// `tokenSetScore` untuk himpunan token yang sama, dan `fuzzyScore` untuk
/// koreksi salah ketik. Nilai-nilainya dibaca dari aset, bukan di-hardcode.
class CatalogHit {
  const CatalogHit({
    required this.label,
    required this.categoryId,
    required this.matchedName,
    required this.score,
  });

  /// Label kategori entri katalog, mis. `'Makanan'`.
  final String label;

  /// Id kategori numerik entri katalog.
  ///
  /// Diteruskan langsung oleh orkestrator inferensi; oracle Python
  /// (`ML/catalog_lookup.py`) juga mengembalikannya.
  final int categoryId;

  /// `name` entri katalog yang cocok, sudah dalam bentuk ternormalisasi.
  final String matchedName;

  /// Skor tingkat pencocokan yang menang.
  final double score;
}

/// Pencocok nama item struk ke katalog produk, dibangun sekali lalu dipakai
/// berulang.
///
/// Ini reproduksi Dart dari `ML/catalog_lookup.py::CatalogMatcher` dan
/// **oracle-nya adalah Python itu**. Urutan pencocokan, sama persis:
///
/// 1. **exact** — teks ternormalisasi sama dengan `name` entri
///    (`exact_score`),
/// 2. **token-set** — himpunan token kueri sama dengan himpunan token entri
///    (`token_set_score`). Kesamaan himpunan, bukan himpunan bagian:
///    `'ramos beras'` cocok dengan `'beras ramos'`, tetapi
///    `'beras ramos premium'` tidak,
/// 3. **fuzzy** — hanya bila kueri **satu token**, panjang kueri dan panjang
///    entri sama-sama >= `min_fuzzy_token_length`, dan tidak ada hit exact /
///    token-set. Kandidat pertama dalam urutan tie-break yang jarak
///    Levenshtein-nya <= `max_edit_distance` yang dipakai — **bukan** kandidat
///    terdekat.
///
/// Tie-break di semua tingkat: `categoryId` terkecil, lalu `name` terkecil
/// secara leksikografis. Semua indeks dan urutan dibangun di konstruktor,
/// jadi [match] tidak pernah memindai seluruh katalog: exact dan token-set
/// O(1), fuzzy hanya menyentuh daftar kandidat satu-token yang sudah tersaring.
///
/// [match] menerima teks yang **sudah dinormalisasi**. Pemanggil menormalkan
/// tepat sekali (lihat Task 10); pencocok ini sengaja tidak mengimpor
/// `IndonesianTextPreprocessor` supaya aturan normalisasi tidak berjalan dua
/// kali dan tanggung jawabnya tetap di satu tempat.
class CatalogMatcher {
  /// Membaca katalog dari payload JSON aset `assets/katalog_produk.json`.
  ///
  /// Skor dan ambang dibaca dari blok `matching`. Bila blok itu **absen**
  /// (fixture kecil buatan tangan), nilai bawaan aset dipakai: 1.0 / 0.9 / 0.8
  /// untuk skor, `max_edit_distance` 1, dan `min_fuzzy_token_length` 6. Bila
  /// blok ada tetapi salah satu kuncinya hilang, konstruksi gagal keras —
  /// sama seperti oracle Python yang akan melempar `KeyError` — supaya aset
  /// yang rusak tidak diam-diam memakai angka berbeda dari Python.
  factory CatalogMatcher.fromJson(Map<String, dynamic> json) {
    final Object? rawEntries = json['entries'];
    if (rawEntries is! List) {
      throw ArgumentError.value(rawEntries, 'entries', 'harus berupa list');
    }
    final List<_CatalogEntry> entries = <_CatalogEntry>[
      for (final Object? raw in rawEntries)
        _CatalogEntry.fromJson(raw as Map<String, dynamic>),
    ];
    return CatalogMatcher._(
      entries: entries,
      rules: _MatchingRules.fromJson(json['matching']),
    );
  }

  /// Katalog kosong: tidak pernah cocok dengan apa pun, tidak pernah melempar.
  CatalogMatcher.empty()
      : this._(
          entries: const <_CatalogEntry>[],
          rules: const _MatchingRules(),
        );

  CatalogMatcher._({
    required List<_CatalogEntry> entries,
    required _MatchingRules rules,
  })  : exactScore = rules.exactScore,
        tokenSetScore = rules.tokenSetScore,
        fuzzyScore = rules.fuzzyScore,
        maxEditDistance = rules.maxEditDistance,
        minFuzzyTokenLength = rules.minFuzzyTokenLength,
        _size = entries.length {
    for (final _CatalogEntry entry in entries) {
      // Sama seperti Python: nama yang bentrok menimpa yang sebelumnya di peta
      // exact. Aset sudah bebas duplikat (Task 5), jadi ini hanya jaring aman
      // untuk fixture.
      _exact[entry.name] = entry;

      final Set<String> keyTokens = _tokens(entry.name).toSet();
      _tokenSets
          .putIfAbsent(_tokenKey(keyTokens), () => <_CatalogEntry>[])
          .add(entry);
      // Python menghitung `len(frozenset(name.split())) == 1`, bukan jumlah
      // token mentah, jadi nama seperti `'mie mie'` tetap dianggap satu token.
      // Kandidat fuzzy dibatasi ke entri yang cukup panjang: jarak edit 1 pada
      // token pendek hampir selalu produk berbeda, bukan salah baca OCR.
      if (keyTokens.length == 1 &&
          entry.name.length >= minFuzzyTokenLength) {
        _fuzzyCandidates.add(entry);
      }
    }

    // Urutkan sekali di depan supaya tie-break di jalur panas hanya "ambil
    // yang pertama", tanpa pengurutan ulang per panggilan.
    for (final List<_CatalogEntry> bucket in _tokenSets.values) {
      bucket.sort(_compareEntries);
    }
    _fuzzyCandidates.sort(_compareEntries);
  }

  /// Skor kecocokan persis; dibaca dari `matching.exact_score`.
  final double exactScore;

  /// Skor kecocokan himpunan token; dibaca dari `matching.token_set_score`.
  final double tokenSetScore;

  /// Skor kecocokan fuzzy; dibaca dari `matching.fuzzy_score`.
  final double fuzzyScore;

  /// Jarak Levenshtein maksimum tier fuzzy; dari `matching.max_edit_distance`.
  final int maxEditDistance;

  /// Panjang minimum kueri **dan** entri untuk tier fuzzy.
  final int minFuzzyTokenLength;

  final int _size;

  final Map<String, _CatalogEntry> _exact = <String, _CatalogEntry>{};
  final Map<String, List<_CatalogEntry>> _tokenSets =
      <String, List<_CatalogEntry>>{};
  final List<_CatalogEntry> _fuzzyCandidates = <_CatalogEntry>[];

  /// Jumlah entri katalog yang diindeks.
  int get size => _size;

  /// Cocokkan [normalizedText] ke katalog.
  ///
  /// Mengembalikan [CatalogHit] atau `null` bila tidak ada yang cocok.
  /// [normalizedText] harus sudah dinormalisasi pemanggil; pencocok tidak
  /// menormalkan apa pun.
  CatalogHit? match(String normalizedText) {
    if (normalizedText.trim().isEmpty) {
      return null;
    }

    final _CatalogEntry? exact = _exact[normalizedText];
    if (exact != null) {
      return exact.toHit(exactScore);
    }

    final List<String> tokens = _tokens(normalizedText);
    final List<_CatalogEntry>? bucket = _tokenSets[_tokenKey(tokens.toSet())];
    if (bucket != null && bucket.isNotEmpty) {
      return bucket.first.toHit(tokenSetScore);
    }

    if (tokens.length == 1) {
      final String query = tokens.single;
      if (query.length < minFuzzyTokenLength) {
        return null;
      }
      for (final _CatalogEntry candidate in _fuzzyCandidates) {
        if (_levenshtein(query, candidate.name, maxEditDistance) <=
            maxEditDistance) {
          return candidate.toHit(fuzzyScore);
        }
      }
    }

    return null;
  }
}

/// Tie-break: `categoryId` terkecil, lalu `name` terkecil secara leksikografis.
int _compareEntries(_CatalogEntry a, _CatalogEntry b) {
  final int byCategory = a.categoryId.compareTo(b.categoryId);
  return byCategory != 0 ? byCategory : a.name.compareTo(b.name);
}

/// Memecah teks seperti `str.split()` Python: semua whitespace, tanpa token
/// kosong.
List<String> _tokens(String text) {
  if (text.trim().isEmpty) {
    return const <String>[];
  }
  return text
      .split(RegExp(r'\s+'))
      .where((String token) => token.isNotEmpty)
      .toList();
}

/// Kunci himpunan token. `Set` tidak bisa dipakai sebagai kunci map di Dart,
/// jadi token unik diurutkan lalu digabung dengan satu spasi — hasilnya
/// deterministik dan setara dengan `frozenset(text.split())` di Python.
String _tokenKey(Set<String> tokens) {
  final List<String> sorted = tokens.toList()..sort();
  return sorted.join(' ');
}

/// Jarak edit Levenshtein dengan batas, meniru `_levenshtein` Python.
///
/// Bila jarak minimum yang mungkin sudah melebihi [limit], kembalikan
/// `limit + 1` lebih awal; angka persisnya tidak dibutuhkan untuk uji ambang.
///
/// Aset katalog seluruhnya ASCII, jadi membandingkan `codeUnitAt` setara
/// dengan membandingkan karakter seperti Python.
int _levenshtein(String a, String b, int limit) {
  if (a == b) {
    return 0;
  }
  if ((a.length - b.length).abs() > limit) {
    return limit + 1;
  }
  if (a.length < b.length) {
    final String swap = a;
    a = b;
    b = swap;
  }

  List<int> previous = List<int>.generate(b.length + 1, (int i) => i);
  for (int i = 1; i <= a.length; i++) {
    final List<int> current = List<int>.filled(b.length + 1, 0);
    current[0] = i;
    for (int j = 1; j <= b.length; j++) {
      final int substitution =
          previous[j - 1] + (a.codeUnitAt(i - 1) == b.codeUnitAt(j - 1) ? 0 : 1);
      final int deletion = previous[j] + 1;
      final int insertion = current[j - 1] + 1;
      current[j] = math.min(substitution, math.min(deletion, insertion));
    }
    previous = current;
    if (previous.reduce(math.min) > limit) {
      return limit + 1;
    }
  }
  return previous.last;
}

/// Aturan pencocokan dari blok `matching` aset.
class _MatchingRules {
  const _MatchingRules({
    this.exactScore = 1.0,
    this.tokenSetScore = 0.9,
    this.fuzzyScore = 0.8,
    this.maxEditDistance = 1,
    this.minFuzzyTokenLength = 6,
  });

  /// Bila [json] null (blok `matching` absen) semua nilai bawaan aset dipakai.
  /// Bila blok ada, kelima kuncinya wajib ada; kunci yang hilang dilempar
  /// sebagai [ArgumentError] agar tidak diam-diam berbeda dari oracle Python.
  factory _MatchingRules.fromJson(Object? json) {
    if (json == null) {
      return const _MatchingRules();
    }
    if (json is! Map) {
      throw ArgumentError.value(
        json,
        'matching',
        'harus berupa objek JSON',
      );
    }
    return _MatchingRules(
      exactScore: _score(json, 'exact_score'),
      tokenSetScore: _score(json, 'token_set_score'),
      fuzzyScore: _score(json, 'fuzzy_score'),
      maxEditDistance: _integer(json, 'max_edit_distance'),
      minFuzzyTokenLength: _integer(json, 'min_fuzzy_token_length'),
    );
  }

  static double _score(Map<Object?, Object?> json, String key) {
    final Object? value = json[key];
    if (value is! num) {
      throw ArgumentError.value(value, 'matching.$key', 'harus berupa angka');
    }
    return value.toDouble();
  }

  static int _integer(Map<Object?, Object?> json, String key) {
    final Object? value = json[key];
    if (value is! num) {
      throw ArgumentError.value(
        value,
        'matching.$key',
        'harus berupa bilangan bulat',
      );
    }
    return value.toInt();
  }

  final double exactScore;
  final double tokenSetScore;
  final double fuzzyScore;
  final int maxEditDistance;
  final int minFuzzyTokenLength;
}

/// Satu entri katalog internal (nama, label, id) tanpa skor.
class _CatalogEntry {
  const _CatalogEntry({
    required this.name,
    required this.label,
    required this.categoryId,
  });

  factory _CatalogEntry.fromJson(Map<String, dynamic> json) {
    return _CatalogEntry(
      name: json['name'] as String,
      label: json['label'] as String,
      categoryId: (json['category_id'] as num).toInt(),
    );
  }

  final String name;
  final String label;
  final int categoryId;

  CatalogHit toHit(double score) {
    return CatalogHit(
      label: label,
      categoryId: categoryId,
      matchedName: name,
      score: score,
    );
  }
}
