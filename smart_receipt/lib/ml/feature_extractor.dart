import 'dart:math' as math;

/// Satu blok TF-IDF dari model ( `word` atau `char_wb` ).
///
/// Seluruh parameter dibaca dari JSON artefak, tidak ada yang di-hardcode:
/// analyzer, rentang n-gram, `sublinear_tf`, `lowercase`, `norm`,
/// `token_pattern`, kosakata, idf, dan bobot blok. Ini penting karena
/// [FeatureExtractor] harus mereproduksi `ML/export_linear.py::replay`
/// persis, termasuk saat model diekspor ulang dengan konfigurasi berbeda.
class FeatureBlock {
  FeatureBlock({
    required this.analyzer,
    required this.minN,
    required this.maxN,
    required this.sublinearTf,
    required this.lowercase,
    required this.norm,
    required this.tokenPattern,
    required this.vocabulary,
    required this.idf,
    this.weight = 1.0,
  }) : _tokenRegExp = _compileTokenPattern(tokenPattern) {
    if (analyzer != 'word' && analyzer != 'char_wb') {
      throw ArgumentError.value(
        analyzer,
        'analyzer',
        "hanya 'word' dan 'char_wb' yang didukung",
      );
    }
    if (minN < 1 || maxN < minN) {
      throw ArgumentError('ngram_range tidak valid: [$minN, $maxN]');
    }
    if (vocabulary.length != idf.length) {
      throw ArgumentError(
        'kosakata (${vocabulary.length}) dan idf (${idf.length}) '
        'panjangnya berbeda',
      );
    }
    if (norm != 'l2') {
      throw ArgumentError.value(norm, 'norm', "hanya 'l2' yang didukung");
    }
  }

  /// Membaca satu blok dari objek JSON artefak model.
  ///
  /// Nilai yang absen memakai default scikit-learn: `ngram_range` [1, 1],
  /// `lowercase` true, `sublinear_tf` false, dan `norm` 'l2'. `weight` 1.0
  /// adalah default `FeatureUnion`, bukan `TfidfVectorizer`.
  ///
  /// Exporter selalu menulis keenam kunci itu, jadi default hanya berlaku untuk
  /// fixture buatan tangan.
  factory FeatureBlock.fromJson(Map<String, dynamic> json) {
    final Object? range = json['ngram_range'];
    final List<int> ngramRange;
    if (range == null) {
      ngramRange = const <int>[1, 1];
    } else if (range is List && range.length == 2) {
      ngramRange = <int>[
        (range[0] as num).toInt(),
        (range[1] as num).toInt(),
      ];
    } else {
      throw ArgumentError.value(
        range,
        'ngram_range',
        'harus berupa list dua bilangan bulat',
      );
    }

    final Object? rawVocabulary = json['vocabulary'];
    if (rawVocabulary is! Map) {
      throw ArgumentError.value(
        rawVocabulary,
        'vocabulary',
        'harus berupa objek JSON',
      );
    }
    final Map<String, int> vocabulary = <String, int>{
      for (final MapEntry<Object?, Object?> e in rawVocabulary.entries)
        e.key.toString(): (e.value as num).toInt(),
    };

    final Object? rawIdf = json['idf'];
    if (rawIdf is! List) {
      throw ArgumentError.value(rawIdf, 'idf', 'harus berupa list');
    }

    // `norm` absen berarti default scikit-learn ('l2'). Tapi `null` eksplisit
    // berarti `TfidfVectorizer(norm=None)`: vektor tanpa normalisasi. Itu
    // belum didukung; lebih baik gagal keras daripada diam-diam berbeda
    // dari `replay`.
    final Object? rawNorm = json['norm'];
    if (json.containsKey('norm') && rawNorm == null) {
      throw ArgumentError.value(
        rawNorm,
        'norm',
        'norm=None (tanpa normalisasi) belum didukung',
      );
    }
    if (rawNorm != null && rawNorm is! String) {
      throw ArgumentError.value(rawNorm, 'norm', 'harus berupa string');
    }

    return FeatureBlock(
      analyzer: json['analyzer'] as String? ?? 'word',
      minN: ngramRange[0],
      maxN: ngramRange[1],
      sublinearTf: json['sublinear_tf'] as bool? ?? false,
      lowercase: json['lowercase'] as bool? ?? true,
      norm: rawNorm as String? ?? 'l2',
      tokenPattern: json['token_pattern'] as String?,
      vocabulary: vocabulary,
      idf: <double>[
        for (final Object? value in rawIdf) (value as num).toDouble(),
      ],
      weight: (json['weight'] as num?)?.toDouble() ?? 1.0,
    );
  }

  /// `'word'` (tokenisasi kata) atau `'char_wb'` (n-gram karakter per kata).
  final String analyzer;

  /// Panjang n-gram minimum (inklusif).
  final int minN;

  /// Panjang n-gram maksimum (inklusif).
  final int maxN;

  /// Bila true, tf = `1 + ln(count)`; bila false, tf = `count`.
  ///
  /// Default `false` mengikuti `TfidfVectorizer(sublinear_tf=False)`.
  final bool sublinearTf;

  /// Bila true, teks di-lowercase sebelum tokenisasi.
  final bool lowercase;

  /// Nama normalisasi. Hanya `'l2'` yang didukung.
  final String norm;

  /// Pola token mentah dari sklearn, mis. `(?u)\b\w\w+\b`.
  ///
  /// Disimpan apa adanya agar artefak tetap bisa diaudit; versi yang
  /// dikompilasi ada di [_tokenRegExp].
  final String? tokenPattern;

  /// Istilah -> indeks lokal blok.
  final Map<String, int> vocabulary;

  /// Bobot idf sejajar dengan indeks lokal blok.
  final List<double> idf;

  /// Pengali blok setelah normalisasi L2 (1/akar(2) untuk model ini).
  final double weight;

  /// Jumlah fitur blok ini (indeks lokal `0..dimension-1`).
  int get dimension => idf.length;

  final RegExp _tokenRegExp;

  /// `(?u)` adalah flag Python; Dart memakai argumen `unicode` pada [RegExp].
  static RegExp _compileTokenPattern(String? pattern) {
    String source = pattern ?? r'\b\w\w+\b';
    if (source.startsWith('(?u)')) {
      source = source.substring(4);
    }
    return RegExp(source, unicode: true);
  }

  /// Vektor TF-IDF blok ini untuk [normalizedText]
  /// (teks sudah dinormalkan upstream).
  ///
  /// Kunci peta adalah indeks lokal blok. Nilai sudah L2-normal lalu dikali
  /// [weight], sama seperti `_tfidf_word`/`_tfidf_char_wb` + bobot di `replay`.
  /// Bila tidak ada istilah yang dikenal, hasilnya peta kosong.
  Map<int, double> transform(String normalizedText) {
    final String text =
        lowercase ? normalizedText.toLowerCase() : normalizedText;

    final Map<int, int> counts = <int, int>{};
    void emit(String term) {
      final int? index = vocabulary[term];
      if (index != null) {
        counts[index] = (counts[index] ?? 0) + 1;
      }
    }

    if (analyzer == 'word') {
      _emitWordNgrams(text, emit);
    } else {
      _emitCharWbNgrams(text, emit);
    }

    if (counts.isEmpty) {
      return const <int, double>{};
    }

    final Map<int, double> vector = <int, double>{};
    for (final MapEntry<int, int> entry in counts.entries) {
      final int count = entry.value;
      final double tf =
          sublinearTf ? 1.0 + math.log(count) : count.toDouble();
      vector[entry.key] = tf * idf[entry.key];
    }

    double sumSquares = 0.0;
    for (final double value in vector.values) {
      sumSquares += value * value;
    }
    if (sumSquares == 0.0) {
      return const <int, double>{};
    }
    final double inverseNorm = 1.0 / math.sqrt(sumSquares);

    return <int, double>{
      for (final MapEntry<int, double> entry in vector.entries)
        entry.key: entry.value * inverseNorm * weight,
    };
  }

  /// Tokenisasi [text] dengan [_tokenRegExp], lalu n-gram kata 1..maxN.
  void _emitWordNgrams(String text, void Function(String term) emit) {
    final List<String> tokens = <String>[
      for (final RegExpMatch match in _tokenRegExp.allMatches(text))
        match.group(0)!,
    ];

    for (int n = minN; n <= maxN; n++) {
      for (int i = 0; i + n <= tokens.length; i++) {
        emit(tokens.sublist(i, i + n).join(' '));
      }
    }
  }

  /// N-gram karakter di dalam batas kata, meniru
  /// `TfidfVectorizer._char_wb_ngrams` baris per baris.
  ///
  /// Aturan `offset == 0` penting: kata yang lebih pendek dari `n` hanya
  /// disumbangkan sekali lalu loop `n` berhenti, bukan diulang untuk `n` lebih
  /// besar. Tanpa aturan ini vektor berbeda dari referensi Python.
  void _emitCharWbNgrams(String text, void Function(String term) emit) {
    final String collapsed = text.replaceAll(_whiteSpaces, ' ');
    for (final String word in collapsed.split(_whiteSpacesRun)) {
      if (word.isEmpty) {
        continue;
      }
      final String padded = ' $word ';
      final int length = padded.length;
      for (int n = minN; n <= maxN; n++) {
        int offset = 0;
        emit(padded.substring(offset, math.min(offset + n, length)));
        while (offset + n < length) {
          offset += 1;
          emit(padded.substring(offset, offset + n));
        }
        if (offset == 0) {
          break;
        }
      }
    }
  }

  /// Sama dengan `_WHITE_SPACES` di `ML/export_linear.py`.
  static final RegExp _whiteSpaces = RegExp(r'\s\s+');

  /// Pemisah kata; `String.split` Python membuang potongan kosong, Dart tidak.
  static final RegExp _whiteSpacesRun = RegExp(r'\s+');
}

/// Vektor fitur renggang: indeks global -> bobot.
class SparseVector {
  const SparseVector(this.values);

  /// Indeks kolom global -> bobot (sudah L2 + bobot blok).
  final Map<int, double> values;

  /// Jumlah fitur non-nol.
  int get length => values.length;

  bool get isEmpty => values.isEmpty;

  /// Hasil kali titik dengan satu baris koefisien padat.
  double dot(List<double> denseRow) {
    double sum = 0.0;
    for (final MapEntry<int, double> entry in values.entries) {
      sum += entry.value * denseRow[entry.key];
    }
    return sum;
  }
}

/// Ekstraktor fitur konkatenasi `word` lalu `char_wb`.
///
/// Urutan blok adalah kontrak: kolom `coef` pada artefak disusun dengan urutan
/// ini, jadi indeks global blok `char_wb` digeser sebesar
/// [FeatureBlock.dimension] blok `word`. [transform] menerima teks yang
/// **sudah** dinormalkan oleh `IndonesianTextPreprocessor`; ia tidak
/// menormalkan ulang.
class FeatureExtractor {
  FeatureExtractor({required this.word, required this.charWb});

  /// Membangun ekstraktor dari objek `blocks` pada artefak model.
  factory FeatureExtractor.fromJson(Map<String, dynamic> json) {
    return FeatureExtractor(
      word: FeatureBlock.fromJson(_asJsonObject(json['word'], 'word')),
      charWb: FeatureBlock.fromJson(_asJsonObject(json['char_wb'], 'char_wb')),
    );
  }

  /// Blok kata; indeks global `0..word.dimension-1`.
  final FeatureBlock word;

  /// Blok `char_wb`; indeks global digeser `word.dimension`.
  final FeatureBlock charWb;

  /// Jumlah kolom koefisien yang diharapkan (word + char_wb).
  int get dimension => word.dimension + charWb.dimension;

  /// Menghitung vektor fitur renggang untuk [normalizedText].
  ///
  /// Teks harus sudah dinormalkan oleh `IndonesianTextPreprocessor`, yang
  /// menjamin keluarannya ASCII (`[a-z0-9 ]`). Jaminan itu yang membuat
  /// `\b`/`\w` Dart (ASCII) identik dengan `\b`/`\w` Python di bawah flag
  /// `(?u)`. Jangan beri teks mentah atau teks beraksen.
  SparseVector transform(String normalizedText) {
    final Map<int, double> merged = <int, double>{};
    word.transform(normalizedText).forEach(
          (int index, double value) => merged[index] = value,
        );
    final int offset = word.dimension;
    charWb.transform(normalizedText).forEach(
          (int index, double value) => merged[offset + index] = value,
        );
    return SparseVector(merged);
  }

  static Map<String, dynamic> _asJsonObject(Object? value, String name) {
    if (value is Map<String, dynamic>) {
      return value;
    }
    if (value is Map) {
      return <String, dynamic>{
        for (final MapEntry<Object?, Object?> e in value.entries)
          e.key.toString(): e.value,
      };
    }
    throw ArgumentError.value(value, name, 'harus berupa objek JSON');
  }
}
