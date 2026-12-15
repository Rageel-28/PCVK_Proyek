import 'dart:convert';
import 'dart:typed_data';

import 'feature_extractor.dart';

/// Kontrak vektorisasi model kategori yang dibaca dari
/// `assets/model_kategori_linear.bin` (format `SRLR1`).
///
/// Berkas biner ini hanya memuat **kamus dan metadata**: kosakata, IDF,
/// rentang n-gram, bobot blok, daftar kelas, peta label → id kategori, ambang
/// review, dan label fallback. Bobot model sendiri ada di `.tflite`; keduanya
/// diekspor dari sumber yang sama di `ML/model_kategori_linear.json`.
///
/// Parser tidak pernah menebak: magic/versi/panjang yang tidak valid melempar
/// [FormatException] agar pemanggil bisa jatuh ke fallback review alih-alih
/// memakai kontrak setengah rusak.
class ModelContract {
  ModelContract._({
    required this.features,
    required this.classes,
    required this.labelToCategoryId,
    required this.reviewThreshold,
    required this.fallbackLabel,
    required this.appliesPreprocessing,
  });

  /// Ekstraktor fitur yang dibangun dari kosakata dan IDF di berkas.
  final FeatureExtractor features;

  /// Label kelas model, urutannya sejajar dengan keluaran TFLite.
  final List<String> classes;

  /// Pemetaan label model (15) ke id kategori aplikasi (1..9).
  final Map<String, int> labelToCategoryId;

  /// Probabilitas top-1 minimum agar prediksi diterima tanpa review.
  final double reviewThreshold;

  /// Label yang dipakai saat model tidak bisa dipakai.
  final String fallbackLabel;

  /// True bila model dilatih dengan praproses `flutter_id_v1`.
  final bool appliesPreprocessing;

  /// Jumlah kolom fitur (word + char_wb); harus sama dengan lebar input TFLite.
  int get dimension => features.dimension;

  static const String _magic = 'SRLR1';
  static const int _version = 1;

  /// Membaca kontrak dari isi berkas biner.
  factory ModelContract.fromBytes(Uint8List bytes) {
    final _Reader reader = _Reader(bytes);

    final String magic = reader.string(5);
    if (magic != _magic) {
      throw const FormatException('magic SRLR1 tidak cocok');
    }
    final int version = reader.u16();
    if (version != _version) {
      throw FormatException('versi $version tidak didukung');
    }
    final int flags = reader.u8();
    final int nBlocks = reader.u16();
    if (nBlocks != 2) {
      throw FormatException('nBlocks $nBlocks tidak didukung');
    }

    final Map<String, FeatureBlock> blocks = <String, FeatureBlock>{};
    for (int i = 0; i < nBlocks; i++) {
      final String name = reader.string(reader.u8());
      blocks[name] = _readBlock(reader);
    }
    final FeatureBlock? word = blocks['word'];
    final FeatureBlock? charWb = blocks['char_wb'];
    if (word == null || charWb == null) {
      throw const FormatException('blok word/char_wb tidak lengkap');
    }

    final int nClasses = reader.u16();
    if (nClasses == 0) {
      throw const FormatException('daftar kelas kosong');
    }
    final List<String> classes = <String>[
      for (int i = 0; i < nClasses; i++) reader.string(reader.u8()),
    ];

    final int nLabels = reader.u16();
    final Map<String, int> labelToCategoryId = <String, int>{};
    for (int i = 0; i < nLabels; i++) {
      final String label = reader.string(reader.u8());
      final int categoryId = reader.u8();
      if (categoryId < 1 || categoryId > 9) {
        throw FormatException('categoryId $categoryId di luar 1..9');
      }
      labelToCategoryId[label] = categoryId;
    }

    final double reviewThreshold = reader.f32();
    if (reviewThreshold < 0 || reviewThreshold > 1) {
      throw FormatException('reviewThreshold $reviewThreshold di luar 0..1');
    }
    final String fallbackLabel = reader.string(reader.u8());

    return ModelContract._(
      features: FeatureExtractor(word: word, charWb: charWb),
      classes: classes,
      labelToCategoryId: labelToCategoryId,
      reviewThreshold: reviewThreshold,
      fallbackLabel: fallbackLabel,
      appliesPreprocessing: (flags & 1) != 0,
    );
  }

  static FeatureBlock _readBlock(_Reader reader) {
    final String analyzer = reader.string(reader.u8());
    final int minN = reader.u16();
    final int maxN = reader.u16();
    final int flags = reader.u8();
    final double weight = reader.f64();
    final int tokenPatternLength = reader.u16();
    final String? tokenPattern =
        tokenPatternLength == 0 ? null : reader.string(tokenPatternLength);
    final int vocabSize = reader.u32();
    final int idfCount = reader.u32();
    if (idfCount != vocabSize) {
      throw FormatException('idfCount $idfCount != vocabSize $vocabSize');
    }
    final List<double> idf = <double>[
      for (int i = 0; i < idfCount; i++) reader.f32(),
    ];
    final Map<String, int> vocabulary = <String, int>{};
    for (int i = 0; i < vocabSize; i++) {
      final int index = reader.u32();
      final String term = reader.string(reader.u16());
      vocabulary[term] = index;
    }
    return FeatureBlock(
      analyzer: analyzer,
      minN: minN,
      maxN: maxN,
      sublinearTf: (flags & 1) != 0,
      lowercase: (flags & (1 << 1)) != 0,
      norm: 'l2',
      tokenPattern: tokenPattern,
      vocabulary: vocabulary,
      idf: idf,
      weight: weight,
    );
  }
}

/// Pembaca little-endian dengan pemeriksaan batas.
class _Reader {
  _Reader(this._data) : _view = ByteData.sublistView(_data);

  final Uint8List _data;
  final ByteData _view;
  int _offset = 0;

  void _require(int size) {
    if (_offset + size > _data.length) {
      throw const FormatException('berkas kontrak terpotong');
    }
  }

  int u8() {
    _require(1);
    return _view.getUint8(_offset++);
  }

  int u16() {
    _require(2);
    final int value = _view.getUint16(_offset, Endian.little);
    _offset += 2;
    return value;
  }

  int u32() {
    _require(4);
    final int value = _view.getUint32(_offset, Endian.little);
    _offset += 4;
    return value;
  }

  double f32() {
    _require(4);
    final double value = _view.getFloat32(_offset, Endian.little);
    _offset += 4;
    return value;
  }

  double f64() {
    _require(8);
    final double value = _view.getFloat64(_offset, Endian.little);
    _offset += 8;
    return value;
  }

  String string(int size) {
    _require(size);
    final String value =
        const Utf8Decoder().convert(Uint8List.sublistView(_data, _offset, _offset + size));
    _offset += size;
    return value;
  }
}
