import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter/services.dart' show rootBundle;

import '../models/categories.dart';
import 'catalog_matcher.dart';
import 'feature_extractor.dart';
import 'model_contract.dart';
import 'text_normalizer.dart';
import 'tflite_classifier.dart';

/// Lapisan yang menghasilkan sebuah [ItemPrediction].
enum ItemPredictionSource {
  /// Kecocokan persis/token-set/fuzzy dengan katalog produk.
  catalog,

  /// Prediksi model (TFLite) setelah teks dinormalkan.
  model,

  /// Tidak ada sinyal yang bisa dipakai; pemanggil harus meminta konfirmasi.
  fallback,
}

/// Satu prediksi kategori untuk satu baris item struk.
class ItemPrediction {
  const ItemPrediction({
    required this.topLabel,
    required this.categoryId,
    required this.confidence,
    required this.needsReview,
    required this.source,
  });

  /// Label kategori pemenang, mis. `'Makanan'` atau `'Pakaian & Fashion'`.
  ///
  /// Pada jalur [ItemPredictionSource.fallback] nilainya `fallback_label` dari
  /// artefak model (`'Perlu Review'`), bukan label kategori.
  final String topLabel;

  /// Id kategori aplikasi (`kAppCategories`), selalu 1..9.
  final int categoryId;

  /// Skor keyakinan 0..1: skor katalog atau probabilitas softmax model.
  ///
  /// Selalu 0.0 pada jalur fallback.
  final double confidence;

  /// True bila prediksi tidak boleh diterima otomatis.
  final bool needsReview;

  /// Asal prediksi.
  final ItemPredictionSource source;
}

/// Titik masuk inferensi kategori untuk satu baris item struk.
///
/// Urutannya: normalisasi teks **sekali**, lalu katalog, lalu model TFLite.
/// Katalog hanya lapisan opsional di depan model — bila asetnya hilang atau
/// rusak, model tetap dipakai. Bila kontrak `.bin` atau `.tflite` tidak bisa
/// dimuat, [classify] mengembalikan fallback dan tidak pernah melempar.
///
/// Pemanggil tipikal:
///
/// ```dart
/// final ItemClassifier classifier = ItemClassifier();
/// await classifier.load();
/// final ItemPrediction prediction = await classifier.classify('BERAS RAMOS 5KG');
/// ```
class ItemClassifier {
  /// Kontrak vektorisasi `SRLR1`: kosakata, IDF, kelas, peta label, ambang.
  static const String contractAsset = 'assets/model_kategori_linear.bin';

  /// Aset katalog produk; opsional saat runtime.
  static const String catalogAsset = 'assets/katalog_produk.json';

  /// Tabel aturan normalisasi teks.
  static const String rulesAsset = 'assets/text_normalization_id.json';

  /// Model TFLite; satu-satunya jalur inferensi model.
  static const String tfliteAsset = 'assets/model_kategori_linear.tflite';

  /// Label fallback bila artefak tidak menuliskan `fallback_label`.
  static const String _defaultFallbackLabel = 'Perlu Review';

  IndonesianTextPreprocessor _preprocessor = IndonesianTextPreprocessor();
  ModelContract? _contract;
  TfliteClassifier? _tflite;
  CatalogMatcher? _catalog;
  String _fallbackLabel = _defaultFallbackLabel;
  bool _isReady = false;
  Future<bool>? _inFlightLoad;

  /// True bila kontrak dan model TFLite sudah termuat.
  ///
  /// Katalog dan tabel aturan tidak memengaruhi nilai ini: keduanya boleh gagal
  /// tanpa mematikan model.
  bool get isReady => _isReady;

  /// True saat [load] sedang berjalan secara asinkron.
  bool get isLoading => _inFlightLoad != null;

  /// Menunggu pemuatan [load] yang sedang berjalan, atau langsung mengembalikan
  /// [isReady] bila tidak ada pemuatan aktif (termasuk saat belum pernah dipanggil).
  Future<bool> waitUntilLoaded() async {
    final Future<bool>? pending = _inFlightLoad;
    if (pending == null) {
      return _isReady;
    }
    return pending;
  }

  /// Memuat aset lewat `rootBundle`, lalu mendelegasikan ke [loadFromBytes].
  ///
  /// Tidak pernah melempar: aset yang gagal dibaca atau didekode dicatat lewat
  /// [debugPrint] dan komponennya dimatikan sendirian. Kembaliannya sama
  /// dengan [isReady].
  Future<bool> load() {
    final Future<bool>? existing = _inFlightLoad;
    if (existing != null) {
      return existing;
    }
    final Future<bool> task = _loadInternal();
    _inFlightLoad = task;
    return task.whenComplete(() {
      if (identical(_inFlightLoad, task)) {
        _inFlightLoad = null;
      }
    });
  }

  Future<bool> _loadInternal() async {
    final Uint8List? contractBytes = await _readBytes(contractAsset);
    final Map<String, dynamic>? catalogJson = await _readJsonAsset(catalogAsset);
    final Map<String, dynamic>? rulesJson = await _readJsonAsset(rulesAsset);
    if (contractBytes == null) {
      _apply(contract: null, catalogJson: catalogJson, rulesJson: rulesJson);
      return false;
    }
    TfliteRunner? runner;
    try {
      runner = await LiteRtRunner.fromAsset(tfliteAsset);
    } catch (error) {
      debugPrint('ItemClassifier: TFLite gagal dimuat: $error');
    }
    return _apply(
      contract: contractBytes,
      catalogJson: catalogJson,
      rulesJson: rulesJson,
      runner: runner,
    );
  }

  /// Jalur pemuatan untuk test: memakai isi aset yang sudah dibaca pemanggil,
  /// sehingga test tidak butuh `rootBundle`.
  ///
  /// Salah satu dari [runner] atau [tfliteBytes] wajib diisi. [tfliteBytes]
  /// adalah isi `assets/model_kategori_linear.tflite`, **bukan** kontrak
  /// `.bin` — keduanya berkas berbeda.
  Future<bool> loadFromBytes({
    required Uint8List contractBytes,
    Uint8List? tfliteBytes,
    TfliteRunner? runner,
    Map<String, dynamic>? catalogJson,
    Map<String, dynamic>? rulesJson,
  }) async {
    TfliteRunner? effective = runner;
    if (effective == null) {
      if (tfliteBytes == null) {
        throw ArgumentError('loadFromBytes butuh runner atau tfliteBytes');
      }
      try {
        effective = LiteRtRunner.fromBuffer(tfliteBytes);
      } catch (error) {
        debugPrint('ItemClassifier: TFLite gagal dimuat: $error');
      }
    }
    return _apply(
      contract: contractBytes,
      catalogJson: catalogJson,
      rulesJson: rulesJson,
      runner: effective,
    );
  }

  /// Mengklasifikasi satu baris item struk mentah.
  ///
  /// Tidak pernah melempar, untuk input apa pun (termasuk `''`, teks sangat
  /// panjang, dan karakter non-ASCII). Teks dinormalkan tepat sekali; hasilnya
  /// dipakai bersama oleh pencocok katalog dan ekstraktor fitur.
  ///
  /// Sebelum [load]/[loadFromBytes] berhasil dan setelah [dispose], hasilnya
  /// selalu prediksi fallback (`needsReview` true, id [kFallbackCategoryId]).
  Future<ItemPrediction> classify(String rawText) async {
    final String trimmedRaw = rawText.trim();
    if (trimmedRaw.isEmpty) {
      return _fallbackPrediction();
    }

    final String normalized;
    try {
      normalized = _preprocessor.normalize(rawText);
    } catch (error) {
      debugPrint('ItemClassifier: normalisasi gagal: $error');
      return _fallbackPrediction();
    }

    // Model tidak siap berarti aplikasi sedang di jalur review manual; katalog
    // pun tidak dipakai supaya perilakunya seragam.
    final ModelContract? contract = _contract;
    final TfliteClassifier? tflite = _tflite;
    if (!_isReady || contract == null || tflite == null) {
      return _fallbackPrediction();
    }

    final String modelInput =
        contract.appliesPreprocessing ? normalized : trimmedRaw;
    if (modelInput.isEmpty) {
      return _fallbackPrediction();
    }

    final CatalogMatcher? catalog = _catalog;
    if (catalog != null && normalized.isNotEmpty) {
      try {
        final CatalogHit? hit = catalog.match(normalized);
        if (hit != null) {
          return ItemPrediction(
            topLabel: hit.label,
            categoryId: hit.categoryId,
            confidence: hit.score,
            needsReview: false,
            source: ItemPredictionSource.catalog,
          );
        }
      } catch (error) {
        // Katalog rusak saat dipakai tidak boleh menjatuhkan inferensi.
        debugPrint('ItemClassifier: pencocokan katalog gagal: $error');
      }
    }

    try {
      final SparseVector vector = contract.features.transform(modelInput);
      final Float32List dense = Float32List(contract.dimension);
      vector.values.forEach((int index, double value) {
        if (index >= 0 && index < dense.length) {
          dense[index] = value;
        }
      });
      final Float32List probabilities = await tflite.predictDense(dense);
      return _predictionFromProbabilities(
        probabilities,
        contract,
        hasFeatures: !vector.isEmpty,
      );
    } catch (error) {
      debugPrint('ItemClassifier: prediksi model gagal: $error');
      return _fallbackPrediction();
    }
  }

  /// Mengubah distribusi probabilitas TFLite menjadi [ItemPrediction].
  ItemPrediction _predictionFromProbabilities(
    Float32List probabilities,
    ModelContract contract, {
    required bool hasFeatures,
  }) {
    if (probabilities.isEmpty) {
      return _fallbackPrediction();
    }
    int top = 0;
    for (int i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > probabilities[top]) {
        top = i;
      }
    }
    final int classCount =
        probabilities.length < contract.classes.length
            ? probabilities.length
            : contract.classes.length;
    if (top >= classCount) {
      return _fallbackPrediction();
    }
    final String topLabel = contract.classes[top];
    final double confidence = probabilities[top];
    return ItemPrediction(
      topLabel: topLabel,
      categoryId: contract.labelToCategoryId[topLabel] ?? kFallbackCategoryId,
      confidence: confidence,
      needsReview: !hasFeatures || confidence < contract.reviewThreshold,
      source: ItemPredictionSource.model,
    );
  }

  /// Melepas lapisan katalog; dipakai test untuk membuktikan model tetap
  /// bekerja tanpa katalog.
  ///
  /// [isReady] tidak berubah: model tetap siap.
  void detachCatalogForTest() {
    _catalog = null;
  }

  /// Melepas referensi model dan katalog.
  ///
  /// Setelah dipanggil [classify] mengembalikan fallback; pemanggilan ulang
  /// [load] atau [loadFromBytes] memulihkannya.
  void dispose() {
    _contract = null;
    _tflite?.close();
    _tflite = null;
    _catalog = null;
    _isReady = false;
  }

  /// Menerapkan aset ke setiap komponen secara terpisah.
  ///
  /// [contract] null berarti kontrak gagal dibaca atau rusak. Metode ini tidak
  /// melempar.
  bool _apply({
    required Uint8List? contract,
    required Map<String, dynamic>? catalogJson,
    required Map<String, dynamic>? rulesJson,
    TfliteRunner? runner,
  }) {
    _tflite?.close();
    _tflite = null;
    _contract = null;
    _catalog = null;
    _isReady = false;
    _preprocessor = IndonesianTextPreprocessor();
    _fallbackLabel = _defaultFallbackLabel;

    if (rulesJson != null) {
      try {
        _preprocessor.loadFromRules(rulesJson);
      } catch (error) {
        // Tabel bawaan preprocessor tetap berlaku.
        debugPrint('ItemClassifier: aturan normalisasi gagal: $error');
      }
    }

    if (catalogJson != null) {
      try {
        _catalog = CatalogMatcher.fromJson(catalogJson);
      } catch (error) {
        // Katalog hanya lapisan opsional; model tetap boleh dipakai.
        debugPrint('ItemClassifier: katalog gagal dimuat: $error');
      }
    }

    if (contract == null) {
      return false;
    }

    final ModelContract parsed;
    try {
      parsed = ModelContract.fromBytes(contract);
    } catch (error) {
      debugPrint('ItemClassifier: kontrak biner gagal dibaca: $error');
      return false;
    }

    _fallbackLabel = parsed.fallbackLabel;
    if (runner == null) {
      return false;
    }
    if (runner is LiteRtRunner) {
      final int inDim = runner.inputDimension;
      final int outDim = runner.outputDimension;
      if (inDim != parsed.dimension || outDim != parsed.classes.length) {
        debugPrint(
          'ItemClassifier: dimensi TFLite ($inDim -> $outDim) tidak cocok '
          'dengan kontrak (${parsed.dimension} -> ${parsed.classes.length})',
        );
        runner.close();
        return false;
      }
    }
    _contract = parsed;
    _tflite = TfliteClassifier(runner);
    _isReady = true;
    return true;
  }

  /// Membaca satu aset biner; null (setelah [debugPrint]) bila gagal.
  Future<Uint8List?> _readBytes(String assetPath) async {
    try {
      final ByteData data = await rootBundle.load(assetPath);
      return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    } catch (error) {
      debugPrint('ItemClassifier: gagal membaca $assetPath: $error');
      return null;
    }
  }

  /// Membaca satu aset JSON; null (setelah [debugPrint]) bila gagal.
  Future<Map<String, dynamic>?> _readJsonAsset(String assetPath) async {
    try {
      final String raw = await rootBundle.loadString(assetPath);
      return _asJsonObject(jsonDecode(raw), assetPath);
    } catch (error) {
      debugPrint('ItemClassifier: gagal membaca $assetPath: $error');
      return null;
    }
  }

  ItemPrediction _fallbackPrediction() {
    return ItemPrediction(
      topLabel: _fallbackLabel,
      categoryId: kFallbackCategoryId,
      confidence: 0.0,
      needsReview: true,
      source: ItemPredictionSource.fallback,
    );
  }

  static Map<String, dynamic> _asJsonObject(Object? value, String name) {
    if (value is Map<String, dynamic>) {
      return value;
    }
    if (value is Map) {
      return <String, dynamic>{
        for (final MapEntry<Object?, Object?> entry in value.entries)
          entry.key.toString(): entry.value,
      };
    }
    throw ArgumentError.value(value, name, 'harus berupa objek JSON');
  }
}
