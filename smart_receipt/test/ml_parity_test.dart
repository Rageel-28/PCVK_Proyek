import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/item_classifier.dart';

import 'support/model_assets.dart';

/// Uji paritas Python↔Dart untuk **seluruh orkestrator**, bukan hanya model.
///
/// Fixture `test/fixtures/model_parity_predictions.json` dibangkitkan
/// `ML/make_fixtures.py` dengan urutan keputusan yang sama persis dengan
/// [ItemClassifier.classify]: normalisasi sekali -> katalog -> model -> fallback.
/// Oracle-nya `ML/catalog_lookup.py::CatalogMatcher` dan
/// `ML/export_linear.py::replay`, keduanya menerima teks mentah.
///
/// Setiap kasus memuat `raw`, `source`, `topLabel`, `categoryId`, `confidence`,
/// dan `needsReview`; kelimanya dibandingkan supaya kesalahan vektorisasi,
/// pemetaan id, atau gerbang review tidak bisa lolos diam-diam.
late Map<String, dynamic> _catalog;
late Map<String, dynamic> _rules;
late List<dynamic> _cases;

Map<String, dynamic> _readJson(String path) =>
    jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() {
    _catalog = _readJson(ItemClassifier.catalogAsset);
    _rules = _readJson(ItemClassifier.rulesAsset);
    final Map<String, dynamic> fixture =
        _readJson('test/fixtures/model_parity_predictions.json');
    _cases = fixture['cases'] as List<dynamic>;
  });

  test('fixture memuat 300 sampel + adversarial, tanpa raw ganda', () {
    expect(_cases.length, greaterThanOrEqualTo(300));

    final Set<String> raws = <String>{
      for (final dynamic entry in _cases)
        (entry as Map<String, dynamic>)['raw'] as String,
    };
    expect(
      raws.length,
      _cases.length,
      reason: 'fixture tidak boleh memuat raw ganda',
    );

    // Setiap cabang keputusan wajib terwakili; tanpa ini test bisa hijau
    // padahal katalog atau fallback tidak pernah disentuh.
    final Set<String> sources = <String>{
      for (final dynamic entry in _cases)
        (entry as Map<String, dynamic>)['source'] as String,
    };
    expect(sources, containsAll(<String>['catalog', 'model', 'fallback']));
    expect(
      _cases.where(
        (dynamic entry) =>
            (entry as Map<String, dynamic>)['needsReview'] == true,
      ),
      isNotEmpty,
    );
    expect(
      _cases.where(
        (dynamic entry) =>
            (entry as Map<String, dynamic>)['needsReview'] == false,
      ),
      isNotEmpty,
    );

    // Tier fuzzy (skor 0,8) adalah satu-satunya cabang katalog yang tidak
    // pernah tersentuh sampel acak: seluruh hit katalog dari 300 baris adalah
    // exact/token-set. Tanpa assertion ini, regenerasi fixture bisa membuang
    // satu-satunya kasus fuzzy dan cabang itu kehilangan bukti paritas tanpa
    // ada test yang gagal.
    final Iterable<Map<String, dynamic>> fuzzyCases = _cases
        .cast<Map<String, dynamic>>()
        .where(
          (Map<String, dynamic> entry) =>
              entry['source'] == 'catalog' &&
              ((entry['confidence'] as num).toDouble() - 0.8).abs() <= 1e-12,
        );
    expect(
      fuzzyCases,
      isNotEmpty,
      reason: 'fixture harus memuat minimal satu hit katalog fuzzy (0,8); '
          'cabang itu tidak pernah muncul di sampel acak',
    );
  });

  test('Dart mereproduksi keluaran orkestrator Python pada seluruh kasus',
      () async {
    final ItemClassifier classifier = ItemClassifier();
    expect(
      await classifier.loadFromBytes(
        contractBytes: shippedContractBytes(),
        tfliteBytes: shippedTfliteBytes(),
        catalogJson: _catalog,
        rulesJson: _rules,
      ),
      isTrue,
    );

    final List<String> mismatches = <String>[];
    for (final dynamic entry in _cases) {
      final Map<String, dynamic> expected = entry as Map<String, dynamic>;
      final String raw = expected['raw'] as String;
      final ItemPrediction actual = await classifier.classify(raw);

      final double expectedConfidence =
          (expected['confidence'] as num).toDouble();
      // TFLite berjalan dalam float32, sedangkan fixture dihitung Python dalam
      // float64. Selisih probabilitas yang wajar ~1e-7; 1e-4 tetap menangkap
      // kesalahan vektorisasi atau urutan kelas yang nyata.
      final bool sameConfidence =
          (actual.confidence - expectedConfidence).abs() <= 1e-4;

      if (actual.source.name != expected['source'] ||
          actual.topLabel != expected['topLabel'] ||
          actual.categoryId != (expected['categoryId'] as num).toInt() ||
          !sameConfidence ||
          actual.needsReview != (expected['needsReview'] as bool)) {
        final String preview =
            raw.length > 80 ? '${raw.substring(0, 80)}...' : raw;
        mismatches.add(
          'raw="$preview"\n'
          '  expected source=${expected['source']} '
          'topLabel=${expected['topLabel']} '
          'categoryId=${expected['categoryId']} '
          'confidence=$expectedConfidence '
          'needsReview=${expected['needsReview']}\n'
          '  actual   source=${actual.source.name} '
          'topLabel=${actual.topLabel} '
          'categoryId=${actual.categoryId} '
          'confidence=${actual.confidence} '
          'needsReview=${actual.needsReview}',
        );
      }
    }

    expect(mismatches, isEmpty, reason: mismatches.join('\n'));
  });
}
