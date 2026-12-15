import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/item_classifier.dart';
import 'package:smart_receipt/ml/model_contract.dart';
import 'package:smart_receipt/ml/tflite_classifier.dart';
import 'package:smart_receipt/models/categories.dart';

import 'support/model_assets.dart';

/// Aset dibaca sekali dari disk: model 1,8 MB, jadi mendekode ulang di setiap
/// test hanya memperlambat suite tanpa menguji apa pun yang baru.
late Map<String, dynamic> _catalog;
late Map<String, dynamic> _rules;

Map<String, dynamic> _readJson(String path) =>
    jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;

/// Memuat classifier dari isi aset yang sudah didekode, tanpa `rootBundle`.
///
/// Parameter yang tidak diisi memakai aset asli; test degradasi mengirim
/// salinan yang dirusak agar tidak mengubah fixture bersama.
Future<ItemClassifier> _loaded({
  Uint8List? contractBytes,
  Map<String, dynamic>? catalog,
  Map<String, dynamic>? rules,
}) {
  return loadShippedClassifier(
    contractBytes: contractBytes,
    catalogJson: catalog ?? _catalog,
    rulesJson: rules ?? _rules,
  );
}

void main() {
  // Diperlukan agar `rootBundle` di `load()` bisa membaca aset pada test ini.
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() {
    _catalog = _readJson(ItemClassifier.catalogAsset);
    _rules = _readJson(ItemClassifier.rulesAsset);
  });

  group('katalog', () {
    test('produk katalog dikenali lebih dulu daripada model', () async {
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('BERAS RAMOS 5KG');

      // 'BERAS RAMOS 5KG' -> 'beras ramos', entri katalog persis.
      expect(p.source, ItemPredictionSource.catalog);
      expect(p.topLabel, 'Makanan');
      expect(p.categoryId, 1);
      expect(p.confidence, 1.0);
      expect(p.needsReview, isFalse);
    });

    test('produk katalog minuman memakai id katalog', () async {
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('TEH KOTAK');

      // 'TEH KOTAK' -> 'teh kotak', entri katalog persis.
      expect(p.source, ItemPredictionSource.catalog);
      expect(p.topLabel, 'Minuman');
      expect(p.categoryId, 2);
      expect(p.needsReview, isFalse);
    });

    test('AQUA 600ML bukan hit katalog, jadi jatuh ke model', () async {
      // 'AQUA 600ML' -> 'air mineral', dan aset katalog tidak punya entri
      // bernama tepat 'air mineral' (hanya 'air mineral club', 'air minerale',
      // 'air mineral air minerale'). Ini mengunci perilaku aset yang dikirim.
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('AQUA 600ML');

      expect(p.source, ItemPredictionSource.model);
      expect(p.topLabel, 'Minuman');
      expect(p.categoryId, 2);
      expect(p.needsReview, isFalse);
    });
  });

  group('fallback', () {
    test('teks kosong setelah normalisasi jatuh ke fallback', () async {
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('***');

      expect(p.source, ItemPredictionSource.fallback);
      expect(p.topLabel, 'Perlu Review');
      expect(p.categoryId, kFallbackCategoryId);
      expect(p.confidence, 0.0);
      expect(p.needsReview, isTrue);
    });

    test('string kosong jatuh ke fallback', () async {
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('');

      expect(p.source, ItemPredictionSource.fallback);
      expect(p.categoryId, kFallbackCategoryId);
      expect(p.needsReview, isTrue);
    });
  });

  group('model', () {
    test('label tak dikenal jatuh ke Lainnya, bukan melempar', () async {
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('bulgogi rice premium');

      expect(p.source, ItemPredictionSource.model);
      expect(p.categoryId, inInclusiveRange(1, 9));
    });

    test('categoryId prediksi model dibaca dari label_to_category_id', () async {
      // 'sepatu sneakers' tidak ada di katalog, jadi model yang memutuskan.
      // Model memberi label 'Pakaian & Fashion'; tabel model memetakannya ke 8,
      // sedangkan kCategoryIdForName hanya mengenal 'Pakaian' dan akan
      // mengembalikan 9. Test ini menjaga paritas dengan oracle Python.
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('sepatu sneakers');

      expect(p.source, ItemPredictionSource.model);
      expect(p.topLabel, 'Pakaian & Fashion');
      expect(p.categoryId, 8);
      expect(p.needsReview, isFalse);

      // Bukti bahwa peta model memang berbeda dari daftar kategori aplikasi.
      expect(kCategoryIdForName('Pakaian & Fashion'), kFallbackCategoryId);
    });

    test('peta label dibaca dari kontrak, bukan tabel yang di-hardcode', () {
      // Kontrak menyimpan peta 15 label sendiri; `kCategoryIdForName` hanya
      // mengenal 9 kategori aplikasi dan akan memetakan 'Pakaian & Fashion'
      // ke fallback. Test ini memastikan keduanya memang berbeda, sehingga
      // pemetaan id di classifier tidak mungkin berasal dari tabel aplikasi.
      final ModelContract contract =
          ModelContract.fromBytes(shippedContractBytes());
      expect(contract.labelToCategoryId['Pakaian & Fashion'], 8);
      expect(kCategoryIdForName('Pakaian & Fashion'), kFallbackCategoryId);
    });

    test('model ragu: prediksi dipakai tetapi needsReview true', () async {
      // 'xyzzy' tidak ada di katalog dan tidak punya fitur dikenal yang kuat:
      // model tetap memberi label ('Makanan', argmax intercept) dengan
      // confidence 0.204, di bawah ambang 0.37. Ini jalur "model menebak,
      // tanyakan ke pengguna", berbeda dari fallback "tidak ada prediksi".
      final ItemClassifier c = await _loaded();
      final ItemPrediction p = await c.classify('xyzzy');

      expect(p.source, ItemPredictionSource.model);
      expect(p.topLabel, 'Makanan');
      expect(p.categoryId, 1);
      expect(p.needsReview, isTrue);
    });

    test('tanpa katalog model tetap bekerja', () async {
      final ItemClassifier c = await _loaded();
      c.detachCatalogForTest();
      final ItemPrediction p = await c.classify('mie instan goreng');

      expect(p.source, ItemPredictionSource.model);
      expect(p.topLabel, 'Makanan');
      expect(p.categoryId, 1);
      expect(p.needsReview, isFalse);
    });

    test('detachCatalogForTest tidak mematikan model', () async {
      final ItemClassifier c = await _loaded();
      c.detachCatalogForTest();
      expect(c.isReady, isTrue);
    });
  });

  group('degradasi per komponen', () {
    test('model rusak: isReady false, classify fallback, tidak melempar',
        () async {
      final Uint8List broken = Uint8List.fromList(<int>[0, 1, 2, 3]);
      final ItemClassifier c = await _loaded(contractBytes: broken);

      expect(c.isReady, isFalse);
      final ItemPrediction p = await c.classify('mie instan goreng');
      expect(p.source, ItemPredictionSource.fallback);
      expect(p.topLabel, 'Perlu Review');
      expect(p.categoryId, kFallbackCategoryId);
      expect(p.needsReview, isTrue);

      // Tanpa model yang siap, katalog pun tidak dipakai: aplikasi harus
      // menampilkan jalur review manual.
      expect((await c.classify('BERAS RAMOS 5KG')).source, ItemPredictionSource.fallback);
    });

    test('katalog rusak: isReady tetap true dan model dipakai', () async {
      final ItemClassifier c = await _loaded(catalog: <String, dynamic>{});
      final ItemPrediction p = await c.classify('mie instan goreng');

      expect(c.isReady, isTrue);
      expect(p.source, ItemPredictionSource.model);
      expect(p.topLabel, 'Makanan');
      expect(p.categoryId, 1);
    });

    test('aturan rusak: isReady tetap true dan tabel bawaan dipakai', () async {
      // Jaminan yang diuji: tabel bawaan IndonesianTextPreprocessor tetap utuh.
      // `loadFromRules({})` bukan exception melainkan no-op (tabel kosong
      // diabaikan), jadi inputnya harus yang normalisasinya BERGANTUNG pada
      // tabel. 'AQUA CLUB 600ML' -> 'air mineral club' hanya bila pemetaan
      // 'aqua' -> 'air mineral' masih berlaku, dan hasil itu adalah entri
      // katalog persis; tanpa tabel ia jatuh ke model.
      final ItemClassifier c = await _loaded(rules: <String, dynamic>{});
      expect(c.isReady, isTrue);

      final ItemPrediction p = await c.classify('AQUA CLUB 600ML');
      expect(p.source, ItemPredictionSource.catalog);
      expect(p.topLabel, 'Minuman');
      expect(p.categoryId, 2);
    });
  });

  group('ketahanan', () {
    test('classify tidak melempar untuk input panjang dan non-ASCII', () async {
      final ItemClassifier c = await _loaded();
      final String longLine =
          List<String>.filled(500, 'mie instan goreng').join(' ');

      expect(() => c.classify(longLine), returnsNormally);
      expect(() => c.classify('Kaos Kaki Ünïcode 日本語'), returnsNormally);
      expect((await c.classify('Kaos Kaki Ünïcode 日本語')).categoryId,
          inInclusiveRange(1, 9));
    });

    test('load membaca ketiga aset dari bundle dan siap dipakai', () async {
      final ItemClassifier c = ItemClassifier();

      expect(await c.load(), isTrue);
      expect(c.isReady, isTrue);
      expect((await c.classify('BERAS RAMOS 5KG')).source, ItemPredictionSource.catalog);
    });

    test('classify sebelum load mengembalikan fallback', () async {
      final ItemPrediction p = await ItemClassifier().classify('mie instan goreng');

      expect(p.source, ItemPredictionSource.fallback);
      expect(p.categoryId, kFallbackCategoryId);
    });
  });

  group('paritas TFLite vs replay JSON', () {
    test('probabilitas TFLite cocok dengan fixture pada 300 sampel', () async {
      // Fixture dibangkitkan ML/make_fixtures.py dari aset yang dikirim:
      // `sparse_indices`/`sparse_values` adalah vektor fitur global dan
      // `expected` adalah probabilitas replay JSON untuk kasus yang sama.
      final Map<String, dynamic> fixture = _readJson(
        'test/fixtures/tflite_parity.json',
      );
      final List<dynamic> cases = fixture['cases'] as List<dynamic>;
      expect(cases.length, greaterThanOrEqualTo(300));

      final int dimension =
          ModelContract.fromBytes(shippedContractBytes()).dimension;
      final LiteRtRunner runner = LiteRtRunner.fromBuffer(shippedTfliteBytes());
      double worst = 0;
      int argmaxMismatch = 0;
      try {
        for (final dynamic entry in cases) {
          final Map<String, dynamic> sample = entry as Map<String, dynamic>;
          final Float32List dense = Float32List(dimension);
          final List<num> indices =
              (sample['sparse_indices'] as List<dynamic>).cast<num>();
          final List<num> values =
              (sample['sparse_values'] as List<dynamic>).cast<num>();
          for (int i = 0; i < indices.length; i++) {
            dense[indices[i].toInt()] = values[i].toDouble();
          }
          final Float32List actual = await runner.run(dense);
          final List<num> expected =
              (sample['expected'] as List<dynamic>).cast<num>();
          for (int i = 0; i < expected.length; i++) {
            worst = math.max(worst, (actual[i] - expected[i]).abs());
          }
          int topActual = 0;
          int topExpected = 0;
          for (int i = 1; i < expected.length; i++) {
            if (actual[i] > actual[topActual]) topActual = i;
            if (expected[i] > expected[topExpected]) topExpected = i;
          }
          if (topActual != topExpected) argmaxMismatch++;
        }
      } finally {
        runner.close();
      }

      expect(worst, lessThanOrEqualTo(1e-4));
      expect(argmaxMismatch, 0);
    });
  });
}
