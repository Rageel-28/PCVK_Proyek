import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/item_classifier.dart';
import 'package:smart_receipt/models/categories.dart';

import 'support/model_assets.dart';

/// Regresi kategori untuk item yang benar-benar muncul di struk Indonesia.
///
/// Setiap baris di sini adalah kategori yang **tidak ambigu** menurut
/// taksonomi aplikasi ([kAppCategories]); item yang wajar masuk dua kategori
/// (mis. es krim Makanan vs Minuman) sengaja tidak dimasukkan supaya test ini
/// tidak mengabadikan selera.
///
/// Dua bug nyata yang dijaga di sini:
///
/// * alias katalog `BOTOL SUSU` (produk botol bayi) dinormalisasi menjadi
///   `susu` karena `botol` adalah satuan, sehingga **semua susu biasa**
///   dilabeli "Bayi & Anak" lalu jatuh ke Lainnya dengan keyakinan 1.00;
/// * `MARJAN SIRUP` diprediksi model sebagai Kesehatan meski label latihnya
///   Minuman, padahal sirup jelas minuman.
class _Case {
  const _Case(this.raw, this.category);

  final String raw;
  final String category;
}

const List<_Case> _cases = <_Case>[
  // Susu: susu minum adalah Minuman; hanya formula/bayi yang Bayi & Anak.
  _Case('SUSU', 'Minuman'),
  _Case('SUSU ULTRA 1L', 'Minuman'),
  _Case('SUSU UHT ULTRA 1L', 'Minuman'),
  _Case('SUSU CAIR', 'Minuman'),
  _Case('SUSU INDO MILK', 'Minuman'),
  _Case('SUSU KENTAL MANIS', 'Makanan'),
  // Sirup.
  _Case('SIRUP MARJAN', 'Minuman'),
  _Case('MARJAN SIRUP', 'Minuman'),
  // Sembako dan makanan kemasan.
  _Case('BERAS RAMOS 5KG', 'Makanan'),
  _Case('MIE INSTAN INDOMIE', 'Makanan'),
  _Case('GULA PASIR', 'Makanan'),
  _Case('MINYAK GORENG BIMOLI', 'Makanan'),
  _Case('ROTI TAWAR', 'Makanan'),
  _Case('TELUR AYAM', 'Makanan'),
  // Minuman.
  _Case('AIR MINERAL AQUA', 'Minuman'),
  _Case('TEH PUCUK', 'Minuman'),
  _Case('KOPI KAPAL API', 'Minuman'),
  // Rumah tangga.
  _Case('DETERGEN RINSO', 'Rumah Tangga'),
  _Case('TISSUE PASEO', 'Rumah Tangga'),
  _Case('SABUN CUCI PIRING SUNLIGHT', 'Rumah Tangga'),
  // Perawatan diri.
  _Case('SABUN LIFEBUOY', 'Perawatan Diri'),
  _Case('SHAMPO CLEAR', 'Perawatan Diri'),
  _Case('PASTA GIGI PEPSODENT', 'Perawatan Diri'),
  // Kesehatan.
  _Case('OBAT PARACETAMOL', 'Kesehatan'),
  _Case('MASKER MEDIS', 'Kesehatan'),
  // Transportasi, elektronik, pakaian.
  _Case('BENSIN PERTALITE', 'Transportasi'),
  _Case('KABEL USB', 'Elektronik'),
  _Case('KAOS KAKI', 'Pakaian'),
];

Future<ItemClassifier> _loaded() async {
  final ItemClassifier classifier = await loadShippedClassifier();
  expect(classifier.isReady, isTrue, reason: 'artefak model harus termuat');
  return classifier;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('item struk umum masuk kategori yang benar', () async {
    final ItemClassifier classifier = await _loaded();
    final List<String> wrong = <String>[];
    for (final _Case c in _cases) {
      final ItemPrediction p = await classifier.classify(c.raw);
      final String got = kCategoryNameForId(p.categoryId);
      if (got != c.category) {
        wrong.add(
          '"${c.raw}" -> $got (${p.topLabel}, ${p.confidence.toStringAsFixed(2)}, '
          '${p.source.name}), harusnya ${c.category}',
        );
      }
    }
    expect(wrong, isEmpty, reason: wrong.join('\n'));
  });

  test('susu biasa tidak lagi jatuh ke Bayi & Anak', () async {
    final ItemClassifier classifier = await _loaded();
    for (final String raw in <String>['SUSU', 'SUSU ULTRA', 'SUSU CAIR']) {
      final ItemPrediction p = await classifier.classify(raw);
      expect(p.topLabel, 'Minuman', reason: raw);
      expect(p.categoryId, 2, reason: raw);
    }
    // Formula bayi tetap Bayi & Anak (tidak ada kategori aplikasi khusus,
    // jadi id 9 adalah jawaban yang benar untuk taksonomi ini).
    expect((await classifier.classify('SUSU SGM')).categoryId, kFallbackCategoryId);
    expect((await classifier.classify('SUSU BAYI')).categoryId, kFallbackCategoryId);
  });

  test('tidak ada entri katalog yang berupa satuan atau stopword', () async {
    // Nama entri katalog sudah dinormalisasi, dan satuan/stopword dibuang dari
    // kueri. Entri yang namanya persis sebuah satuan tidak akan pernah cocok
    // dan, lebih buruk, bisa mencuri kata umum dari produk lain — persis bug
    // alias `BOTOL SUSU` yang dulu membuat `susu` menjadi Bayi & Anak.
    final Map<String, dynamic> catalog =
        jsonDecode(File(ItemClassifier.catalogAsset).readAsStringSync())
            as Map<String, dynamic>;
    final Map<String, dynamic> rules =
        jsonDecode(File(ItemClassifier.rulesAsset).readAsStringSync())
            as Map<String, dynamic>;
    final Set<String> stripped = <String>{
      ...(rules['units'] as List<dynamic>).cast<String>(),
      ...(rules['stopwords'] as List<dynamic>).cast<String>(),
    };
    final List<String> offenders = <String>[
      for (final dynamic raw in catalog['entries'] as List<dynamic>)
        if (stripped.contains((raw as Map<String, dynamic>)['name'])) raw['name'] as String,
    ];
    expect(offenders, isEmpty);
  });
}
