
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';
import 'package:smart_receipt/ml/item_classifier.dart';
import 'package:smart_receipt/ocr/image_quality.dart';
import 'package:smart_receipt/ocr/ocr_raw_text.dart';
import 'package:smart_receipt/ocr/ocr_service.dart';
import 'package:smart_receipt/ocr/receipt_parser.dart';
import 'package:smart_receipt/screens/category_classification.dart';

import 'support/model_assets.dart';

/// Classifier yang dimuat dari artefak asli, sama seperti `main.dart`.
Future<ItemClassifier> _loaded() => loadShippedClassifier();

List<ParsedItem> _items(List<String> names) => <ParsedItem>[
      for (final String n in names) ParsedItem(name: n, qty: 1, price: 10000),
    ];

/// Hasil scan minimal: teks OCR dijalankan lewat parser yang sebenarnya.
OcrScanResult _scan(List<String> lines) {
  final OcrRawResult raw = OcrRawResult(
    lines: <OcrLine>[
      for (int i = 0; i < lines.length; i++)
        OcrLine(
          text: lines[i],
          left: 0,
          top: i * 20.0,
          right: 400,
          bottom: i * 20.0 + 18,
        ),
    ],
    fullText: lines.join('\n'),
  );
  return OcrScanResult(
    sourcePath: '/tmp/none.jpg',
    quality: const ImageQualityReport(
      brightness: 200,
      blurScore: 500,
      rotationDegrees: 0,
      width: 600,
      height: 900,
      preparedPath: '/tmp/prepared.jpg',
    ),
    raw: raw,
    parsed: ReceiptParser().parse(raw),
  );
}

void main() {
  test('setiap item dapat tepat satu prediksi, urutannya dipertahankan', () async {
    final ItemClassifier c = await _loaded();
    final List<ParsedItem> items = _items(<String>[
      'mie instan goreng',
      'sabun lifebuoy',
      'BERAS RAMOS 5KG',
    ]);
    final List<ItemPrediction> got = await classifyItems(c, items);
    expect(got.length, items.length);
    expect(got[0].topLabel, 'Makanan');
    expect(got[2].source, ItemPredictionSource.catalog);
    expect(got[2].categoryId, 1);
  });

  test('classifier belum siap: tetap satu prediksi per item, fallback', () async {
    final ItemClassifier notReady = ItemClassifier();
    final List<ItemPrediction> got = await classifyItems(
      notReady,
      _items(<String>['mie instan goreng', 'aqua']),
    );
    expect(got.length, 2);
    for (final ItemPrediction p in got) {
      expect(p.source, ItemPredictionSource.fallback);
      expect(p.needsReview, isTrue);
    }
  });

  test('daftar item kosong menghasilkan daftar prediksi kosong', () async {
    final ItemClassifier c = await _loaded();
    expect(await classifyItems(c, const <ParsedItem>[]), isEmpty);
  });

  testWidgets('classifier belum siap: layar menampilkan item, kategori Lainnya',
      (WidgetTester t) async {
    await t.pumpWidget(MaterialApp(
      home: Provider<ItemClassifier>.value(
        value: ItemClassifier(), // sengaja belum di-load
        child: CategoryClassificationScreen(scan: _scan(<String>[
          'TOKO A', 'MIE INSTAN GORENG', '  3.500', 'TOTAL', '  3.500',
        ])),
      ),
    ));
    await t.pumpAndSettle();
    expect(find.textContaining('MIE INSTAN GORENG', findRichText: true),
        findsOneWidget);
    expect(find.text('Lainnya'), findsWidgets);
  });
}
