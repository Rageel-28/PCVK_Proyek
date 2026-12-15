import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/model_contract.dart';

void main() {
  late Uint8List bytes;
  setUpAll(
    () => bytes = File('assets/model_kategori_linear.bin').readAsBytesSync(),
  );

  test('parse dua blok dengan dimensi 30000', () {
    final ModelContract c = ModelContract.fromBytes(bytes);
    expect(c.features.word.analyzer, 'word');
    expect(c.features.charWb.analyzer, 'char_wb');
    expect(c.dimension, 30000);
    expect(c.features.word.dimension, 10000);
    expect(c.features.charWb.dimension, 20000);
  });

  test('metadata cocok dengan artefak sumber', () {
    final ModelContract c = ModelContract.fromBytes(bytes);
    expect(c.classes.length, 15);
    expect(c.reviewThreshold, closeTo(0.37, 1e-6));
    expect(c.fallbackLabel, 'Perlu Review');
    expect(c.appliesPreprocessing, isTrue);
    expect(c.labelToCategoryId['Makanan'], 1);
    expect(c.labelToCategoryId['Pakaian & Fashion'], 8);
    expect(
      c.labelToCategoryId.values.every((int v) => v >= 1 && v <= 9),
      isTrue,
    );
  });

  test('magic salah ditolak', () {
    final Uint8List bad = Uint8List.fromList(bytes)..[0] = 0x58;
    expect(() => ModelContract.fromBytes(bad), throwsFormatException);
  });

  test('berkas terpotong ditolak', () {
    final Uint8List truncated = Uint8List.sublistView(bytes, 0, 40);
    expect(() => ModelContract.fromBytes(truncated), throwsFormatException);
  });
}
