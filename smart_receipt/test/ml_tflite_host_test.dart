import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/tflite_classifier.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('LiteRtRunner memuat .tflite dan mengeluarkan 15 probabilitas', () async {
    final Uint8List bytes =
        File('assets/model_kategori_linear.tflite').readAsBytesSync();
    final LiteRtRunner runner = LiteRtRunner.fromBuffer(bytes);
    final Float32List out = await runner.run(Float32List(30000));
    expect(out.length, 15);
    expect(out.reduce((double a, double b) => a + b), closeTo(1.0, 1e-4));
    runner.close();
  });
}
