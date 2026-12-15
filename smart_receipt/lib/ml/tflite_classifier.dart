import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart';

/// Abstraksi runner TFLite: satu metode [run], input/output dense float32.
///
/// Dipisah dari [TfliteClassifier] agar test host bisa menyuntik runner palsu
/// tanpa native libs `flutter_litert`.
abstract class TfliteRunner {
  /// Menjalankan model pada [input] dan mengembalikan output tensor.
  Future<Float32List> run(Float32List input);

  /// Melepas resource native; pemanggilan ulang [run] setelah ini tidak valid.
  void close();
}

/// Implementasi produksi [TfliteRunner] di atas `flutter_litert`.
class LiteRtRunner implements TfliteRunner {
  LiteRtRunner._(this._interpreter);

  final Interpreter _interpreter;

  /// Memuat model dari aset Flutter, mis. `assets/model_kategori_linear.tflite`.
  static Future<LiteRtRunner> fromAsset(String assetPath) async {
    final Interpreter interpreter = await Interpreter.fromAsset(assetPath);
    return LiteRtRunner._(interpreter);
  }

  /// Memuat model dari byte `.tflite` yang sudah dibaca pemanggil.
  ///
  /// Dipakai test host dan pemanggil yang menyimpan model di luar aset.
  static LiteRtRunner fromBuffer(Uint8List bytes) {
    return LiteRtRunner._(Interpreter.fromBuffer(bytes));
  }

  /// Jumlah elemen tensor input (mis. 30000 untuk `[1, 30000]`).
  int get inputDimension =>
      _interpreter.getInputTensors().first.shape.reduce((int a, int b) => a * b);

  /// Jumlah elemen tensor output (mis. 15 untuk `[1, 15]`).
  int get outputDimension =>
      _interpreter.getOutputTensors().first.shape.reduce((int a, int b) => a * b);

  @override
  Future<Float32List> run(Float32List input) async {
    final List<Tensor> outTensors = _interpreter.getOutputTensors();
    final Tensor outTensor = outTensors.first;
    final int outSize = outTensor.shape.reduce((a, b) => a * b);
    final Float32List output = Float32List(outSize);
    _interpreter.run(input, output);
    return output;
  }

  @override
  void close() {
    _interpreter.close();
  }
}

/// Klasifikasi item kategori dari dense fitur via TFLite.
///
/// Ini lapisan tipis: menerima dense input [Float32List] (sudah disiapkan oleh
/// [FeatureExtractor] + [ItemClassifier]), menjalankan runner, dan mengembalikan
/// distribusi probabilitas dari output tensor.
class TfliteClassifier {
  TfliteClassifier(this._runner) {
    _assertLoaded();
  }

  final TfliteRunner _runner;
  bool _closed = false;

  void _assertLoaded() {
    if (_closed) {
      throw StateError('TfliteClassifier sudah ditutup.');
    }
  }

  /// Menjalankan inferensi pada dense input dan mengembalikan probabilitas.
  Future<Float32List> predictDense(Float32List denseInput) {
    _assertLoaded();
    return _runner.run(denseInput);
  }

  /// Melepas resource native; setelah ini instance tidak bisa dipakai lagi.
  ///
  /// Idempoten: pemanggilan kedua tidak menyentuh interpreter lagi, sehingga
  /// pemilik yang membersihkan dua kali (mis. `dispose()` ganda) aman.
  void close() {
    if (_closed) {
      return;
    }
    _closed = true;
    _runner.close();
  }
}
