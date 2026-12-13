import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:smart_receipt/ml/item_classifier.dart';
import 'package:smart_receipt/ml/tflite_classifier.dart';
import 'package:smart_receipt/ocr/image_quality.dart';
import 'package:smart_receipt/ocr/ocr_engine.dart';
import 'package:smart_receipt/ocr/ocr_raw_text.dart';
import 'package:smart_receipt/ocr/ocr_service.dart';

/// Builds a compact receipt of colour ([r], [g], [b]) centred on a dark desk
/// with horizontal black text bars inside.
img.Image _coloredReceiptOnDesk(int r, int g, int b) {
  final img.Image canvas = img.Image(width: 400, height: 600);
  img.fill(canvas, color: img.ColorRgb8(28, 28, 32));
  for (int y = 90; y < 510; y++) {
    for (int x = 90; x < 310; x++) {
      canvas.setPixelRgb(x, y, r, g, b);
    }
  }
  // Simulated printed lines (4 px tall strokes).
  for (int line = 0; line < 8; line++) {
    final int baseY = 140 + line * 42;
    for (int dy = 0; dy < 4; dy++) {
      for (int x = 115; x < 285; x++) {
        canvas.setPixelRgb(x, baseY + dy, 12, 12, 12);
      }
    }
  }
  return canvas;
}

class _CountingOcrEngine implements OcrEngine {
  int calls = 0;

  @override
  Future<OcrRawResult> recognize(String imagePath) async {
    calls++;
    if (calls == 1) {
      // First pass weak (missing total -> triggers retry).
      return const OcrRawResult(
        lines: <OcrLine>[
          OcrLine(text: 'INDOMARET', left: 10, top: 10, right: 200, bottom: 30),
        ],
        fullText: 'INDOMARET',
      );
    }
    // Second pass (homography / crop) reconciles cleanly!
    return const OcrRawResult(
      lines: <OcrLine>[
        OcrLine(text: 'INDOMARET', left: 10, top: 10, right: 200, bottom: 30),
        OcrLine(
          text: 'AQUA 600ML 1 3.500 3.500',
          left: 10,
          top: 50,
          right: 300,
          bottom: 70,
          confidence: 0.95,
        ),
        OcrLine(
          text: 'TOTAL 3.500',
          left: 10,
          top: 90,
          right: 300,
          bottom: 110,
          confidence: 0.96,
        ),
      ],
      fullText: 'INDOMARET\nAQUA 600ML 1 3.500 3.500\nTOTAL 3.500',
    );
  }

  @override
  bool get needsRawImage => false;

  @override
  Future<void> dispose() async {}
}

class _StubPreprocessor extends ImagePreprocessor {
  int sharpenCalls = 0;
  int binarizeCalls = 0;

  @override
  Future<ImageQualityReport> prepare({
    required String sourcePath,
    required String outputPath,
  }) async {
    await File(sourcePath).copy(outputPath);
    return ImageQualityReport(
      brightness: 180,
      blurScore: 200,
      rotationDegrees: 0,
      width: 400,
      height: 600,
      preparedPath: outputPath,
    );
  }

  @override
  Future<String> preparePerspectiveCorrected({
    required String preparedPath,
    required String outputPath,
  }) async {
    await File(preparedPath).copy(outputPath);
    return outputPath;
  }

  @override
  Future<ImageRegion?> detectPaperBounds(String preparedPath) async => null;

  @override
  Future<ImageRegion?> detectInkBounds(String preparedPath) async => null;

  @override
  Future<String> prepareBinarized({
    required String preparedPath,
    required String outputPath,
  }) async {
    binarizeCalls++;
    await File(preparedPath).copy(outputPath);
    return outputPath;
  }

  @override
  Future<String> prepareSharpened({
    required String preparedPath,
    required String outputPath,
    double amount = 1.2,
  }) async {
    sharpenCalls++;
    await File(preparedPath).copy(outputPath);
    return outputPath;
  }
}

class _RecordingRunner implements TfliteRunner {
  Float32List? lastInput;
  bool closed = false;

  @override
  Future<Float32List> run(Float32List input) async {
    lastInput = Float32List.fromList(input);
    return Float32List.fromList(<double>[0.1, 0.9]);
  }

  @override
  void close() => closed = true;
}

/// Builds a tiny valid `SRLR1` binary contract with 2 features (1 word + 1 char_wb)
/// and configurable [appliesPreprocessing] flag.
Uint8List _miniContract({required bool appliesPreprocessing}) {
  final BytesBuilder b = BytesBuilder();
  void u8(int v) => b.addByte(v & 0xFF);
  void u16(int v) {
    final ByteData d = ByteData(2)..setUint16(0, v, Endian.little);
    b.add(d.buffer.asUint8List());
  }

  void u32(int v) {
    final ByteData d = ByteData(4)..setUint32(0, v, Endian.little);
    b.add(d.buffer.asUint8List());
  }

  void f32(double v) {
    final ByteData d = ByteData(4)..setFloat32(0, v, Endian.little);
    b.add(d.buffer.asUint8List());
  }

  void f64(double v) {
    final ByteData d = ByteData(8)..setFloat64(0, v, Endian.little);
    b.add(d.buffer.asUint8List());
  }

  void str8(String s) {
    final List<int> bytes = s.codeUnits;
    u8(bytes.length);
    b.add(bytes);
  }

  void str16(String s) {
    final List<int> bytes = s.codeUnits;
    u16(bytes.length);
    b.add(bytes);
  }

  b.add('SRLR1'.codeUnits);
  u16(1); // version
  u8(appliesPreprocessing ? 1 : 0); // flags
  u16(2); // nBlocks

  // Block 1: word — vocab contains '50000' (stripped by normalization, kept raw).
  str8('word');
  str8('word');
  u16(1);
  u16(1);
  u8(3); // sublinear + lowercase
  f64(1.0);
  str16(''); // default token pattern
  u32(1); // vocabSize
  u32(1); // idfCount
  f32(1.0);
  u32(0);
  str16('50000');

  // Block 2: char_wb — vocab contains 'zzz'.
  str8('char_wb');
  str8('char_wb');
  u16(3);
  u16(3);
  u8(3);
  f64(1.0);
  str16('');
  u32(1);
  u32(1);
  f32(1.0);
  u32(0);
  str16('zzz');

  // 2 classes
  u16(2);
  str8('Makanan');
  str8('Minuman');

  // Label map
  u16(2);
  str8('Makanan');
  u8(1);
  str8('Minuman');
  u8(2);

  f32(0.37);
  str8('Perlu Review');
  return b.toBytes();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Colored receipt detection and binarisation', () {
    late Directory tmp;
    final ImagePreprocessor preprocessor = ImagePreprocessor();

    setUp(() {
      tmp = Directory.systemTemp.createTempSync('colored_audit_');
    });

    tearDown(() {
      if (tmp.existsSync()) {
        tmp.deleteSync(recursive: true);
      }
    });

    for (final (String name, int r, int g, int b) in const <(String, int, int, int)>[
      ('biru', 70, 105, 200),
      ('merah', 205, 70, 60),
      ('kuning', 236, 214, 62),
    ]) {
      test('$name receipt is detected on desk and preserves print after binarisation',
          () async {
        final String src = '${tmp.path}/${name}_src.jpg';
        final String bin = '${tmp.path}/${name}_bin.jpg';
        await File(src).writeAsBytes(
          img.encodeJpg(_coloredReceiptOnDesk(r, g, b), quality: 92),
        );

        expect(await preprocessor.containsReceiptPaper(src), isTrue);
        final ImageRegion? region = await preprocessor.detectPaperBounds(src);
        expect(region, isNotNull);
        expect(region!.left, inInclusiveRange(60, 120));
        expect(region.right, inInclusiveRange(280, 340));

        await preprocessor.prepareBinarized(preparedPath: src, outputPath: bin);
        final img.Image out = img.decodeImage(File(bin).readAsBytesSync())!;
        int darkInside = 0;
        int brightInside = 0;
        for (int y = 110; y < 490; y++) {
          for (int x = 105; x < 295; x++) {
            final int v = out.getPixel(x, y).r.toInt();
            if (v < 60) darkInside++;
            if (v > 200) brightInside++;
          }
        }
        final int area = (490 - 110) * (295 - 105);
        expect(darkInside / area, inInclusiveRange(0.02, 0.30));
        expect(brightInside / area, greaterThan(0.70));
      });
    }
  });

  group('OcrService retry skips voting once reconciled', () {
    test('does not run prepareSharpened or prepareBinarized after homography reconciles',
        () async {
      final Directory tmp = Directory.systemTemp.createTempSync('ocr_skip_');
      const MethodChannel pathChannel =
          MethodChannel('plugins.flutter.io/path_provider');
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
        pathChannel,
        (MethodCall call) async => tmp.path,
      );
      try {
        final String src = '${tmp.path}/src.jpg';
        await File(src).writeAsBytes(
          img.encodeJpg(_coloredReceiptOnDesk(245, 245, 245), quality: 90),
        );
        final _CountingOcrEngine engine = _CountingOcrEngine();
        final _StubPreprocessor prep = _StubPreprocessor();
        final OcrService service = OcrService(engine: engine, preprocessor: prep);

        final OcrScanResult result = await service.process(src);
        expect(result.parsed.total, 3500);
        expect(result.parsed.items.length, 1);
        expect(engine.calls, 2); // primary + homography only
        expect(prep.binarizeCalls, 0);
        expect(prep.sharpenCalls, 0);
      } finally {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(pathChannel, null);
        tmp.deleteSync(recursive: true);
      }
    });
  });

  group('ItemClassifier tensor validation, preprocessing flag, and waitUntilLoaded', () {
    test('LiteRtRunner reports exact shipped input/output dimensions', () {
      final Uint8List tfliteBytes =
          File('assets/model_kategori_linear.tflite').readAsBytesSync();
      final LiteRtRunner runner = LiteRtRunner.fromBuffer(tfliteBytes);
      try {
        expect(runner.inputDimension, 30000);
        expect(runner.outputDimension, 15);
      } finally {
        runner.close();
      }
    });

    test('rejects mismatched contract dimension against real LiteRtRunner', () async {
      final Uint8List tfliteBytes =
          File('assets/model_kategori_linear.tflite').readAsBytesSync();
      final ItemClassifier classifier = ItemClassifier();
      final bool ok = await classifier.loadFromBytes(
        contractBytes: _miniContract(appliesPreprocessing: true),
        tfliteBytes: tfliteBytes,
      );
      expect(ok, isFalse);
      expect(classifier.isReady, isFalse);
      classifier.dispose();
    });

    test('honors appliesPreprocessing=false when feeding FeatureExtractor', () async {
      final _RecordingRunner runner = _RecordingRunner();
      final ItemClassifier classifier = ItemClassifier();
      final bool ok = await classifier.loadFromBytes(
        contractBytes: _miniContract(appliesPreprocessing: false),
        runner: runner,
      );
      expect(ok, isTrue);

      // '50000' would be stripped by IndonesianTextPreprocessor, so if
      // appliesPreprocessing=false is honored it produces feature index 0 > 0.
      final ItemPrediction pred = await classifier.classify('50000');
      expect(pred.source, ItemPredictionSource.model);
      expect(runner.lastInput, isNotNull);
      expect(runner.lastInput![0], greaterThan(0));
      classifier.dispose();
    });

    test('waitUntilLoaded returns false immediately when load was never started',
        () async {
      final ItemClassifier classifier = ItemClassifier();
      expect(classifier.isLoading, isFalse);
      expect(await classifier.waitUntilLoaded(), isFalse);
    });
  });
}
