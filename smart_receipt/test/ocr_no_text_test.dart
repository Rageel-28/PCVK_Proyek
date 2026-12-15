import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ocr/image_quality.dart';
import 'package:smart_receipt/ocr/ocr_engine.dart';
import 'package:smart_receipt/ocr/ocr_raw_text.dart';
import 'package:smart_receipt/ocr/ocr_service.dart';

/// An engine that reports no text at all, standing in for ML Kit on a photo
/// with nothing legible on it.
class _SilentEngine implements OcrEngine {
  int calls = 0;

  @override
  Future<OcrRawResult> recognize(String imagePath) async {
    calls++;
    return OcrRawResult(lines: const <OcrLine>[], fullText: '');
  }

  @override
  bool get needsRawImage => false;

  @override
  Future<void> dispose() async {}
}

/// Preprocessing that always succeeds and claims paper was found, so the only
/// thing under test is the "no text was read" gate.
class _StubPreprocessor extends ImagePreprocessor {
  @override
  Future<ImageQualityReport> prepare({
    required String sourcePath,
    required String outputPath,
  }) async {
    return ImageQualityReport(
      brightness: 200,
      blurScore: 500,
      rotationDegrees: 0,
      width: 400,
      height: 600,
      preparedPath: sourcePath,
    );
  }

  @override
  Future<bool> containsReceiptPaper(String imagePath) async => true;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory tmp;

  setUp(() async {
    tmp = await Directory.systemTemp.createTemp('ocr_no_text');
    // `OcrService.process` asks path_provider for the temp directory. Stubbing
    // the channel keeps this a unit test instead of needing a real device.
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
      const MethodChannel('plugins.flutter.io/path_provider'),
      (MethodCall call) async => tmp.path,
    );
  });

  tearDown(() async {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
      const MethodChannel('plugins.flutter.io/path_provider'),
      null,
    );
    if (tmp.existsSync()) {
      tmp.deleteSync(recursive: true);
    }
  });

  test('foto tanpa teks melempar OcrFailure, bukan transaksi kosong', () async {
    final File photo = File('${tmp.path}/blank.jpg')
      ..writeAsBytesSync(Uint8List.fromList(<int>[0xFF, 0xD8, 0xFF, 0xD9]));
    final _SilentEngine engine = _SilentEngine();
    final OcrService service =
        OcrService(engine: engine, preprocessor: _StubPreprocessor());

    await expectLater(
      service.process(photo.path),
      throwsA(
        isA<OcrFailure>().having(
          (OcrFailure e) => e.message,
          'message',
          contains('Tidak ada teks yang terbaca'),
        ),
      ),
    );
    // The retry path must not have looped forever on an empty reading.
    expect(engine.calls, lessThanOrEqualTo(3));
  });

  test('hasil OCR kosong ditandai hasRecognizedText == false', () {
    final OcrRawResult raw = OcrRawResult(lines: const <OcrLine>[], fullText: '');
    expect(raw.isEmpty, isTrue);
  });
}
