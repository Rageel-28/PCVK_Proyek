import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:smart_receipt/ocr/image_quality.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('prepare() menangani foto galeri 5312x2988 tanpa gagal', () async {
    final Directory dir = await Directory.systemTemp.createTemp('big');
    try {
      // Sumber identik dimensi dengan receipt_04.jpg yang gagal di emulator.
      final img.Image big = img.Image(width: 5312, height: 2988);
      img.fill(big, color: img.ColorRgb8(240, 238, 232));
      for (int y = 400; y < 2600; y += 60) {
        for (int x = 600; x < 4700; x += 7) {
          big.setPixelRgb(x, y, 30, 30, 30);
        }
      }
      final String src = '${dir.path}/big.jpg';
      File(src).writeAsBytesSync(img.encodeJpg(big, quality: 92));
      final String out = '${dir.path}/out.jpg';

      final ImageQualityReport report = await ImagePreprocessor()
          .prepare(sourcePath: src, outputPath: out);

      expect(File(out).existsSync(), isTrue);
      expect(report.preparedPath, out);
      final img.Image prepared = img.decodeImage(File(out).readAsBytesSync())!;
      expect(prepared.width <= 3000 && prepared.height <= 3000, isTrue,
          reason: 'keluaran harus dalam batas 3000 px');
    } finally {
      dir.deleteSync(recursive: true);
    }
  });
}
