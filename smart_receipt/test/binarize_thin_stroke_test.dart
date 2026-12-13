import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

import 'package:smart_receipt/ocr/image_quality.dart';

/// Struk sintetis dengan baris teks setebal 1 px dan 2 px (huruf tipis pada
/// struk thermal yang pudar). Binarisasi tidak boleh menghapusnya: itu justru
/// teks yang ingin diselamatkan jalur retry.
img.Image _thinLines() {
  final img.Image image = img.Image(width: 1000, height: 400);
  img.fill(image, color: img.ColorRgb8(255, 255, 255));
  // 1 px: y = 100, 2 px: y = 200..201, 4 px: y = 300..303.
  for (int x = 100; x < 900; x++) {
    image.setPixelRgb(x, 100, 0, 0, 0);
    image.setPixelRgb(x, 200, 0, 0, 0);
    image.setPixelRgb(x, 201, 0, 0, 0);
    for (int dy = 0; dy < 4; dy++) {
      image.setPixelRgb(x, 300 + dy, 0, 0, 0);
    }
  }
  return image;
}

int _darkPixelsInRow(img.Image image, int y) {
  int count = 0;
  for (int x = 0; x < image.width; x++) {
    if (image.getPixel(x, y).r < 128) count++;
  }
  return count;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('prepareBinarized mempertahankan baris teks setebal 1, 2, dan 4 px',
      () async {
    final Directory dir = await Directory.systemTemp.createTemp('thin');
    try {
      final String srcPath = '${dir.path}/thin.png';
      await File(srcPath).writeAsBytes(img.encodePng(_thinLines()));
      final String binPath = '${dir.path}/bin.png';

      await ImagePreprocessor()
          .prepareBinarized(preparedPath: srcPath, outputPath: binPath);
      final img.Image binary =
          img.decodeImage(File(binPath).readAsBytesSync())!;

      expect(
        _darkPixelsInRow(binary, 100),
        greaterThan(400),
        reason: 'baris 1 px tidak boleh terhapus oleh despeckle',
      );
      expect(
        _darkPixelsInRow(binary, 200),
        greaterThan(400),
        reason: 'baris 2 px tidak boleh terhapus',
      );
      expect(
        _darkPixelsInRow(binary, 301),
        greaterThan(400),
        reason: 'baris 4 px harus utuh',
      );
    } finally {
      dir.deleteSync(recursive: true);
    }
  });
}
