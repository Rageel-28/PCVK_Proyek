import 'dart:io';
import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

import 'package:smart_receipt/ocr/image_quality.dart';

/// Citra "sudah disiapkan" 1000x400 (di atas ambang upscale pipeline): satu
/// baris teks hitam 6 px di tengah dan bintik gelap 4x4. Bintik sebesar ini
/// selamat dari opening morfologi 3x3, tetapi masih kecil menurut kriteria
/// bintik (`_removeSmallDarkBlobs`), jadi hanya tahap baru yang membersihkannya.
img.Image _speckledReceipt({int speckles = 30, int seed = 11}) {
  final img.Image image = img.Image(width: 1000, height: 400);
  img.fill(image, color: img.ColorRgb8(255, 255, 255));
  for (int y = 197; y < 203; y++) {
    for (int x = 60; x < 940; x++) {
      image.setPixelRgb(x, y, 0, 0, 0);
    }
  }
  final Random rng = Random(seed);
  int placed = 0;
  while (placed < speckles) {
    final int x = rng.nextInt(960) + 20;
    final int y = rng.nextInt(360) + 20;
    if (y >= 185 && y <= 215) {
      continue; // jangan menempel pada baris teks
    }
    for (int dy = 0; dy < 4; dy++) {
      for (int dx = 0; dx < 4; dx++) {
        image.setPixelRgb(x + dx, y + dy, 0, 0, 0);
      }
    }
    placed++;
  }
  return image;
}

int _luminanceAt(img.Image image, int x, int y) {
  final img.Pixel p = image.getPixel(x, y);
  return (p.r * 299 + p.g * 587 + p.b * 114) ~/ 1000;
}

/// Menghitung komponen gelap yang kecil di kedua dimensi (implementasi
/// referensi independen dari aturan bintik di `_removeSmallDarkBlobs`).
int _countSmallDarkComponents(img.Image binary) {
  const int maxBox = 6;
  const int maxArea = 24;
  final int w = binary.width;
  final int h = binary.height;
  final List<bool> visited = List<bool>.filled(w * h, false);
  final List<int> stack = <int>[];
  int count = 0;
  for (int start = 0; start < w * h; start++) {
    if (visited[start] || binary.getPixel(start % w, start ~/ w).r > 127) {
      continue;
    }
    stack.add(start);
    visited[start] = true;
    int minX = w, minY = h, maxX = -1, maxY = -1, area = 0;
    while (stack.isNotEmpty) {
      final int current = stack.removeLast();
      final int cx = current % w;
      final int cy = current ~/ w;
      area++;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;
      for (final (int dx, int dy) in const <(int, int)>[
        (1, 0), (-1, 0), (0, 1), (0, -1),
      ]) {
        final int nx = cx + dx;
        final int ny = cy + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        final int n = ny * w + nx;
        if (visited[n] || binary.getPixel(nx, ny).r > 127) continue;
        visited[n] = true;
        stack.add(n);
      }
    }
    if (area <= maxArea &&
        maxX - minX + 1 <= maxBox &&
        maxY - minY + 1 <= maxBox) {
      count++;
    }
  }
  return count;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('prepareBinarized menghapus bintik kecil tanpa menghapus baris teks',
      () async {
    final Directory dir = await Directory.systemTemp.createTemp('speckle');
    try {
      final img.Image source = _speckledReceipt();
      final String srcPath = '${dir.path}/speckle.jpg';
      await File(srcPath).writeAsBytes(img.encodeJpg(source, quality: 92));

      final ImagePreprocessor pre = ImagePreprocessor();
      final String binaryPath = '${dir.path}/binary.jpg';
      await pre.prepareBinarized(
        preparedPath: srcPath,
        outputPath: binaryPath,
      );

      final img.Image binary =
          img.decodeImage(File(binaryPath).readAsBytesSync())!;

      // Teks tetap ada: minimal satu piksel sangat gelap (baris teks utuh).
      int darkest = 255;
      for (int y = 0; y < binary.height; y++) {
        for (int x = 0; x < binary.width; x++) {
          final int lum = _luminanceAt(binary, x, y);
          if (lum < darkest) darkest = lum;
        }
      }
      expect(
        darkest,
        lessThan(80),
        reason: 'baris teks tidak boleh ikut terhapus',
      );

      // Bintik kecil (komponen gelap dengan bounding box <= 6 dan area <= 24)
      // harus hilang; stroke teks lebih panjang sehingga tetap ada.
      expect(_countSmallDarkComponents(binary), 0,
          reason: 'bintik 4x4 seharusnya dibersihkan');
    } finally {
      dir.deleteSync(recursive: true);
    }
  });
}
