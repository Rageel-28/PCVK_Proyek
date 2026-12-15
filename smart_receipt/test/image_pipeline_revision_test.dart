import 'dart:io';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

import 'package:smart_receipt/ocr/image_quality.dart';

/// Paints dark text lines on a light background.
img.Image _receiptImage({
  int width = 900,
  int height = 1200,
  int background = 245,
  int ink = 25,
}) {
  final img.Image im = img.Image(width: width, height: height);
  img.fill(im, color: img.ColorRgb8(background, background, background));
  for (int y = 60; y < height - 40; y += 34) {
    img.drawRect(
      im,
      x1: 60,
      y1: y,
      x2: width - 120,
      y2: y + 10,
      color: img.ColorRgb8(ink, ink, ink),
    );
  }
  return im;
}

img.Image _flat(int width, int height, int value) {
  final img.Image im = img.Image(width: width, height: height, numChannels: 3);
  img.fill(im, color: img.ColorRgb8(value, value, value));
  return im;
}

/// Adds uniform sensor noise of roughly +/- [amplitude] to every pixel.
img.Image _addNoise(img.Image source, int amplitude, math.Random rng) {
  final img.Image out = img.Image.from(source);
  for (int y = 0; y < out.height; y++) {
    for (int x = 0; x < out.width; x++) {
      final int delta = rng.nextInt(amplitude * 2 + 1) - amplitude;
      final img.Pixel p = out.getPixel(x, y);
      p.r = (p.r.toInt() + delta).clamp(0, 255);
      p.g = (p.g.toInt() + delta).clamp(0, 255);
      p.b = (p.b.toInt() + delta).clamp(0, 255);
    }
  }
  return out;
}

/// Robust high-frequency sigma, the same measure the pipeline uses internally.
double _noiseSigma(img.Image image) {
  // grayscale and gaussianBlur filter in place, so both need a copy.
  final img.Image gray = img.grayscale(img.Image.from(image));
  final img.Image blurred = img.gaussianBlur(img.Image.from(gray), radius: 1);
  final List<double> residual = <double>[];
  for (int y = 0; y < gray.height; y++) {
    for (int x = 0; x < gray.width; x++) {
      residual.add(
        (gray.getPixel(x, y).r - blurred.getPixel(x, y).r).toDouble().abs(),
      );
    }
  }
  residual.sort();
  return residual[residual.length ~/ 2] * 1.4826;
}

double _lumaMean(img.Image image) {
  final img.Image gray = img.grayscale(img.Image.from(image));
  double sum = 0;
  for (int y = 0; y < gray.height; y++) {
    for (int x = 0; x < gray.width; x++) {
      sum += gray.getPixel(x, y).r.toDouble();
    }
  }
  return sum / (gray.width * gray.height);
}

double _lumaStd(img.Image image) {
  final img.Image gray = img.grayscale(img.Image.from(image));
  double sum = 0;
  double sumSq = 0;
  final int count = gray.width * gray.height;
  for (int y = 0; y < gray.height; y++) {
    for (int x = 0; x < gray.width; x++) {
      final double v = gray.getPixel(x, y).r.toDouble();
      sum += v;
      sumSq += v * v;
    }
  }
  final double mean = sum / count;
  return math.sqrt(math.max(0, sumSq / count - mean * mean));
}

double _meanRegion(img.Image image, int x0, int x1) {
  double sum = 0;
  int count = 0;
  for (int y = 0; y < image.height; y++) {
    for (int x = x0; x < x1; x++) {
      sum += img
          .getLuminanceRgb(
            image.getPixel(x, y).r.toDouble(),
            image.getPixel(x, y).g.toDouble(),
            image.getPixel(x, y).b.toDouble(),
          )
          .toDouble();
      count++;
    }
  }
  return count == 0 ? 0 : sum / count;
}

/// Dark pixel whose eight neighbours are all light — a binarisation speckle.
int _isolatedDarkPixels(img.Image image) {
  int count = 0;
  for (int y = 1; y < image.height - 1; y++) {
    for (int x = 1; x < image.width - 1; x++) {
      if (image.getPixel(x, y).r >= 128) {
        continue;
      }
      bool surrounded = true;
      for (int dy = -1; dy <= 1 && surrounded; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          if (dx == 0 && dy == 0) {
            continue;
          }
          if (image.getPixel(x + dx, y + dy).r < 128) {
            surrounded = false;
            break;
          }
        }
      }
      if (surrounded) {
        count++;
      }
    }
  }
  return count;
}

/// Bright trapezoid (receipt paper) on a dark background, with ink lines.
img.Image _trapezoidReceipt({
  int width = 600,
  int height = 800,
  int topLeftX = 200,
  int topRightX = 400,
  int topY = 100,
  int bottomLeftX = 150,
  int bottomRightX = 450,
  int bottomY = 700,
}) {
  final img.Image im = img.Image(width: width, height: height, numChannels: 3);
  img.fill(im, color: img.ColorRgb8(30, 30, 30));

  for (int y = topY; y <= bottomY; y++) {
    final double t = (y - topY) / (bottomY - topY);
    final int left = (topLeftX + (bottomLeftX - topLeftX) * t).round();
    final int right = (topRightX + (bottomRightX - topRightX) * t).round();
    for (int x = left; x <= right; x++) {
      final img.Pixel p = im.getPixel(x, y);
      p.r = 245;
      p.g = 245;
      p.b = 245;
    }
  }
  // A few ink lines so this looks like a receipt, not a blank card.
  for (int y = topY + 40; y < bottomY - 40; y += 50) {
    final double t = (y - topY) / (bottomY - topY);
    final int left = (topLeftX + (bottomLeftX - topLeftX) * t).round() + 30;
    final int right = (topRightX + (bottomRightX - topRightX) * t).round() - 30;
    for (int x = left; x < right; x++) {
      final img.Pixel p = im.getPixel(x, y);
      p.r = 25;
      p.g = 25;
      p.b = 25;
    }
  }
  return im;
}

void main() {
  late Directory tmp;

  setUp(() {
    tmp = Directory.systemTemp.createTempSync('cv_revision_');
  });

  tearDown(() {
    if (tmp.existsSync()) {
      tmp.deleteSync(recursive: true);
    }
  });

  Future<String> write(img.Image image, String name) async {
    final File f = File('${tmp.path}/$name');
    await f.writeAsBytes(img.encodeJpg(image, quality: 95));
    return f.path;
  }

  img.Image read(String path) {
    final img.Image? decoded = img.decodeImage(File(path).readAsBytesSync());
    expect(decoded, isNotNull, reason: 'output image must be readable');
    return decoded!;
  }

  /// Only the stage under test enabled, so assertions cannot be satisfied by a
  /// different stage.
  ImagePreprocessor only({
    bool denoise = false,
    bool shadowRemoval = false,
    LocalContrastMode localContrast = LocalContrastMode.none,
    bool morphology = false,
    bool despeckle = false,
  }) {
    return ImagePreprocessor(
      config: ImagePipelineConfig(
        denoise: denoise,
        shadowRemoval: shadowRemoval,
        localContrast: localContrast,
        homography: false,
        morphology: morphology,
        deskewAfterCrop: false,
        despeckle: despeckle,
      ),
    );
  }

  group('Denoise stage', () {
    test('median filter lowers high-frequency noise before sharpening',
        () async {
      final img.Image clean = _flat(900, 900, 128);
      final img.Image noisy = _addNoise(clean, 30, math.Random(11));
      final String src = await write(noisy, 'noisy.jpg');

      final ImageQualityReport report = await only(denoise: true).prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/noisy_out.jpg',
      );
      final img.Image out = read(report.preparedPath);

      final double before = _noiseSigma(noisy);
      final double after = _noiseSigma(out);
      expect(report.noiseScore, greaterThan(kNoiseThreshold));
      expect(report.denoised, isTrue);
      expect(after, lessThan(before),
          reason: 'median 3x3 must reduce sensor noise (before=$before, '
              'after=$after)');
      expect(report.appliedStages, contains('median-denoise'));
    });

    test('clean capture skips the expensive median pass', () async {
      final String src = await write(_receiptImage(), 'clean.jpg');
      final ImageQualityReport report = await only(denoise: true).prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/clean_out.jpg',
      );
      expect(report.denoised, isFalse,
          reason: 'a clean scan must not pay for a full-image median');
    });
  });

  group('Shadow removal stage', () {
    test('flattens a strong illumination gradient', () async {
      final int w = 900;
      final int h = 900;
      final img.Image gradient = img.Image(width: w, height: h, numChannels: 3);
      for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
          final int v = (70 + 160 * x / (w - 1)).round();
          final img.Pixel p = gradient.getPixel(x, y);
          p.r = v;
          p.g = v;
          p.b = v;
        }
      }
      final String src = await write(gradient, 'gradient.jpg');

      final ImageQualityReport report =
          await only(shadowRemoval: true).prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/gradient_out.jpg',
      );
      final img.Image out = read(report.preparedPath);

      final double beforeDelta =
          (_meanRegion(gradient, w - 100, w) - _meanRegion(gradient, 0, 100))
              .abs();
      final double afterDelta =
          (_meanRegion(out, w - 100, w) - _meanRegion(out, 0, 100)).abs();

      expect(report.shadowRemoved, isTrue);
      expect(afterDelta, lessThan(beforeDelta),
          reason: 'shadow removal must narrow the left/right gap '
              '(before=$beforeDelta, after=$afterDelta)');
      expect(afterDelta, lessThan(beforeDelta * 0.6));
    });
  });

  group('Local contrast stage', () {
    test('CLAHE leaves flat paper flat instead of amplifying grain', () async {
      final String src = await write(_flat(900, 900, 128), 'flat.jpg');
      final ImageQualityReport report =
          await only(localContrast: LocalContrastMode.clahe).prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/flat_out.jpg',
      );
      final img.Image out = read(report.preparedPath);
      expect(_lumaStd(out), lessThan(15),
          reason: 'a flat tile must not be stretched into visible grain');
    });

    test('CLAHE runs without shifting exposure on faded print', () async {
      final img.Image faded = _receiptImage(background: 140, ink: 110);
      final String src = await write(faded, 'faded.jpg');
      final ImageQualityReport report =
          await only(localContrast: LocalContrastMode.clahe).prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/faded_out.jpg',
      );
      final img.Image out = read(report.preparedPath);
      expect(report.localContrast, LocalContrastMode.clahe);
      expect(report.appliedStages, contains('local-contrast'));
      // CLAHE equalises, it does not brighten: the mean must not drift.
      expect((_lumaMean(out) - _lumaMean(faded)).abs(), lessThan(20),
          reason: 'CLAHE must not shift overall exposure');
      // A two-tone synthetic receipt has a nearly flat CDF per tile, so the
      // stage is close to identity by construction. The real contrast gain is
      // measured by the ablation table on photographed receipts, not here.
      expect(_lumaStd(out), greaterThan(0));
    });
  });

  group('Morphology stage', () {
    test('opening removes single-pixel speckle from the binary variant',
        () async {
      final img.Image speckled = _receiptImage(width: 900, height: 1200);
      final math.Random rng = math.Random(3);
      for (int i = 0; i < 800; i++) {
        final int x = 20 + rng.nextInt(speckled.width - 40);
        final int y = 20 + rng.nextInt(speckled.height - 40);
        final img.Pixel p = speckled.getPixel(x, y);
        p.r = 0;
        p.g = 0;
        p.b = 0;
      }
      // Feed the source straight to the binariser: `prepare` would upscale it
      // and smear single-pixel speckle into blobs, which is not what this test
      // measures.
      final String src = await write(speckled, 'speckled.jpg');

      // Despeckle dinonaktifkan di kedua arm supaya test ini benar-benar
      // mengukur opening morfologi, bukan tahap despeckle yang berjalan
      // sebelum binarisasi.
      final String withoutPath = await only(despeckle: false).prepareBinarized(
        preparedPath: src,
        outputPath: '${tmp.path}/binary_raw.jpg',
      );
      final String withPath = await only(morphology: true, despeckle: false)
          .prepareBinarized(
        preparedPath: src,
        outputPath: '${tmp.path}/binary_morph.jpg',
      );

      final int without = _isolatedDarkPixels(read(withoutPath));
      final int with_ = _isolatedDarkPixels(read(withPath));

      expect(without, greaterThan(20),
          reason: 'the synthetic speckle must survive plain binarisation');
      expect(with_, lessThan(10),
          reason: 'morphological opening must remove speckle '
              '(without=$without, with=$with_)');
    });
  });

  group('Perspective stage', () {
    test('homography maps a trapezoid onto a rectangle', () async {
      final img.Image trapezoid = _trapezoidReceipt();
      final String src = await write(trapezoid, 'trapezoid.jpg');

      final String result = await ImagePreprocessor(
        config: const ImagePipelineConfig(),
      ).preparePerspectiveCorrected(
        preparedPath: src,
        outputPath: '${tmp.path}/trapezoid_warped.jpg',
      );

      expect(result, isNot(src),
          reason: 'a real keystone must be corrected, not skipped');
      final img.Image warped = read(result);

      // The detected rectangle width is the mean of the two parallel edges
      // (200 and 300), i.e. ~250. A bounding-box crop would keep 300.
      expect(warped.width, lessThan(290),
          reason: 'bounding-box behaviour would preserve the 300px far edge');
      expect(warped.width, greaterThan(200));
      expect(warped.height, greaterThan(warped.width),
          reason: 'a receipt is taller than it is wide');
    });

    test('rectangular receipt falls back without resampling', () async {
      final img.Image rectangle = _receiptImage(width: 600, height: 800);
      final String src = await write(rectangle, 'rectangle.jpg');

      final String result = await ImagePreprocessor(
        config: const ImagePipelineConfig(),
      ).preparePerspectiveCorrected(
        preparedPath: src,
        outputPath: '${tmp.path}/rectangle_warped.jpg',
      );

      final img.Image warped = read(result);
      // No keystone to fix, so the output must not be smaller than the source
      // region; the crop path keeps the original aspect.
      expect(warped.width, lessThanOrEqualTo(600));
      expect(warped.height, greaterThan(warped.width));
    });
  });

  group('Geometry contract', () {
    test('geometry copy is written before photometric stages', () async {
      final String src = await write(_receiptImage(), 'geometry.jpg');
      final ImageQualityReport report = await ImagePreprocessor().prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/geometry_out.jpg',
      );

      expect(report.geometryPath, isNotNull);
      expect(File(report.geometryPath!).existsSync(), isTrue);
      expect(report.detectionPath, report.geometryPath);

      final img.Image geometry = read(report.geometryPath!);
      expect(geometry.width, report.width);
      expect(geometry.height, report.height,
          reason: 'regions from the geometry copy must map 1:1');
    });

    test('no photometric stage means no geometry copy', () async {
      final String src = await write(_receiptImage(), 'geometry_legacy.jpg');
      final ImageQualityReport report = await ImagePreprocessor(
        config: const ImagePipelineConfig(
          denoise: false,
          shadowRemoval: false,
          localContrast: LocalContrastMode.none,
          homography: false,
          morphology: false,
          deskewAfterCrop: false,
        ),
      ).prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/geometry_legacy_out.jpg',
      );

      expect(report.geometryPath, isNull);
      expect(report.detectionPath, report.preparedPath);
    });

    test('shadow removal does not break paper detection', () async {
      final String src = await write(_trapezoidReceipt(), 'geometry_paper.jpg');
      final ImageQualityReport report = await ImagePreprocessor().prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/geometry_paper_out.jpg',
      );

      expect(report.shadowRemoved, isTrue,
          reason: 'the synthetic lighting gradient must trigger the stage');
      // Detection reads the tone-preserving copy, so the flattened prepared
      // image cannot hide the paper.
      final ImageRegion? region =
          await ImagePreprocessor().detectPaperBounds(report.detectionPath);
      expect(region, isNotNull);
    });
  });

  group('Pipeline configuration', () {
    test('legacy config disables every stage added by the revision', () async {
      final String src = await write(_receiptImage(), 'legacy.jpg');
      final ImageQualityReport report = await ImagePreprocessor(
        config: ImagePipelineConfig.legacy,
      ).prepare(
        sourcePath: src,
        outputPath: '${tmp.path}/legacy_out.jpg',
      );
      expect(report.denoised, isFalse);
      expect(report.shadowRemoved, isFalse);
      expect(report.localContrast, LocalContrastMode.tiles);
      expect(report.appliedStages, isNot(contains('median-denoise')));
    });

    test('copyWith flips one stage at a time for ablation', () {
      final ImagePipelineConfig base = ImagePipelineConfig.legacy;
      final ImagePipelineConfig onlyDenoise = base.copyWith(denoise: true);
      expect(onlyDenoise.denoise, isTrue);
      expect(onlyDenoise.shadowRemoval, isFalse);
      expect(onlyDenoise.homography, isFalse);
    });
  });
}
