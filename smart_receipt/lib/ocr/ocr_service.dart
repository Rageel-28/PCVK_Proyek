import 'dart:developer' as developer;
import 'dart:io';
import 'dart:math' as math;

import 'package:path_provider/path_provider.dart';

import 'image_quality.dart';
import 'ocr_engine.dart';
import 'ocr_raw_text.dart';
import 'ocr_text_corrector.dart';
import 'ocr_voting.dart';
import 'receipt_parser.dart';

/// Everything produced by scanning one receipt.
class OcrScanResult {
  const OcrScanResult({
    required this.sourcePath,
    required this.quality,
    required this.raw,
    required this.parsed,
  });

  /// Original captured/gallery image.
  final String sourcePath;

  /// Preprocessing report + path of the image that was actually OCR'd.
  final ImageQualityReport quality;

  final OcrRawResult raw;
  final ParsedReceipt parsed;

  bool get hasRecognizedText => !raw.isEmpty;
}

/// Raised for user-facing OCR failures (empty result, unreadable image, ...).
class OcrFailure implements Exception {
  OcrFailure(this.message, {this.hint});

  final String message;
  final String? hint;

  @override
  String toString() => message;
}

/// Pipeline stages, surfaced so the UI can show real progress.
enum OcrStage { preprocessing, recognizing, parsing, done }

/// Orkestrasi pipeline lengkap:
/// capture -> pra-proses / analisis kualitas -> OCR klasik PCVK -> parse.
///
/// Mesin OCR dipasang lewat parameter [engine] (mis. `ClassicalOcrEngine`).
/// Mesin yang mengembalikan `needsRawImage == true` diberi citra asli lewat
/// `ImagePreprocessor.analyze()` karena pipeline klasik melakukan praprosesnya
/// sendiri. Tanpa engine, [process] melempar [OcrFailure].
class OcrService {
  OcrService({this.engine, ImagePreprocessor? preprocessor})
      : _preprocessor = preprocessor ?? ImagePreprocessor();

  final OcrEngine? engine;
  final ImagePreprocessor _preprocessor;
  final ReceiptParser _parser = ReceiptParser();

  OcrEngine _requireEngine() {
    final OcrEngine? active = engine;
    if (active == null) {
      throw OcrFailure(
        'Mesin OCR belum tersedia.',
        hint: 'Pastikan mesin OCR klasik sudah dimuat sebelum memindai.',
      );
    }
    return active;
  }

  Future<OcrScanResult> process(
    String sourcePath, {
    void Function(OcrStage stage)? onStage,
  }) async {
    final Directory dir = await getTemporaryDirectory();
    final String preparedPath =
        '${dir.path}/ocr_prepared_${DateTime.now().millisecondsSinceEpoch}.jpg';
    final List<String> tempFiles = <String>[];

    try {
      onStage?.call(OcrStage.preprocessing);
      final OcrEngine engine = _requireEngine();
      final bool rawImage = engine.needsRawImage;
      final ImageQualityReport quality;
      try {
        if (rawImage) {
          // Mesin OCR klasik melakukan praproses sendiri; jangan ubah atau hapus
          // berkas sumber asli.
          quality = await _preprocessor.analyze(sourcePath: sourcePath);
        } else {
          tempFiles.add(preparedPath);
          quality = await _preprocessor.prepare(
            sourcePath: sourcePath,
            outputPath: preparedPath,
          );
        }
      } catch (e, st) {
        developer.log(
          'Preprocessing failed for $sourcePath',
          name: 'OcrService',
          error: e,
          stackTrace: st,
        );
        throw OcrFailure(
          'Gambar tidak dapat diproses.',
          hint: 'Pastikan file gambar valid lalu coba lagi.',
        );
      }
      if (quality.geometryPath != null) {
        tempFiles.add(quality.geometryPath!);
      }

      onStage?.call(OcrStage.recognizing);
      OcrRawResult raw;
      ParsedReceipt parsed;
      try {
        final OcrRawResult rawFromEngine =
            await engine.recognize(quality.preparedPath);
        raw = correctOcrText(rawFromEngine);
        parsed = _parser.parse(raw);
      } on OcrEngineException catch (e) {
        throw OcrFailure('OCR gagal dijalankan.', hint: e.message);
      }

      // Percobaan ulang hanya untuk mesin yang memakai citra hasil praproses
      // (bukan mesin klasik yang sudah menangani deskew/binarisasi sendiri).
      if (!rawImage && _isWeak(parsed)) {
        parsed = await _retryOcr(
          engine: engine,
          quality: quality,
          dir: dir,
          raw: raw,
          parsed: parsed,
          tempFiles: tempFiles,
          onRaw: (OcrRawResult value) => raw = value,
        );
      }

      if (raw.isEmpty) {
        bool paperFound = true;
        try {
          paperFound = await _preprocessor.containsReceiptPaper(
            quality.detectionPath,
          );
        } catch (_) {
          paperFound = true;
        }
        if (!paperFound) {
          throw OcrFailure(
            'Struk tidak terdeteksi pada foto.',
            hint: 'Pastikan struk terlihat utuh dan mengisi sebagian besar '
                'bingkai, lalu hindari latar gelap seperti keyboard.',
          );
        }
        throw OcrFailure(
          'Tidak ada teks yang terbaca pada struk.',
          hint: 'Coba foto ulang dengan pencahayaan lebih terang dan '
              'posisikan struk memenuhi bingkai.',
        );
      }

      if (!rawImage && raw.lineCount < 5 && _isWeak(parsed)) {
        try {
          final String rotatedPath = '${dir.path}/ocr_rotated_'
              '${DateTime.now().millisecondsSinceEpoch}.jpg';
          await _preprocessor.prepareRotated(
            preparedPath: quality.preparedPath,
            outputPath: rotatedPath,
            degrees: 90,
          );
          tempFiles.add(rotatedPath);
          final OcrRawResult rotatedRaw =
              correctOcrText(await engine.recognize(rotatedPath));
          final ParsedReceipt rotatedParsed = _parser.parse(rotatedRaw);
          if (ReceiptParser.scoreOf(rotatedParsed) >
              ReceiptParser.scoreOf(parsed)) {
            raw = rotatedRaw;
            parsed = rotatedParsed;
          }
        } catch (_) {
          // Keep the original result.
        }
      }

      onStage?.call(OcrStage.parsing);
      onStage?.call(OcrStage.done);

      developer.log(
        'OCR selesai: ${raw.lineCount} baris, '
        'store="${parsed.store}", items=${parsed.items.length}, '
        'total=${parsed.total}, sumber=${parsed.source}, '
        'brightness=${quality.brightness.toStringAsFixed(0)}, '
        'blur=${quality.blurScore.toStringAsFixed(1)}, '
        'noise=${quality.noiseScore.toStringAsFixed(1)}, '
        'rotated=${quality.rotationDegrees}°, '
        'rawImage=$rawImage',
        name: 'SmartReceipt.OCR',
      );

      return OcrScanResult(
        sourcePath: sourcePath,
        quality: quality,
        raw: raw,
        parsed: parsed,
      );
    } finally {
      for (final String path in tempFiles) {
        try {
          File(path).deleteSync();
        } catch (_) {
          // Missing or already gone — nothing to clean up.
        }
      }
    }
  }

  Future<void> dispose() async => engine?.dispose();

  /// True when the first pass clearly lost the receipt structure.
  bool _isWeak(ParsedReceipt parsed) {
    if (parsed.items.isEmpty) {
      return true;
    }
    return !ReceiptParser.reconciles(parsed);
  }

  /// Retries OCR on better-prepared variants of the image and keeps the best
  /// reading.
  Future<ParsedReceipt> _retryOcr({
    required OcrEngine engine,
    required ImageQualityReport quality,
    required Directory dir,
    required OcrRawResult raw,
    required ParsedReceipt parsed,
    required List<String> tempFiles,
    required void Function(OcrRawResult) onRaw,
  }) async {
    final int stamp = DateTime.now().millisecondsSinceEpoch;
    ParsedReceipt best = parsed;
    OcrRawResult bestRaw = raw;

    Future<OcrRawResult> attempt(String path) async {
      final OcrRawResult retryRaw =
          correctOcrText(await engine.recognize(path));
      final ParsedReceipt retryParsed = _parser.parse(retryRaw);
      if (candidateBeats(
        candidateScore: ReceiptParser.scoreOf(retryParsed),
        candidateConfidence: retryRaw.averageConfidence,
        bestScore: ReceiptParser.scoreOf(best),
        bestConfidence: bestRaw.averageConfidence,
      )) {
        best = retryParsed;
        bestRaw = retryRaw;
      }
      return retryRaw;
    }

    // 1. Perspective correction.
    try {
      final String perspPath = '${dir.path}/ocr_persp_$stamp.jpg';
      final String result = await _preprocessor.preparePerspectiveCorrected(
        preparedPath: quality.detectionPath,
        outputPath: perspPath,
      );
      tempFiles.add(perspPath);
      if (result == perspPath) {
        await attempt(perspPath);
      }
    } catch (_) {
      // Ignore and continue.
    }

    // 2. Crop + deskew (only if still weak).
    if (_isWeak(best)) {
      ImageRegion? region;
      try {
        region = await _preprocessor.detectPaperBounds(quality.detectionPath);
      } catch (_) {
        region = null;
      }
      if (region == null) {
        try {
          region = await _preprocessor.detectInkBounds(quality.detectionPath);
        } catch (_) {
          region = null;
        }
      }
      region ??= _textBounds(raw);

      if (region != null) {
        final double imageArea = quality.width * quality.height.toDouble();
        final double regionArea = region.width * region.height;
        if (imageArea > 0 && regionArea / imageArea < 0.9) {
          try {
            final String cropPath = '${dir.path}/ocr_crop_$stamp.jpg';
            await _preprocessor.prepareCrop(
              preparedPath: quality.preparedPath,
              outputPath: cropPath,
              left: region.left,
              top: region.top,
              right: region.right,
              bottom: region.bottom,
            );
            tempFiles.add(cropPath);
            await attempt(cropPath);

            if (_isWeak(best) && _preprocessor.config.deskewAfterCrop) {
              try {
                final String deskewPath = '${dir.path}/ocr_deskew_$stamp.jpg';
                final String result = await _preprocessor.prepareDeskewed(
                  preparedPath: cropPath,
                  outputPath: deskewPath,
                );
                if (result == deskewPath) {
                  tempFiles.add(deskewPath);
                  await attempt(deskewPath);
                }
              } catch (_) {
                // Best effort.
              }
            }
          } catch (_) {
            // Ignore.
          }
        }
      }
    }

    // 3. Local binarisation.
    OcrRawResult? binaryRaw;
    if (_isWeak(best)) {
      try {
        final String binaryPath = '${dir.path}/ocr_binary_$stamp.jpg';
        await _preprocessor.prepareBinarized(
          preparedPath: quality.preparedPath,
          outputPath: binaryPath,
        );
        tempFiles.add(binaryPath);
        binaryRaw = await attempt(binaryPath);
      } catch (_) {
        // Ignore.
      }
    }

    // 4. Amount voting across same-resolution variants (only if still weak).
    if (_isWeak(best)) {
      try {
        final String sharpenedPath = '${dir.path}/ocr_sharpened_$stamp.jpg';
        final String sharpenedResult = await _preprocessor.prepareSharpened(
          preparedPath: quality.preparedPath,
          outputPath: sharpenedPath,
        );
        tempFiles.add(sharpenedPath);

        final List<OcrRawResult> variants = <OcrRawResult>[];
        if (sharpenedResult == sharpenedPath) {
          variants.add(correctOcrText(await engine.recognize(sharpenedPath)));
        }
        OcrRawResult? binarized = binaryRaw;
        if (binarized == null) {
          final String binaryPath = '${dir.path}/ocr_binary_vote_$stamp.jpg';
          await _preprocessor.prepareBinarized(
            preparedPath: quality.preparedPath,
            outputPath: binaryPath,
          );
          tempFiles.add(binaryPath);
          binarized = correctOcrText(await engine.recognize(binaryPath));
        }
        variants.add(binarized);

        final OcrRawResult voted = combineAmountVotes(raw, variants);
        final ParsedReceipt votedParsed = _parser.parse(voted);
        if (candidateBeats(
          candidateScore: ReceiptParser.scoreOf(votedParsed),
          candidateConfidence: voted.averageConfidence,
          bestScore: ReceiptParser.scoreOf(best),
          bestConfidence: bestRaw.averageConfidence,
        )) {
          best = votedParsed;
          bestRaw = voted;
        }
      } catch (_) {
        // Best effort.
      }
    }

    onRaw(bestRaw);
    return best;
  }

  ImageRegion? _textBounds(OcrRawResult raw) {
    if (raw.lines.isEmpty) {
      return null;
    }
    double left = double.infinity;
    double top = double.infinity;
    double right = 0;
    double bottom = 0;
    for (final OcrLine line in raw.lines) {
      left = math.min(left, line.left);
      top = math.min(top, line.top);
      right = math.max(right, line.right);
      bottom = math.max(bottom, line.bottom);
    }
    if (right <= left || bottom <= top) {
      return null;
    }
    return ImageRegion(left, top, right, bottom);
  }
}
