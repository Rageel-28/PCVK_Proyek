import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;


/// Which local-contrast algorithm the pipeline applies.
enum LocalContrastMode {
  /// No local contrast stage.
  none,

  /// Tile-based mean/standard-deviation stretch (the pre-revision behaviour).
  tiles,

  /// Contrast-limited adaptive histogram equalisation.
  clahe,
}

/// Per-stage switches for the on-device image pipeline.
///
/// The defaults are the full pipeline. [ImagePipelineConfig.legacy] turns every
/// stage added in the revision off, so the ablation table in the report can be
/// reproduced by flipping one stage at a time instead of editing code.
class ImagePipelineConfig {
  const ImagePipelineConfig({
    this.denoise = true,
    this.shadowRemoval = true,
    this.localContrast = LocalContrastMode.clahe,
    this.homography = true,
    this.morphology = true,
    this.deskewAfterCrop = true,
    this.despeckle = true,
  });

  /// Median denoise, applied before sharpening.
  final bool denoise;

  /// Outlier-gated despeckle + small-blob cleanup on the binarised variant.
  final bool despeckle;

  /// Illumination flattening (divide each pixel by a blurred copy).
  final bool shadowRemoval;

  /// Local contrast algorithm; [LocalContrastMode.none] disables the stage.
  final LocalContrastMode localContrast;

  /// True four-corner projective correction instead of a bounding-box crop.
  final bool homography;

  /// Morphological open/close on the binarised variant.
  final bool morphology;

  /// Re-estimate skew on the cropped image instead of the whole frame.
  final bool deskewAfterCrop;

  /// Everything the revision added is disabled.
  static const ImagePipelineConfig legacy = ImagePipelineConfig(
    denoise: false,
    shadowRemoval: false,
    localContrast: LocalContrastMode.tiles,
    homography: false,
    morphology: false,
    deskewAfterCrop: false,
    despeckle: false,
  );

  /// Copy with selected stages overridden; used by the ablation harness.
  ImagePipelineConfig copyWith({
    bool? denoise,
    bool? shadowRemoval,
    LocalContrastMode? localContrast,
    bool? homography,
    bool? morphology,
    bool? deskewAfterCrop,
    bool? despeckle,
  }) {
    return ImagePipelineConfig(
      denoise: denoise ?? this.denoise,
      shadowRemoval: shadowRemoval ?? this.shadowRemoval,
      localContrast: localContrast ?? this.localContrast,
      homography: homography ?? this.homography,
      morphology: morphology ?? this.morphology,
      deskewAfterCrop: deskewAfterCrop ?? this.deskewAfterCrop,
      despeckle: despeckle ?? this.despeckle,
    );
  }
}

/// Preprocessing result applied to a captured receipt image, plus the quality
/// signals used to warn the user about problems that hurt OCR accuracy.
class ImageQualityReport {
  const ImageQualityReport({
    required this.brightness,
    required this.blurScore,
    required this.rotationDegrees,
    required this.width,
    required this.height,
    required this.preparedPath,
    this.lowLight = false,
    this.blurry = false,
    this.rotated = false,
    this.noiseScore = 0,
    this.denoised = false,
    this.shadowRemoved = false,
    this.localContrast = LocalContrastMode.tiles,
    this.geometryPath,
  });

  /// Mean luminance, 0 (black) .. 255 (white).
  final double brightness;

  /// Variance of the Laplacian. Higher = sharper. Below [kBlurThreshold] the
  /// image is considered blurred.
  final double blurScore;

  /// Degrees the image was rotated during preprocessing to make text upright.
  final int rotationDegrees;

  final int width;
  final int height;

  /// Path of the preprocessed image actually sent to the OCR engine.
  final String preparedPath;

  final bool lowLight;
  final bool blurry;
  final bool rotated;

  /// High-pass noise estimate (robust sigma), 0 when not measured.
  final double noiseScore;

  /// True when the median denoise stage actually ran on this image.
  final bool denoised;

  /// True when uneven illumination was flattened.
  final bool shadowRemoved;

  /// Local contrast algorithm that was applied.
  final LocalContrastMode localContrast;

  /// Copy of the image with its original tones, written before any photometric
  /// stage. Use this — not [preparedPath] — for paper/ink/corner detection:
  /// shadow removal flattens exactly the paper-versus-background contrast those
  /// detectors need. Dimensions match [preparedPath], so regions map 1:1.
  ///
  /// `null` when no photometric stage ran, in which case [preparedPath] is
  /// already geometry-safe.
  final String? geometryPath;

  /// Image that geometry detectors should read.
  String get detectionPath => geometryPath ?? preparedPath;

  /// True when at least one quality issue could degrade recognition.
  bool get hasIssue => lowLight || blurry || rotated;

  /// Names of the enhancement stages that actually ran, for logging and for
  /// the ablation report.
  List<String> get appliedStages {
    final List<String> out = <String>[];
    if (lowLight) out.add('gamma');
    if (shadowRemoved) out.add('shadow-removal');
    if (denoised) out.add('median-denoise');
    if (localContrast != LocalContrastMode.none) out.add('local-contrast');
    if (blurry) out.add('unsharp-mask');
    return out;
  }

  /// Human readable issues for the UI.
  List<String> get issues {
    final List<String> out = <String>[];
    if (blurry) {
      out.add('Gambar tampak buram — dipertajam otomatis');
    }
    if (lowLight) {
      out.add('Pencahayaan rendah / gelap');
    }
    if (rotated) {
      out.add('Gambar diputar $rotationDegrees° agar teks tegak');
    }
    return out;
  }
}

/// Blur is detected from Laplacian variance; the threshold is tuned for
/// downscaled receipt photos and errs toward warning rather than failing.
const double kBlurThreshold = 45;

/// Below this mean luminance we treat the capture as low-light.
const double kLowLightThreshold = 82;

/// High-pass noise sigma above which the median denoise stage runs.
///
/// The value is the robust sigma of the residual between the image and a
/// radius-1 Gaussian, which attenuates real noise by roughly half. A clean
/// thermal scan measures under 1; a noisy phone capture in low light measures
/// well above this.
const double kNoiseThreshold = 4.0;

/// Illumination spread (p95 - p5 of the blurred luminance) above which shadow
/// removal runs. A flat scan sits around 10-20; a receipt under a desk lamp
/// with a hard shadow easily exceeds 60.
const double kShadowSpreadThreshold = 40;

class ImagePreprocessor {
  ImagePreprocessor({this.config = const ImagePipelineConfig()});

  /// Stage switches. Tests and the ablation harness override this; the app uses
  /// the full pipeline.
  final ImagePipelineConfig config;

  /// Longest edge used for OCR.
  ///
  /// A camera capture frames the receipt tightly, so its text is already large
  /// in the frame. A gallery photo is a full-resolution shot where the receipt
  /// may occupy only part of the picture, so the same cap would shrink its text
  /// below what ML Kit reads reliably. 3000px keeps both cases legible while
  /// staying within a safe memory budget (~27 MB for the decoded bitmap).
  static const int _maxDimension = 3000;

  /// If the image is smaller than this on its short edge it is upscaled, so
  /// text that came from a screenshot or a distant gallery shot still has
  /// enough pixels per character for the recognizer.
  static const int _minShortEdge = 900;

  /// Crops to a region of interest and upscales it for a second OCR pass.
  ///
  /// Gallery photos usually show more than the receipt: a table, a hand, the
  /// floor. When the recognized text occupies only a small part of the frame,
  /// cropping to it and scaling the crop up gives the recognizer far more
  /// pixels per character than re-reading the full frame.
  Future<String> prepareCrop({
    required String preparedPath,
    required String outputPath,
    required double left,
    required double top,
    required double right,
    required double bottom,
  }) async {
    final img.Image? decoded = await _decode(preparedPath);
    if (decoded == null) {
      return preparedPath;
    }

    final double padX = (right - left) * 0.04;
    final double padY = (bottom - top) * 0.04;
    final int x0 = (left - padX).floor().clamp(0, decoded.width - 1);
    final int y0 = (top - padY).floor().clamp(0, decoded.height - 1);
    final int x1 = (right + padX).ceil().clamp(x0 + 1, decoded.width);
    final int y1 = (bottom + padY).ceil().clamp(y0 + 1, decoded.height);

    img.Image cropped = img.copyCrop(
      decoded,
      x: x0,
      y: y0,
      width: x1 - x0,
      height: y1 - y0,
    );

    // The crop exists to give the recognizer more pixels per character, so it
    // is scaled up to a comfortable size and never downscaled — while still
    // respecting `_maxDimension` on the long edge so a narrow 1-line fallback
    // text box cannot blow up into a multi-dozen-megapixel bitmap.
    final int shortEdge = math.min(cropped.width, cropped.height);
    final int longEdge = math.max(cropped.width, cropped.height);
    const int targetShortEdge = 1600;
    if (shortEdge > 0 &&
        shortEdge < targetShortEdge &&
        longEdge > 0 &&
        longEdge < _maxDimension) {
      final double factor = math.min(
        targetShortEdge / shortEdge,
        _maxDimension / longEdge,
      );
      if (factor > 1.0) {
        cropped = img.copyResize(
          cropped,
          width: (cropped.width * factor).round(),
          height: (cropped.height * factor).round(),
          interpolation: img.Interpolation.cubic,
        );
      }
    }

    final File out = File(outputPath);
    out.parent.createSync(recursive: true);
    await out.writeAsBytes(img.encodeJpg(cropped, quality: 92));
    return outputPath;
  }

  /// Rotates an already-prepared image by [degrees] and writes it to
  /// [outputPath].
  ///
  /// Used as a last-resort OCR retry: a photo imported from the gallery may be
  /// stored sideways with no EXIF orientation left to correct it, in which case
  /// the recognizer reads almost nothing until the image is turned upright.
  Future<String> prepareRotated({
    required String preparedPath,
    required String outputPath,
    required int degrees,
  }) async {
    final img.Image? decoded = await _decode(preparedPath);
    if (decoded == null) {
      return preparedPath;
    }
    decoded.backgroundColor = img.ColorRgb8(255, 255, 255);
    final img.Image rotated =
        img.copyRotate(decoded, angle: degrees.toDouble());
    final File out = File(outputPath);
    out.parent.createSync(recursive: true);
    await out.writeAsBytes(img.encodeJpg(rotated, quality: 92));
    return outputPath;
  }

  /// Finds the bounding box of printed content ("ink") in an already-prepared
  /// image.
  ///
  /// This does not depend on OCR at all: it thresholds luminance with Otsu's
  /// method and takes the extent of the dark pixels. It is what lets the gallery
  /// path crop to the receipt even when the first OCR pass read almost nothing,
  /// which is exactly the case where text-based bounds are useless.
  Future<ImageRegion?> detectInkBounds(String preparedPath) async {
    final img.Image? decoded = await _decode(preparedPath);
    if (decoded == null) {
      return null;
    }

    // Work on a downscaled grayscale copy; only the proportions matter.
    final img.Image gray = img.grayscale(
      decoded.width > 400
          ? img.copyResize(decoded, width: 400)
          : decoded,
    );
    final int w = gray.width;
    final int h = gray.height;
    if (w < 8 || h < 8) {
      return null;
    }

    // Otsu assumes two classes, but a real photo has three: dark print, white
    // receipt paper, and a grey background/table. Otsu then splits paper from
    // background and reports the *background* as "ink", which is useless.
    //
    // Print is always the darkest minority, so threshold halfway between a low
    // percentile (the ink) and the median (paper or background).
    final List<int> histogram = List<int>.filled(256, 0);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        histogram[gray.getPixel(x, y).r.toInt().clamp(0, 255)]++;
      }
    }
    final int total = w * h;

    int percentile(double p) {
      final int target = (total * p).round().clamp(1, total);
      int seen = 0;
      for (int i = 0; i < 256; i++) {
        seen += histogram[i];
        if (seen >= target) {
          return i;
        }
      }
      return 255;
    }

    final int inkLevel = percentile(0.02);
    final int paperLevel = percentile(0.60);
    final int threshold = ((inkLevel + paperLevel) / 2).round();

    // A photo of a receipt is mostly bright paper with dark print. If the split
    // lands very high there is no dark ink at all, so there is nothing to crop
    // to.
    if (threshold > 200 || paperLevel - inkLevel < 20) {
      return null;
    }

    int minX = w;
    int minY = h;
    int maxX = -1;
    int maxY = -1;
    int darkCount = 0;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        if (gray.getPixel(x, y).r <= threshold) {
          darkCount++;
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
        }
      }
    }

    // Too little ink means there is nothing to crop to.
    if (darkCount < total * 0.002 || maxX < minX || maxY < minY) {
      return null;
    }

    // Require the ink to be a meaningful part of the frame; a stray dark border
    // would otherwise make the bounds cover the whole image.
    final double coverage = ((maxX - minX + 1) * (maxY - minY + 1)) / total;
    if (coverage > 0.98) {
      return null;
    }

    final double scaleX = decoded.width / w;
    final double scaleY = decoded.height / h;
    return ImageRegion(
      minX * scaleX,
      minY * scaleY,
      (maxX + 1) * scaleX,
      (maxY + 1) * scaleY,
    );
  }

  /// Finds the bounding box of the receipt *paper* rather than its print.
  ///
  /// [detectInkBounds] looks for the darkest pixels, which is right for a
  /// tightly framed capture but fails on a photo taken on a keyboard: the keys
  /// are darker and larger than the print, so the "ink" box covers the whole
  /// frame and the crop is abandoned. The OCR pass then reads `Q W E R T Y`
  /// off the keys as if it were product text.
  ///
  /// Paper is the opposite signal: the brightest, most rectangular, connected
  /// region. Keys are dark and split into many small blobs, and a table is grey
  /// rather than one bright rectangle, so neither can win this test.
  ///
  /// Returns `null` when no plausible sheet is found — a blank photo, or paper
  /// that already fills the frame so there is nothing to crop to.
  Future<ImageRegion?> detectPaperBounds(String preparedPath) async {
    final _PaperAnalysis? analysis = await _analyzePaper(preparedPath);
    return analysis?.region;
  }

  /// Whether [preparedPath] plausibly contains receipt paper at all.
  ///
  /// Used right after capture to reject a photo of the desk, the keyboard, or
  /// the floor before spending time on OCR. A sheet that already fills the
  /// frame is accepted: [detectPaperBounds] returns no crop region for it, but
  /// a dominant bright rectangle still proves paper is present.
  Future<bool> containsReceiptPaper(String preparedPath) async {
    final _PaperAnalysis? analysis = await _analyzePaper(preparedPath);
    if (analysis == null) {
      // Unreadable image: do not block the user, let the OCR stage report it.
      return true;
    }
    return analysis.region != null || analysis.fillsFrame;
  }

  /// Shared paper-region analysis behind [detectPaperBounds] and
  /// [containsReceiptPaper].
  ///
  /// Uses a two-stage detector:
  /// 1. **Coloured sheet** — detects saturated red/yellow/blue receipt paper
  ///    that would look dark in plain grayscale; returns `null` on ordinary
  ///    white receipts so this path never interferes with them.
  /// 2. **Bright sheet** — the white-paper detector with uneven-light split.
  Future<_PaperAnalysis?> _analyzePaper(String preparedPath) async {
    final img.Image? decoded = await _decode(preparedPath);
    if (decoded == null) {
      return null;
    }
    return _analyzeDecoded(decoded);
  }

  _PaperAnalysis? _analyzeDecoded(img.Image decoded) {
    // Only proportions and large blobs matter, so work small: this keeps the
    // connected-component pass cheap even for a 12 MP gallery photo.
    final img.Image small = decoded.width > 320
        ? img.copyResize(decoded, width: 320)
        : decoded;
    final int w = small.width;
    final int h = small.height;
    if (w < 8 || h < 8) {
      return null;
    }
    final int total = w * h;

    final Uint8List reds = Uint8List(total);
    final Uint8List greens = Uint8List(total);
    final Uint8List blues = Uint8List(total);
    final Uint8List lums = Uint8List(total);
    final Uint8List sats = Uint8List(total);
    for (int y = 0; y < h; y++) {
      final int rowOffset = y * w;
      for (int x = 0; x < w; x++) {
        final img.Pixel p = small.getPixel(x, y);
        final int i = rowOffset + x;
        final int r = p.r.toInt().clamp(0, 255);
        final int g = p.g.toInt().clamp(0, 255);
        final int b = p.b.toInt().clamp(0, 255);
        reds[i] = r;
        greens[i] = g;
        blues[i] = b;
        lums[i] = ((r * 299 + g * 587 + b * 114) ~/ 1000).clamp(0, 255);
        final int mx = math.max(r, math.max(g, b));
        final int mn = math.min(r, math.min(g, b));
        sats[i] = mx == 0 ? 0 : (((mx - mn) * 255) ~/ mx).clamp(0, 255);
      }
    }

    final _PaperAnalysis? colored = _coloredSheet(
      reds: reds,
      greens: greens,
      blues: blues,
      lums: lums,
      sats: sats,
      w: w,
      h: h,
      total: total,
      decoded: decoded,
    );
    if (colored != null) {
      return colored;
    }
    return _brightSheet(
      lums: lums,
      w: w,
      h: h,
      total: total,
      decoded: decoded,
    );
  }

  /// Detects a coloured (red/yellow/blue) receipt sheet by dominant saturated
  /// hue and bridged connected component. Returns `null` on neutral/white paper.
  _PaperAnalysis? _coloredSheet({
    required Uint8List reds,
    required Uint8List greens,
    required Uint8List blues,
    required Uint8List lums,
    required Uint8List sats,
    required int w,
    required int h,
    required int total,
    required img.Image decoded,
  }) {
    const int minSat = 40;
    const int minLum = 35;
    const int hueBins = 12;

    final List<int> hueCount = List<int>.filled(hueBins, 0);
    for (int i = 0; i < total; i++) {
      if (sats[i] < minSat || lums[i] < minLum) {
        continue;
      }
      hueCount[_hueBin(reds[i], greens[i], blues[i])]++;
    }
    int bestHue = -1;
    int bestHueCount = 0;
    for (int bin = 0; bin < hueBins; bin++) {
      if (hueCount[bin] > bestHueCount) {
        bestHueCount = hueCount[bin];
        bestHue = bin;
      }
    }
    if (bestHue < 0 || bestHueCount < total * 0.05) {
      return null;
    }

    int sumR = 0;
    int sumG = 0;
    int sumB = 0;
    int count = 0;
    for (int i = 0; i < total; i++) {
      if (sats[i] < minSat || lums[i] < minLum) {
        continue;
      }
      if (_hueBin(reds[i], greens[i], blues[i]) != bestHue) {
        continue;
      }
      sumR += reds[i];
      sumG += greens[i];
      sumB += blues[i];
      count++;
    }
    if (count == 0) {
      return null;
    }
    final int paperR = sumR ~/ count;
    final int paperG = sumG ~/ count;
    final int paperB = sumB ~/ count;

    const int tolerance = 90;
    final List<bool> mask = List<bool>.filled(total, false);
    for (int i = 0; i < total; i++) {
      if (sats[i] < 30 || lums[i] < minLum) {
        continue;
      }
      final int distance = math.max(
        (reds[i] - paperR).abs(),
        math.max((greens[i] - paperG).abs(), (blues[i] - paperB).abs()),
      );
      if (distance <= tolerance) {
        mask[i] = true;
      }
    }

    final int radius = math.max(2, (math.min(w, h) * 0.012).round());
    final List<bool> dilated = _dilateMask(mask, w, h, radius);
    final List<int>? box = _largestComponentBox(dilated, w, h);
    if (box == null) {
      return null;
    }

    final int x0 = (box[0] + radius).clamp(0, w - 1);
    final int y0 = (box[1] + radius).clamp(0, h - 1);
    final int x1 = (box[2] - radius + 1).clamp(x0 + 1, w);
    final int y1 = (box[3] - radius + 1).clamp(y0 + 1, h);
    final double boxW = (x1 - x0).toDouble();
    final double boxH = (y1 - y0).toDouble();
    if (boxW < 8 || boxH < 8) {
      return null;
    }

    int inside = 0;
    for (int y = y0; y < y1; y++) {
      final int rowOffset = y * w;
      for (int x = x0; x < x1; x++) {
        if (mask[rowOffset + x]) {
          inside++;
        }
      }
    }
    final double fill = inside / (boxW * boxH);
    final double areaFraction = (boxW * boxH) / total;
    final double aspect = boxH / boxW;

    if (fill < 0.35 || areaFraction < 0.06 || aspect < 0.35 || aspect > 4.5) {
      return null;
    }

    final double scaleX = decoded.width / w;
    final double scaleY = decoded.height / h;
    if (areaFraction > 0.97) {
      return _PaperAnalysis(region: null, fillsFrame: fill >= 0.4);
    }
    return _PaperAnalysis(
      region: ImageRegion(
        x0 * scaleX,
        y0 * scaleY,
        x1 * scaleX,
        y1 * scaleY,
      ),
      fillsFrame: false,
    );
  }

  /// White-paper detector: the brightest large rectangular region.
  _PaperAnalysis _brightSheet({
    required Uint8List lums,
    required int w,
    required int h,
    required int total,
    required img.Image decoded,
  }) {
    final List<int> histogram = List<int>.filled(256, 0);
    for (int i = 0; i < total; i++) {
      histogram[lums[i]]++;
    }

    // Paper is the brightest *large* area. Taking the highest grey level that
    // still has a meaningful population beats Otsu here: a receipt on a
    // keyboard has four tones (print, keys, key gaps, paper) and Otsu splits
    // between keys and key gaps, merging the paper with the background so the
    // sheet and the whole frame become one blob.
    final int paperLevel = _brightLevel(histogram, total);
    if (paperLevel < 90) {
      return const _PaperAnalysis(region: null, fillsFrame: false);
    }
    // Relative to the paper tone rather than a fixed offset, so a dimly lit or
    // unevenly shaded sheet still reads as bright.
    int threshold = math.max(1, (paperLevel * 0.70).round());
    // On a dark table under uneven light, splitting halfway between the paper
    // tone and background tone holds the shadowed end of the sheet together.
    final int background = _medianLevel(histogram, total);
    final int split = (paperLevel + background) ~/ 2;
    if (split < threshold) {
      threshold = math.max(1, split);
    }

    // Bright pixels are the paper candidates.
    final List<bool> bright = List<bool>.filled(total, false);
    int brightCount = 0;
    for (int i = 0; i < total; i++) {
      if (lums[i] > threshold) {
        bright[i] = true;
        brightCount++;
      }
    }
    if (brightCount == 0) {
      return const _PaperAnalysis(region: null, fillsFrame: false);
    }

    final List<int>? box = _largestComponentBox(bright, w, h);
    if (box == null) {
      return const _PaperAnalysis(region: null, fillsFrame: false);
    }
    final int bestMinX = box[0];
    final int bestMinY = box[1];
    final int bestMaxX = box[2];
    final int bestMaxY = box[3];
    final int bestCount = box[4];

    // A sheet must occupy a meaningful part of the frame.
    if (bestCount < total * 0.05) {
      return const _PaperAnalysis(region: null, fillsFrame: false);
    }

    final double boxW = (bestMaxX - bestMinX + 1).toDouble();
    final double boxH = (bestMaxY - bestMinY + 1).toDouble();
    if (boxW < 8 || boxH < 8) {
      return const _PaperAnalysis(region: null, fillsFrame: false);
    }

    // Paper is a solid rectangle, so the blob fills most of its own bounding
    // box. Scattered bright spots (highlights, reflections) do not, and neither
    // does the light background of a keyboard photo — the keys punch holes in
    // it, so it covers a large box but only a fraction of it.
    final double fill = bestCount / (boxW * boxH);
    if (fill < 0.55) {
      return const _PaperAnalysis(region: null, fillsFrame: false);
    }

    // A receipt is elongated, but a quarter-turned one is elongated the other
    // way. Anything squarer than 0.4 or longer than 4.5 is not a receipt.
    final double aspect = boxH / boxW;
    if (aspect < 0.4 || aspect > 4.5) {
      return const _PaperAnalysis(region: null, fillsFrame: false);
    }

    final double boxFraction = (boxW * boxH) / total;

    // Already fills the frame: cropping would gain nothing, but a solid bright
    // rectangle spanning the frame is still clearly paper.
    if (boxFraction > 0.97) {
      return _PaperAnalysis(region: null, fillsFrame: fill >= 0.6);
    }

    final double scaleX = decoded.width / w;
    final double scaleY = decoded.height / h;
    return _PaperAnalysis(
      region: ImageRegion(
        bestMinX * scaleX,
        bestMinY * scaleY,
        (bestMaxX + 1) * scaleX,
        (bestMaxY + 1) * scaleY,
      ),
      fillsFrame: false,
    );
  }

  /// Bucket for a hue in 30-degree steps (0..11).
  int _hueBin(int r, int g, int b) {
    final int mx = math.max(r, math.max(g, b));
    final int mn = math.min(r, math.min(g, b));
    final int delta = mx - mn;
    if (delta == 0) {
      return 0;
    }
    double hue;
    if (mx == r) {
      hue = 60.0 * (((g - b) / delta) % 6);
    } else if (mx == g) {
      hue = 60.0 * (((b - r) / delta) + 2);
    } else {
      hue = 60.0 * (((r - g) / delta) + 4);
    }
    if (hue < 0) {
      hue += 360;
    }
    return (hue / 30).floor().clamp(0, 11);
  }

  /// Grows [mask] by [radius] pixels along both axes (separable L∞ dilation).
  List<bool> _dilateMask(List<bool> mask, int w, int h, int radius) {
    final List<bool> horizontal = List<bool>.filled(w * h, false);
    for (int y = 0; y < h; y++) {
      final int offset = y * w;
      int last = -1000000;
      for (int x = 0; x < w; x++) {
        if (mask[offset + x]) {
          last = x;
        }
        if (x - last <= radius) {
          horizontal[offset + x] = true;
        }
      }
      last = 1000000;
      for (int x = w - 1; x >= 0; x--) {
        if (mask[offset + x]) {
          last = x;
        }
        if (last - x <= radius) {
          horizontal[offset + x] = true;
        }
      }
    }

    final List<bool> out = List<bool>.filled(w * h, false);
    for (int x = 0; x < w; x++) {
      int last = -1000000;
      for (int y = 0; y < h; y++) {
        if (horizontal[y * w + x]) {
          last = y;
        }
        if (y - last <= radius) {
          out[y * w + x] = true;
        }
      }
      last = 1000000;
      for (int y = h - 1; y >= 0; y--) {
        if (horizontal[y * w + x]) {
          last = y;
        }
        if (last - y <= radius) {
          out[y * w + x] = true;
        }
      }
    }
    return out;
  }

  /// Bounding box and pixel count of the largest 4-connected blob in [mask],
  /// returned as `[minX, minY, maxX, maxY, count]`.
  List<int>? _largestComponentBox(List<bool> mask, int w, int h) {
    final int total = w * h;
    final List<bool> visited = List<bool>.filled(total, false);
    final List<int> stack = <int>[];
    int bestCount = 0;
    int bestMinX = 0;
    int bestMinY = 0;
    int bestMaxX = 0;
    int bestMaxY = 0;

    for (int start = 0; start < total; start++) {
      if (!mask[start] || visited[start]) {
        continue;
      }
      visited[start] = true;
      stack.add(start);
      int count = 0;
      int minX = w;
      int minY = h;
      int maxX = -1;
      int maxY = -1;

      while (stack.isNotEmpty) {
        final int index = stack.removeLast();
        final int x = index % w;
        final int y = index ~/ w;
        count++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;

        if (x > 0) {
          final int n = index - 1;
          if (!visited[n] && mask[n]) {
            visited[n] = true;
            stack.add(n);
          }
        }
        if (x < w - 1) {
          final int n = index + 1;
          if (!visited[n] && mask[n]) {
            visited[n] = true;
            stack.add(n);
          }
        }
        if (y > 0) {
          final int n = index - w;
          if (!visited[n] && mask[n]) {
            visited[n] = true;
            stack.add(n);
          }
        }
        if (y < h - 1) {
          final int n = index + w;
          if (!visited[n] && mask[n]) {
            visited[n] = true;
            stack.add(n);
          }
        }
      }

      if (count > bestCount) {
        bestCount = count;
        bestMinX = minX;
        bestMinY = minY;
        bestMaxX = maxX;
        bestMaxY = maxY;
      }
    }

    if (bestCount == 0) {
      return null;
    }
    return <int>[bestMinX, bestMinY, bestMaxX, bestMaxY, bestCount];
  }

  /// Median RGB colour inside [region], sampled on a coarse grid.
  List<int> _medianColorInRegion(img.Image image, ImageRegion region) {
    final int left = region.left.floor().clamp(0, image.width - 1);
    final int top = region.top.floor().clamp(0, image.height - 1);
    final int right = region.right.ceil().clamp(left + 1, image.width);
    final int bottom = region.bottom.ceil().clamp(top + 1, image.height);
    final int stepX = math.max(1, (right - left) ~/ 64);
    final int stepY = math.max(1, (bottom - top) ~/ 64);
    final List<int> rs = <int>[];
    final List<int> gs = <int>[];
    final List<int> bs = <int>[];
    for (int y = top; y < bottom; y += stepY) {
      for (int x = left; x < right; x += stepX) {
        final img.Pixel p = image.getPixel(x, y);
        rs.add(p.r.toInt());
        gs.add(p.g.toInt());
        bs.add(p.b.toInt());
      }
    }
    if (rs.isEmpty) {
      return <int>[255, 255, 255];
    }
    int median(List<int> values) {
      values.sort();
      return values[values.length ~/ 2];
    }

    return <int>[median(rs), median(gs), median(bs)];
  }

  /// Most common quantized colour in [image], returned as an (r,g,b) triple.
  List<int> _modalColor(img.Image image) {
    final Map<int, int> bins = <int, int>{};
    final int stepX = math.max(1, image.width ~/ 160);
    final int stepY = math.max(1, image.height ~/ 160);
    for (int y = 0; y < image.height; y += stepY) {
      for (int x = 0; x < image.width; x += stepX) {
        final img.Pixel p = image.getPixel(x, y);
        final int key = ((p.r.toInt() >> 4) << 8) |
            ((p.g.toInt() >> 4) << 4) |
            (p.b.toInt() >> 4);
        bins[key] = (bins[key] ?? 0) + 1;
      }
    }
    int bestKey = 0;
    int bestCount = -1;
    bins.forEach((int key, int count) {
      if (count > bestCount) {
        bestCount = count;
        bestKey = key;
      }
    });
    return <int>[
      (((bestKey >> 8) & 0xF) << 4) + 8,
      (((bestKey >> 4) & 0xF) << 4) + 8,
      ((bestKey & 0xF) << 4) + 8,
    ];
  }

  /// The brightest grey level whose population is at least 4% of the image.
  ///
  /// A tiny highlight (a window reflection, a specular spot) is ignored, but
  /// the paper itself always covers far more than 4% of a receipt photo.
  /// Middle grey level of the image: the tone of the background, since the
  /// background covers most of a photo of a receipt.
  int _medianLevel(List<int> histogram, int total) {
    final int half = total ~/ 2;
    int seen = 0;
    for (int level = 0; level <= 255; level++) {
      seen += histogram[level];
      if (seen >= half) {
        return level;
      }
    }
    return 128;
  }

  int _brightLevel(List<int> histogram, int total) {
    final int minPopulation = math.max(1, (total * 0.04).round());
    // Accumulating from white downwards handles smooth real-phone histograms
    // where no single grey level (or narrow bin) reaches 4% of pixels, while
    // still ignoring tiny specular highlights.
    int cumulative = 0;
    for (int level = 255; level >= 0; level--) {
      cumulative += histogram[level];
      if (cumulative >= minPopulation) {
        return level;
      }
    }
    return -1;
  }

  /// Produces a high-contrast, grayscale copy of an already-prepared image.
  ///
  /// Used as a second OCR attempt when the first pass reads too little: thermal
  /// receipts fade unevenly, and a locally thresholded image often recovers the
  /// digits that the colour pass lost. This is a standard fallback in document
  /// OCR pipelines and is only paid for when the first attempt looks weak.
  Future<String> prepareBinarized({
    required String preparedPath,
    required String outputPath,
  }) async {
    final img.Image? raw = await _decode(preparedPath);
    if (raw == null) {
      return preparedPath;
    }
    // No median pass here. A 3x3 median treats every pixel of a 1 px stroke as
    // an outlier (its neighbours are paper-white) and replaces it with white,
    // erasing exactly the faint thin print this last-resort path exists to
    // recover. Speckle is instead removed *after* thresholding by
    // `_removeSmallDarkBlobs`, which judges a whole connected component and so
    // keeps a line while dropping an isolated dot.
    final img.Image decoded = raw;
    final int w = decoded.width;
    final int h = decoded.height;
    final int total = w * h;

    // Estimate the paper colour before thresholding. On ordinary white/neutral
    // receipts we threshold luminance directly (so specular highlights brighter
    // than median paper never turn black); on saturated coloured paper (blue,
    // red, yellow) we threshold Chebyshev colour distance from the paper tone
    // so dark ink still separates cleanly even when paper luminance is low.
    final _PaperAnalysis? analysis = _analyzeDecoded(decoded);
    final List<int> paperColor = analysis?.region != null
        ? _medianColorInRegion(decoded, analysis!.region!)
        : _modalColor(decoded);
    final int paperR = paperColor[0];
    final int paperG = paperColor[1];
    final int paperB = paperColor[2];
    final int paperChroma = math.max(paperR, math.max(paperG, paperB)) -
        math.min(paperR, math.min(paperG, paperB));
    final bool isColoredPaper = paperChroma >= 25;

    final Uint8List signal = Uint8List(total);
    if (isColoredPaper) {
      for (int y = 0; y < h; y++) {
        final int rowOffset = y * w;
        for (int x = 0; x < w; x++) {
          final img.Pixel p = decoded.getPixel(x, y);
          signal[rowOffset + x] = math.max(
            (p.r.toInt() - paperR).abs(),
            math.max(
              (p.g.toInt() - paperG).abs(),
              (p.b.toInt() - paperB).abs(),
            ),
          ).clamp(0, 255);
        }
      }
    } else {
      final img.Image gray = img.grayscale(img.Image.from(decoded));
      for (int y = 0; y < h; y++) {
        final int rowOffset = y * w;
        for (int x = 0; x < w; x++) {
          signal[rowOffset + x] = gray.getPixel(x, y).r.toInt().clamp(0, 255);
        }
      }
    }

    final img.Image binary = img.Image(
      width: w,
      height: h,
      numChannels: 3,
    );

    // Adaptive mean threshold over a sliding window keeps faint strokes while
    // removing the background gradient that confuses the recognizer.
    const int window = 31;

    // Integral image for O(1) window sums.
    final List<int> integral = List<int>.filled((w + 1) * (h + 1), 0);
    for (int y = 0; y < h; y++) {
      int rowSum = 0;
      final int rowOffset = y * w;
      for (int x = 0; x < w; x++) {
        rowSum += signal[rowOffset + x];
        integral[(y + 1) * (w + 1) + (x + 1)] =
            integral[y * (w + 1) + (x + 1)] + rowSum;
      }
    }

    int windowSum(int x0, int y0, int x1, int y1) {
      return integral[y1 * (w + 1) + x1] -
          integral[y0 * (w + 1) + x1] -
          integral[y1 * (w + 1) + x0] +
          integral[y0 * (w + 1) + x0];
    }

    for (int y = 0; y < h; y++) {
      final int rowOffset = y * w;
      for (int x = 0; x < w; x++) {
        final int x0 = math.max(0, x - window ~/ 2);
        final int y0 = math.max(0, y - window ~/ 2);
        final int x1 = math.min(w, x + window ~/ 2 + 1);
        final int y1 = math.min(h, y + window ~/ 2 + 1);
        final int count = (x1 - x0) * (y1 - y0);
        final double mean = windowSum(x0, y0, x1, y1) / count;
        // Neutral paper: ink is darker than local mean; coloured paper: ink
        // sits further from the paper colour than its surroundings.
        final int value = isColoredPaper
            ? (signal[rowOffset + x] > mean + 10 ? 0 : 255)
            : (signal[rowOffset + x] < mean - 8 ? 0 : 255);
        final img.Pixel p = binary.getPixel(x, y);
        p.r = value;
        p.g = value;
        p.b = value;
      }
    }

    // Binarisation turns faint paper texture and JPEG ringing into isolated
    // dark pixels. Closing refills pinholes the threshold punched inside real
    // strokes.
    //
    // The *opening* (erode then dilate) is skipped when component despeckle is
    // active: a 3x3 erosion deletes every stroke thinner than 3 px, which is
    // exactly the faint thin print this path is meant to recover. `_removeSmallDarkBlobs`
    // removes the same speckle by connected component, so it keeps a 1 px line
    // (long) and drops an isolated dot (small in both axes).
    if (config.morphology) {
      if (!config.despeckle) {
        _morphologicalOpenInPlace(binary);
      }
      _morphologicalCloseInPlace(binary);
    }

    // Background that survived binarisation — keyboard keys, a table edge,
    // a shadow — is connected to the frame border and far larger than any
    // glyph. Clearing it keeps the recognizer focused on the receipt.
    _clearBorderConnectedDark(binary);

    // Salt-and-pepper speckle that survived the threshold shows up as tiny
    // isolated dark blobs. Removing them is what keeps the output clean even
    // on coloured paper, where a single channel drift is enough to trip the
    // threshold. The test is a small *bounding box*, not just area: a glyph
    // stroke can also be a few pixels, but it is tall or wide, so it is kept.
    if (config.despeckle) {
      _removeSmallDarkBlobs(binary);
    }

    final File out = File(outputPath);
    out.parent.createSync(recursive: true);
    await out.writeAsBytes(img.encodeJpg(binary, quality: 92));
    return outputPath;
  }

  /// Removes isolated speckle from a binarised image.
  ///
  /// A component is treated as salt when it is small in *both* dimensions
  /// (`maxBox <= 6`, `area <= 24`): JPEG-smeared salt forms small roundish
  /// clusters while real glyph strokes are either larger or long and thin, so
  /// this criterion deletes the speckle without eating text — which a pure
  /// area threshold does.
  void _removeSmallDarkBlobs(img.Image binary) {
    final int w = binary.width;
    final int h = binary.height;
    if (w < 3 || h < 3) {
      return;
    }
    const int maxBox = 6;
    const int maxArea = 24;
    final int total = w * h;
    final List<bool> visited = List<bool>.filled(total, false);
    final List<int> stack = <int>[];
    final List<int> component = <int>[];

    for (int start = 0; start < total; start++) {
      if (visited[start] || binary.getPixel(start % w, start ~/ w).r > 127) {
        continue;
      }
      component.clear();
      stack.clear();
      visited[start] = true;
      stack.add(start);
      int minX = w;
      int minY = h;
      int maxX = -1;
      int maxY = -1;

      while (stack.isNotEmpty) {
        final int current = stack.removeLast();
        component.add(current);
        final int cx = current % w;
        final int cy = current ~/ w;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        void visit(int nx, int ny) {
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
            return;
          }
          final int n = ny * w + nx;
          if (visited[n] || binary.getPixel(nx, ny).r > 127) {
            return;
          }
          visited[n] = true;
          stack.add(n);
        }

        visit(cx - 1, cy);
        visit(cx + 1, cy);
        visit(cx, cy - 1);
        visit(cx, cy + 1);
      }

      final int boxW = maxX - minX + 1;
      final int boxH = maxY - minY + 1;
      final bool isSpeck =
          component.length <= maxArea && boxW <= maxBox && boxH <= maxBox;
      if (!isSpeck) {
        continue; // glyph stroke, keep it
      }
      for (final int pixel in component) {
        final img.Pixel p = binary.getPixel(pixel % w, pixel ~/ w);
        p.r = 255;
        p.g = 255;
        p.b = 255;
      }
    }
  }

  /// Flood-fills dark pixels that touch the frame border to white.
  ///
  /// Printed text always sits inside the paper margin, so a dark blob connected
  /// to the edge of the image is almost always background: a keyboard, a table
  /// edge, a shadow. On a photo taken above a keyboard this is what stops the
  /// keys from being binarised into solid black slabs the recognizer reads as
  /// text.
  ///
  /// Only blobs covering at least [minAreaFraction] of the image are cleared.
  /// A stray letter that happens to touch the border is tiny and is left alone,
  /// while a keyboard or a table edge is always large.
  void _clearBorderConnectedDark(
    img.Image binary, {
    double minAreaFraction = 0.03,
  }) {
    final int w = binary.width;
    final int h = binary.height;
    if (w < 3 || h < 3) {
      return;
    }
    final int total = w * h;
    final int minArea = math.max(1, (total * minAreaFraction).round());

    final List<bool> visited = List<bool>.filled(total, false);
    final List<int> stack = <int>[];
    final List<int> component = <int>[];

    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final bool onBorder = x == 0 || y == 0 || x == w - 1 || y == h - 1;
        if (!onBorder) {
          continue;
        }
        final int index = y * w + x;
        if (visited[index] || binary.getPixel(x, y).r > 127) {
          continue;
        }

        // Collect this border-connected dark blob.
        component.clear();
        stack.clear();
        visited[index] = true;
        stack.add(index);

        while (stack.isNotEmpty) {
          final int current = stack.removeLast();
          component.add(current);
          final int cx = current % w;
          final int cy = current ~/ w;

          void visit(int nx, int ny) {
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
              return;
            }
            final int n = ny * w + nx;
            if (visited[n] || binary.getPixel(nx, ny).r > 127) {
              return;
            }
            visited[n] = true;
            stack.add(n);
          }

          visit(cx - 1, cy);
          visit(cx + 1, cy);
          visit(cx, cy - 1);
          visit(cx, cy + 1);
        }

        // Small blobs are print that happens to reach the edge — keep them.
        if (component.length < minArea) {
          continue;
        }
        for (final int pixel in component) {
          final img.Pixel p = binary.getPixel(pixel % w, pixel ~/ w);
          p.r = 255;
          p.g = 255;
          p.b = 255;
        }
      }
    }
  }

  /// Applies unsharp mask sharpening to an already-prepared image and writes
  /// the result to [outputPath].
  ///
  /// Used when blur is detected: a Gaussian-blurred copy is subtracted from the
  /// original (the classic unsharp mask formula) to accentuate edges and make
  /// faint strokes more distinct for the recognizer.
  ///
  ///   sharpened = original + amount × (original − blurred)
  ///
  /// The amount is capped so that noise in blank-paper regions is not amplified
  /// into false strokes, which would confuse ML Kit's line detector.
  Future<String> prepareSharpened({
    required String preparedPath,
    required String outputPath,
    double amount = 1.2,
  }) async {
    final img.Image? decoded = await _decode(preparedPath);
    if (decoded == null) {
      return preparedPath;
    }

    // Blur radius chosen so individual character strokes stay intact but
    // low-frequency haze (camera motion blur, defocus) is captured. The copy is
    // explicit because `gaussianBlur` filters in place.
    final img.Image blurred =
        img.gaussianBlur(img.Image.from(decoded), radius: 2);

    final img.Image sharpened = img.Image(
      width: decoded.width,
      height: decoded.height,
      numChannels: decoded.numChannels,
    );

    for (int y = 0; y < decoded.height; y++) {
      for (int x = 0; x < decoded.width; x++) {
        final img.Pixel orig = decoded.getPixel(x, y);
        final img.Pixel blur = blurred.getPixel(x, y);
        final img.Pixel dst = sharpened.getPixel(x, y);

        dst.r = (orig.r + amount * (orig.r - blur.r)).clamp(0, 255).round();
        dst.g = (orig.g + amount * (orig.g - blur.g)).clamp(0, 255).round();
        dst.b = (orig.b + amount * (orig.b - blur.b)).clamp(0, 255).round();
      }
    }

    final File out = File(outputPath);
    out.parent.createSync(recursive: true);
    await out.writeAsBytes(img.encodeJpg(sharpened, quality: 92));
    return outputPath;
  }

  /// Corrects perspective distortion caused by photographing a receipt at an
  /// angle (i.e. not straight-on from above).
  ///
  /// Two paths, in order:
  ///
  /// 1. **True homography** — the four corners of the paper region are
  ///    detected, validated, and mapped onto a rectangle. This is the only path
  ///    that removes keystone distortion, where the far edge of the receipt
  ///    photographs narrower than the near edge.
  /// 2. **Bounding-box crop-resize** — the fallback. It corrects nothing but
  ///    scale and translation, so it is used only when corner detection fails
  ///    or the region is already rectangular (no keystone to fix).
  ///
  /// When the content already fills the frame, or the aspect ratio does not
  /// match a receipt, the source image is returned unchanged so the caller can
  /// fall back gracefully.
  Future<String> preparePerspectiveCorrected({
    required String preparedPath,
    required String outputPath,
  }) async {
    final img.Image? decoded = await _decode(preparedPath);
    if (decoded == null) {
      return preparedPath;
    }

    if (config.homography) {
      final ImageQuad? quad = _detectPaperQuad(decoded);
      if (quad != null && _quadLooksLikeReceipt(quad)) {
        final img.Image? warped = _warpQuad(decoded, quad);
        if (warped != null) {
          final File out = File(outputPath);
          out.parent.createSync(recursive: true);
          await out.writeAsBytes(img.encodeJpg(warped, quality: 92));
          return outputPath;
        }
      }
    }

    // Prefer the paper rectangle: it is the correct signal on photos where the
    // receipt sits on a dark surface such as a keyboard. Fall back to ink bounds
    // for tightly framed captures where the paper fills the frame.
    ImageRegion? region = await detectPaperBounds(preparedPath);
    region ??= await detectInkBounds(preparedPath);
    if (region == null) {
      return preparedPath;
    }

    final double frameArea = decoded.width * decoded.height.toDouble();
    final double regionArea = region.width * region.height;

    // Only apply when the content is clearly inset from the frame edges —
    // otherwise the distortion is negligible and any warp would only add blur.
    if (regionArea / frameArea > 0.85) {
      return preparedPath;
    }

    // Reject regions that do not look like a receipt (must be at least as tall
    // as wide, but not absurdly so — avoids locking onto a stray dark line).
    final double aspect = region.height / region.width;
    if (aspect < 0.8 || aspect > 6.0) {
      return preparedPath;
    }

    // Source quadrilateral — the four corners of the detected region.
    // We treat the detected bounding box as the best available approximation
    // of the receipt corners (true corner detection would require OpenCV).
    final double sl = region.left;
    final double st = region.top;

    // Destination rectangle keeps the same aspect ratio, capped at the
    // prepared-image resolution so we never upscale beyond what was captured.
    final int dstW = math.min(region.width.round(), decoded.width);
    final int dstH = math.min(region.height.round(), decoded.height);

    final img.Image warped = img.Image(
      width: dstW,
      height: dstH,
      numChannels: decoded.numChannels,
    );
    // Fill with white so any unmapped corners look like blank paper.
    img.fill(warped, color: img.ColorRgb8(255, 255, 255));

    // Bilinear sample from the source quadrilateral to the destination grid.
    // For a pure axis-aligned bounding box the mapping is just a crop-resize,
    // which is what we implement here.  A true perspective warp (homography)
    // would additionally correct keystone distortion but requires knowing the
    // actual four skewed corners, not just the axis-aligned bounding box.
    final double scaleX = region.width / dstW;
    final double scaleY = region.height / dstH;

    for (int dy = 0; dy < dstH; dy++) {
      for (int dx = 0; dx < dstW; dx++) {
        final double sx = sl + dx * scaleX;
        final double sy = st + dy * scaleY;

        // Bilinear interpolation from the source image.
        final int x0 = sx.floor().clamp(0, decoded.width - 1);
        final int y0 = sy.floor().clamp(0, decoded.height - 1);
        final int x1 = (x0 + 1).clamp(0, decoded.width - 1);
        final int y1 = (y0 + 1).clamp(0, decoded.height - 1);
        final double fx = sx - x0;
        final double fy = sy - y0;

        final img.Pixel p00 = decoded.getPixel(x0, y0);
        final img.Pixel p10 = decoded.getPixel(x1, y0);
        final img.Pixel p01 = decoded.getPixel(x0, y1);
        final img.Pixel p11 = decoded.getPixel(x1, y1);

        double lerp(double a, double b, double t) => a + (b - a) * t;

        final img.Pixel dst = warped.getPixel(dx, dy);
        dst.r = lerp(lerp(p00.r.toDouble(), p10.r.toDouble(), fx),
                lerp(p01.r.toDouble(), p11.r.toDouble(), fx), fy)
            .clamp(0, 255)
            .round();
        dst.g = lerp(lerp(p00.g.toDouble(), p10.g.toDouble(), fx),
                lerp(p01.g.toDouble(), p11.g.toDouble(), fx), fy)
            .clamp(0, 255)
            .round();
        dst.b = lerp(lerp(p00.b.toDouble(), p10.b.toDouble(), fx),
                lerp(p01.b.toDouble(), p11.b.toDouble(), fx), fy)
            .clamp(0, 255)
            .round();
      }
    }

    final File out = File(outputPath);
    out.parent.createSync(recursive: true);
    await out.writeAsBytes(img.encodeJpg(warped, quality: 92));
    return outputPath;
  }

  /// Ukur kualitas citra **tanpa mengubahnya**.
  ///
  /// Dipakai mesin OCR yang melakukan praprosesnya sendiri (seperti
  /// `ClassicalOcrEngine` PCVK): laporan kualitas tetap dibutuhkan UI, tetapi
  /// citra tidak boleh dirotasi, di-unsharp, atau di-JPEG ulang.
  Future<ImageQualityReport> analyze({required String sourcePath}) async {
    final img.Image? decoded = await _decode(sourcePath);
    if (decoded == null) {
      throw ImageQualityException('Gambar tidak dapat dibaca.');
    }
    final img.Image working = img.bakeOrientation(decoded);
    final double brightness = _meanLuminance(working);
    final double blurScore = _laplacianVariance(working);
    final int angle = _estimateSkewDegrees(working);
    return ImageQualityReport(
      brightness: brightness,
      blurScore: blurScore,
      rotationDegrees: angle,
      width: working.width,
      height: working.height,
      preparedPath: sourcePath,
      lowLight: brightness < kLowLightThreshold,
      blurry: blurScore < kBlurThreshold,
      rotated: angle.abs() >= 1,
    );
  }

  /// Analyzes [sourcePath] and writes a normalized copy for OCR to
  /// [outputPath].
  ///
  /// - Downscales very large photos (speed + memory).
  /// - Estimates the text skew angle and rotates the image upright.
  /// - Measures brightness and sharpness to flag low-light/blur.
  /// - Applies contrast/brightness equalisation when the capture is dark.
  Future<ImageQualityReport> prepare({
    required String sourcePath,
    required String outputPath,
  }) async {
    final img.Image? decoded = await _decode(sourcePath);
    if (decoded == null) {
      // Let the OCR engine surface the real error; nothing to preprocess.
      throw ImageQualityException('Gambar tidak dapat dibaca.');
    }

    img.Image working = img.bakeOrientation(decoded);

    // Skew is estimated on a downscaled copy, so this stays cheap even for a
    // full-resolution gallery photo.
    final double brightness = _meanLuminance(working);
    final double blurScore = _laplacianVariance(working);

    final int angle = _estimateSkewDegrees(working);
    final bool rotated = angle.abs() >= 1;
    if (rotated) {
      // `copyRotate` leaves the exposed corners unfilled, which on an image
      // without an alpha channel means solid black. Those corners would later
      // be mistaken for ink and also confuse the recognizer, so the fill colour
      // is set explicitly.
      working.backgroundColor = img.ColorRgb8(255, 255, 255);
      working = img.copyRotate(
        working,
        angle: -angle.toDouble(),
        interpolation: img.Interpolation.linear,
      );
    }

    // Size limits are applied *after* rotation: rotating expands the bounding
    // box, so resizing first would let the result exceed the cap again.
    if (math.max(working.width, working.height) > _maxDimension) {
      working = working.width >= working.height
          ? img.copyResize(working, width: _maxDimension)
          : img.copyResize(working, height: _maxDimension);
    }

    // Gallery photos are often taken from further away than the in-app camera
    // framing, leaving the receipt small in the frame. Upscaling the short edge
    // restores the pixels-per-character the recognizer needs.
    final int shortEdge = math.min(working.width, working.height);
    if (shortEdge < _minShortEdge && shortEdge > 0) {
      final double factor = _minShortEdge / shortEdge;
      working = img.copyResize(
        working,
        width: (working.width * factor).round(),
        height: (working.height * factor).round(),
        interpolation: img.Interpolation.cubic,
      );
    }

    final bool lowLight = brightness < kLowLightThreshold;

    // Geometry detection (paper bounds, receipt corners) needs the *original*
    // luminance: shadow removal deliberately flattens the paper/background
    // contrast those detectors depend on, and CLAHE rewrites tone per tile.
    // When a photometric stage is about to run, keep a copy that still has the
    // original tones. Dimensions are identical to [preparedPath], so a region
    // found here maps 1:1 onto the enhanced image.
    String? geometryPath;
    final bool photometric = config.shadowRemoval ||
        config.denoise ||
        config.localContrast != LocalContrastMode.none;
    if (photometric) {
      geometryPath = _geometryPathFor(outputPath);
      final File geometry = File(geometryPath);
      geometry.parent.createSync(recursive: true);
      await geometry.writeAsBytes(img.encodeJpg(working, quality: 92));
    }

    if (lowLight) {
      working = _normalizeBrightness(working, brightness);
    }

    // Stage order matters and is deliberate:
    //   1. gamma           — restore the overall exposure first
    //   2. shadow removal  — flatten the light gradient it amplifies noise in
    //   3. median denoise  — remove that amplified noise *before* sharpening
    //   4. local contrast  — stretch what is left, now that noise is gone
    //   5. unsharp mask    — sharpen last, so it cannot amplify noise
    // The previous order sharpened first and contrasted last, which is what the
    // revision fixed.
    bool shadowRemoved = false;
    if (config.shadowRemoval) {
      final List<int> illumination = _illuminationMap(
        // Copy before converting: `grayscale` filters in place.
        img.grayscale(img.Image.from(working)),
        math.max(12, (math.min(working.width, working.height) / 24).round()),
      );
      if (_spread(illumination) >= kShadowSpreadThreshold) {
        working = _removeShadow(working, illumination);
        shadowRemoved = true;
      }
    }

    final double noiseScore = _estimateNoise(working);
    bool denoised = false;
    if (config.denoise && noiseScore >= kNoiseThreshold) {
      working = _medianFilter3x3(working);
      denoised = true;
    }

    final bool blurry = blurScore < kBlurThreshold;
    if (config.localContrast == LocalContrastMode.clahe) {
      _applyClahe(working);
    } else if (config.localContrast == LocalContrastMode.tiles) {
      _boostContrastInPlace(working);
    }

    if (blurry) {
      working = _applyUnsharpMask(working);
    }

    final img.Image finalImage = rotated ||
            lowLight ||
            blurry ||
            shadowRemoved ||
            denoised ||
            config.localContrast != LocalContrastMode.none
        ? working
        : img.Image.from(working);

    final File out = File(outputPath);
    out.parent.createSync(recursive: true);
    await out.writeAsBytes(img.encodeJpg(finalImage, quality: 92));

    return ImageQualityReport(
      brightness: brightness,
      blurScore: blurScore,
      rotationDegrees: angle,
      width: finalImage.width,
      height: finalImage.height,
      preparedPath: outputPath,
      lowLight: lowLight,
      blurry: blurry,
      rotated: rotated,
      noiseScore: noiseScore,
      denoised: denoised,
      shadowRemoved: shadowRemoved,
      localContrast: config.localContrast,
      geometryPath: geometryPath,
    );
  }

  /// Path of the geometry-preserving copy written next to [outputPath].
  static String _geometryPathFor(String outputPath) {
    final int dot = outputPath.lastIndexOf('.');
    if (dot <= 0) {
      return '${outputPath}_geometry.jpg';
    }
    return '${outputPath.substring(0, dot)}_geometry.jpg';
  }

  // ---------------------------------------------------------------------------
  // Denoise
  // ---------------------------------------------------------------------------

  /// Estimates high-frequency noise sigma from the residual between the image
  /// and a radius-1 Gaussian.
  ///
  /// The median absolute residual is used instead of the standard deviation
  /// because character strokes are large outliers: on a clean scan they occupy
  /// a minority of pixels and would otherwise dominate a mean-based estimate.
  /// The median is taken from a 256-bin histogram so no multi-megapixel list of
  /// doubles has to be allocated or sorted. Large images are sampled on a grid;
  /// the distribution is the same, only the sample count changes.
  double _estimateNoise(img.Image image) {
    // Both `grayscale` and `gaussianBlur` filter in place in package:image, so
    // each needs a copy. Without them the residual would compare the image
    // with itself and always read zero.
    final img.Image gray = img.grayscale(img.Image.from(image));
    final img.Image blurred = img.gaussianBlur(img.Image.from(gray), radius: 1);
    final int step =
        math.max(1, (math.max(gray.width, gray.height) / 1500).ceil());

    final List<int> histogram = List<int>.filled(256, 0);
    int count = 0;
    for (int y = 1; y < gray.height - 1; y += step) {
      for (int x = 1; x < gray.width - 1; x += step) {
        final int residual =
            (gray.getPixel(x, y).r - blurred.getPixel(x, y).r).abs().round();
        histogram[residual.clamp(0, 255)]++;
        count++;
      }
    }
    if (count == 0) {
      return 0;
    }
    final int target = count ~/ 2;
    int seen = 0;
    for (int i = 0; i < 256; i++) {
      seen += histogram[i];
      if (seen >= target) {
        // 1.4826 * MAD is a robust sigma estimate for a normal distribution.
        return i * 1.4826;
      }
    }
    return 255 * 1.4826;
  }

  /// Median of nine values, sorted in place by insertion sort.
  ///
  /// A fixed-size insertion sort beats any generic sort here: it allocates
  /// nothing and nine elements need at most 36 comparisons.
  static int _median9(List<int> values) {
    for (int i = 1; i < 9; i++) {
      final int key = values[i];
      int j = i - 1;
      while (j >= 0 && values[j] > key) {
        values[j + 1] = values[j];
        j--;
      }
      values[j + 1] = key;
    }
    return values[4];
  }

  /// 3x3 median filter per channel.
  ///
  /// Runs before the unsharp mask so sharpening cannot amplify salt-and-pepper
  /// noise into false strokes. Only called when [_estimateNoise] reports a
  /// noisy capture, because a full-image median is expensive in pure Dart.
  img.Image _medianFilter3x3(img.Image image) {
    final int w = image.width;
    final int h = image.height;
    if (w < 3 || h < 3) {
      return image;
    }
    final img.Image out = img.Image(
      width: w,
      height: h,
      numChannels: image.numChannels,
    );
    final List<int> red = List<int>.filled(9, 0);
    final List<int> green = List<int>.filled(9, 0);
    final List<int> blue = List<int>.filled(9, 0);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        int n = 0;
        for (int dy = -1; dy <= 1; dy++) {
          final int sy = (y + dy).clamp(0, h - 1);
          for (int dx = -1; dx <= 1; dx++) {
            final int sx = (x + dx).clamp(0, w - 1);
            final img.Pixel p = image.getPixel(sx, sy);
            red[n] = p.r.toInt();
            green[n] = p.g.toInt();
            blue[n] = p.b.toInt();
            n++;
          }
        }
        final img.Pixel dst = out.getPixel(x, y);
        dst.r = _median9(red);
        dst.g = _median9(green);
        dst.b = _median9(blue);
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Illumination
  // ---------------------------------------------------------------------------

  /// Box-blurred luminance used as the illumination estimate.
  ///
  /// A Gaussian with the radius this stage needs would cost far more than the
  /// rest of the pipeline; an integral-image box blur is O(1) per pixel, and
  /// for a slowly varying light gradient the difference is irrelevant.
  List<int> _illuminationMap(img.Image gray, int radius) {
    final int w = gray.width;
    final int h = gray.height;
    final List<int> integral = List<int>.filled((w + 1) * (h + 1), 0);
    for (int y = 0; y < h; y++) {
      int rowSum = 0;
      for (int x = 0; x < w; x++) {
        rowSum += gray.getPixel(x, y).r.toInt();
        integral[(y + 1) * (w + 1) + (x + 1)] =
            integral[y * (w + 1) + (x + 1)] + rowSum;
      }
    }
    final List<int> out = List<int>.filled(w * h, 0);
    for (int y = 0; y < h; y++) {
      final int y0 = math.max(0, y - radius);
      final int y1 = math.min(h, y + radius + 1);
      for (int x = 0; x < w; x++) {
        final int x0 = math.max(0, x - radius);
        final int x1 = math.min(w, x + radius + 1);
        final int count = (x1 - x0) * (y1 - y0);
        final int sum = integral[y1 * (w + 1) + x1] -
            integral[y0 * (w + 1) + x1] -
            integral[y1 * (w + 1) + x0] +
            integral[y0 * (w + 1) + x0];
        out[y * w + x] = sum ~/ count;
      }
    }
    return out;
  }

  /// p95 - p5 spread of a luminance population, using a 256-bin histogram so
  /// no large list has to be sorted.
  double _spread(List<int> values) {
    if (values.isEmpty) {
      return 0;
    }
    final List<int> histogram = List<int>.filled(256, 0);
    for (final int value in values) {
      histogram[value.clamp(0, 255)]++;
    }
    int percentile(double p) {
      final int target = (values.length * p).round().clamp(1, values.length);
      int seen = 0;
      for (int i = 0; i < 256; i++) {
        seen += histogram[i];
        if (seen >= target) {
          return i;
        }
      }
      return 255;
    }

    return (percentile(0.95) - percentile(0.05)).toDouble();
  }

  /// Flattens uneven illumination by dividing out a blurred copy.
  ///
  /// A receipt under a desk lamp has a bright half and a shadowed half. Every
  /// later stage assumes paper is uniformly bright, so the shadow half is lost.
  /// Dividing each pixel by the local illumination restores a flat background
  /// while keeping the ink. The gain is clamped so a deep shadow cannot blow up
  /// noise into visible grain.
  img.Image _removeShadow(img.Image image, List<int> illumination) {
    final int w = image.width;
    final int h = image.height;
    if (illumination.length != w * h) {
      return image;
    }
    double sum = 0;
    for (final int value in illumination) {
      sum += value;
    }
    final double target = sum / illumination.length;
    if (target <= 1) {
      return image;
    }
    final img.Image out = img.Image(
      width: w,
      height: h,
      numChannels: image.numChannels,
    );
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final double level =
            illumination[y * w + x].clamp(8, 255).toDouble();
        final double gain = (target / level).clamp(0.6, 2.4);
        final img.Pixel src = image.getPixel(x, y);
        final img.Pixel dst = out.getPixel(x, y);
        dst.r = (src.r * gain).clamp(0, 255).round();
        dst.g = (src.g * gain).clamp(0, 255).round();
        dst.b = (src.b * gain).clamp(0, 255).round();
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Local contrast
  // ---------------------------------------------------------------------------

  /// Contrast-limited adaptive histogram equalisation, applied in place.
  ///
  /// Replaces the earlier mean/std tile stretch. The difference that matters is
  /// the clip limit: a tile that is mostly blank paper has a very peaked
  /// histogram, and equalising it amplifies sensor noise into visible grain.
  /// Clipping the histogram and redistributing the excess keeps flat tiles flat
  /// while still stretching tiles that contain faded print.
  void _applyClahe(
    img.Image image, {
    int tilesX = 8,
    int tilesY = 8,
    double clipFactor = 2.5,
  }) {
    final int w = image.width;
    final int h = image.height;
    if (w < tilesX * 4 || h < tilesY * 4) {
      return;
    }
    final int tileW = (w / tilesX).ceil();
    final int tileH = (h / tilesY).ceil();

    final List<Uint8List> luts = List<Uint8List>.generate(
      tilesX * tilesY,
      (_) => Uint8List(256),
    );
    final List<int> histogram = List<int>.filled(256, 0);

    for (int ty = 0; ty < tilesY; ty++) {
      for (int tx = 0; tx < tilesX; tx++) {
        histogram.fillRange(0, 256, 0);
        final int x0 = tx * tileW;
        final int y0 = ty * tileH;
        final int x1 = math.min(x0 + tileW, w);
        final int y1 = math.min(y0 + tileH, h);
        int count = 0;
        for (int y = y0; y < y1; y++) {
          for (int x = x0; x < x1; x++) {
            final img.Pixel p = image.getPixel(x, y);
            final int luma = img
                .getLuminanceRgb(p.r.toDouble(), p.g.toDouble(), p.b.toDouble())
                .round()
                .clamp(0, 255);
            histogram[luma]++;
            count++;
          }
        }
        if (count == 0) {
          continue;
        }

        final int clipLimit = math.max(1, (clipFactor * count / 256).round());
        int excess = 0;
        for (int i = 0; i < 256; i++) {
          if (histogram[i] > clipLimit) {
            excess += histogram[i] - clipLimit;
            histogram[i] = clipLimit;
          }
        }
        final int share = excess ~/ 256;
        int remainder = excess - share * 256;
        for (int i = 0; i < 256; i++) {
          histogram[i] += share;
          if (remainder > 0) {
            histogram[i] += 1;
            remainder--;
          }
        }

        int cumulative = 0;
        final Uint8List lut = luts[ty * tilesX + tx];
        for (int i = 0; i < 256; i++) {
          cumulative += histogram[i];
          lut[i] = ((cumulative / count) * 255).round().clamp(0, 255);
        }
      }
    }

    // Apply with bilinear interpolation between neighbouring tile LUTs so no
    // tile seams appear.
    for (int y = 0; y < h; y++) {
      final double gy = (y / tileH) - 0.5;
      final int ty0 = gy.floor().clamp(0, tilesY - 1);
      final int ty1 = (ty0 + 1).clamp(0, tilesY - 1);
      final double fy = (gy - ty0).clamp(0.0, 1.0);
      for (int x = 0; x < w; x++) {
        final double gx = (x / tileW) - 0.5;
        final int tx0 = gx.floor().clamp(0, tilesX - 1);
        final int tx1 = (tx0 + 1).clamp(0, tilesX - 1);
        final double fx = (gx - tx0).clamp(0.0, 1.0);

        final img.Pixel p = image.getPixel(x, y);
        final int luma = img
            .getLuminanceRgb(p.r.toDouble(), p.g.toDouble(), p.b.toDouble())
            .round()
            .clamp(0, 255);

        final double target = _bilerp(
          luts[ty0 * tilesX + tx0][luma].toDouble(),
          luts[ty0 * tilesX + tx1][luma].toDouble(),
          luts[ty1 * tilesX + tx0][luma].toDouble(),
          luts[ty1 * tilesX + tx1][luma].toDouble(),
          fx,
          fy,
        );
        final double gain = (target / math.max(1, luma)).clamp(0.5, 2.5);
        p.r = (p.r * gain).clamp(0, 255).round();
        p.g = (p.g * gain).clamp(0, 255).round();
        p.b = (p.b * gain).clamp(0, 255).round();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Morphology (binarised variant only)
  // ---------------------------------------------------------------------------

  /// Opening on the ink set: removes speckle smaller than the 3x3 element.
  void _morphologicalOpenInPlace(img.Image image) {
    _erodeInPlace(image);
    _dilateInPlace(image);
  }

  /// Closing on the ink set: fills pinholes inside strokes.
  void _morphologicalCloseInPlace(img.Image image) {
    _dilateInPlace(image);
    _erodeInPlace(image);
  }

  void _erodeInPlace(img.Image image) {
    final int w = image.width;
    final int h = image.height;
    if (w < 3 || h < 3) {
      return;
    }
    final Uint8List dark = Uint8List(w * h);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        dark[y * w + x] = image.getPixel(x, y).r < 128 ? 1 : 0;
      }
    }
    final Uint8List next = Uint8List(w * h);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        int keep = 1;
        for (int dy = -1; dy <= 1 && keep == 1; dy++) {
          final int ny = y + dy;
          if (ny < 0 || ny >= h) {
            keep = 0;
            break;
          }
          for (int dx = -1; dx <= 1; dx++) {
            final int nx = x + dx;
            if (nx < 0 || nx >= w || dark[ny * w + nx] == 0) {
              keep = 0;
              break;
            }
          }
        }
        next[y * w + x] = keep;
      }
    }
    _writeBinary(image, next);
  }

  void _dilateInPlace(img.Image image) {
    final int w = image.width;
    final int h = image.height;
    if (w < 3 || h < 3) {
      return;
    }
    final Uint8List dark = Uint8List(w * h);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        dark[y * w + x] = image.getPixel(x, y).r < 128 ? 1 : 0;
      }
    }
    final Uint8List next = Uint8List(w * h);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        int hit = 0;
        for (int dy = -1; dy <= 1 && hit == 0; dy++) {
          final int ny = y + dy;
          if (ny < 0 || ny >= h) {
            continue;
          }
          for (int dx = -1; dx <= 1; dx++) {
            final int nx = x + dx;
            if (nx < 0 || nx >= w) {
              continue;
            }
            if (dark[ny * w + nx] == 1) {
              hit = 1;
              break;
            }
          }
        }
        next[y * w + x] = hit;
      }
    }
    _writeBinary(image, next);
  }

  void _writeBinary(img.Image image, Uint8List mask) {
    final int w = image.width;
    final int h = image.height;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final int value = mask[y * w + x] == 1 ? 0 : 255;
        final img.Pixel p = image.getPixel(x, y);
        p.r = value;
        p.g = value;
        p.b = value;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Perspective
  // ---------------------------------------------------------------------------

  /// Finds the four corners of the bright paper region.
  ///
  /// The paper mask is split into four quadrants around its centroid and the
  /// farthest mask pixel in each quadrant becomes a corner candidate. This is
  /// far cheaper than contour tracing plus polygon approximation, and it is
  /// enough for a convex sheet of paper — the only case a homography can model
  /// anyway. Callers must still validate the result.
  ImageQuad? _detectPaperQuad(img.Image image) {
    final img.Image gray = img.grayscale(
      image.width > 600 ? img.copyResize(image, width: 600) : image,
    );
    final int w = gray.width;
    final int h = gray.height;
    if (w < 16 || h < 16) {
      return null;
    }

    final List<int> histogram = List<int>.filled(256, 0);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        histogram[gray.getPixel(x, y).r.toInt().clamp(0, 255)]++;
      }
    }
    final int total = w * h;
    final int paperLevel = _brightLevel(histogram, total);
    final int threshold = math.max(1, paperLevel - 30);

    int count = 0;
    double cx = 0;
    double cy = 0;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        if (gray.getPixel(x, y).r > threshold) {
          count++;
          cx += x;
          cy += y;
        }
      }
    }
    if (count < total * 0.08) {
      return null;
    }
    cx /= count;
    cy /= count;

    final List<double> bestDistance = List<double>.filled(4, -1);
    final List<ImagePoint> bestPoint = <ImagePoint>[
      const ImagePoint(0, 0),
      const ImagePoint(0, 0),
      const ImagePoint(0, 0),
      const ImagePoint(0, 0),
    ];
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        if (gray.getPixel(x, y).r <= threshold) {
          continue;
        }
        // 0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right.
        final int quadrant = (x < cx ? 0 : 1) + (y < cy ? 0 : 2);
        final double dx = x - cx;
        final double dy = y - cy;
        final double distance = dx * dx + dy * dy;
        if (distance > bestDistance[quadrant]) {
          bestDistance[quadrant] = distance;
          bestPoint[quadrant] = ImagePoint(x.toDouble(), y.toDouble());
        }
      }
    }
    for (final double distance in bestDistance) {
      if (distance < 0) {
        return null;
      }
    }

    final double scaleX = image.width / w;
    final double scaleY = image.height / h;
    ImagePoint scaled(ImagePoint p) => ImagePoint(p.x * scaleX, p.y * scaleY);

    return ImageQuad(
      scaled(bestPoint[0]),
      scaled(bestPoint[1]),
      scaled(bestPoint[3]),
      scaled(bestPoint[2]),
    );
  }

  /// Rejects quads that are not a plausible receipt, so a bad detection falls
  /// back to the plain crop instead of producing a worse warp.
  bool _quadLooksLikeReceipt(ImageQuad quad) {
    final List<ImagePoint> points = quad.points;
    double winding = 0;
    for (int i = 0; i < 4; i++) {
      final ImagePoint a = points[i];
      final ImagePoint b = points[(i + 1) % 4];
      final ImagePoint c = points[(i + 2) % 4];
      final double cross =
          (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
      if (cross.abs() < 1e-6) {
        return false;
      }
      if (winding == 0) {
        winding = cross.sign;
      } else if (cross.sign != winding) {
        return false;
      }
    }

    final double left = _distance(quad.topLeft, quad.bottomLeft);
    final double right = _distance(quad.topRight, quad.bottomRight);
    final double top = _distance(quad.topLeft, quad.topRight);
    final double bottom = _distance(quad.bottomLeft, quad.bottomRight);
    if (left < 2 || right < 2 || top < 2 || bottom < 2) {
      return false;
    }
    if (left / right > 3 || right / left > 3) {
      return false;
    }
    if (top / bottom > 3 || bottom / top > 3) {
      return false;
    }

    double minX = points[0].x;
    double maxX = points[0].x;
    double minY = points[0].y;
    double maxY = points[0].y;
    for (final ImagePoint point in points) {
      minX = math.min(minX, point.x);
      maxX = math.max(maxX, point.x);
      minY = math.min(minY, point.y);
      maxY = math.max(maxY, point.y);
    }
    final double boxW = maxX - minX;
    final double boxH = maxY - minY;
    if (boxW < 2 || boxH < 2) {
      return false;
    }
    // A near-rectangle has no keystone worth correcting: the plain crop keeps
    // more pixels and introduces no resampling.
    if (_polygonArea(points) / (boxW * boxH) > 0.97) {
      return false;
    }
    final double aspect = boxH / boxW;
    if (aspect < 0.8 || aspect > 6.0) {
      return false;
    }
    return true;
  }

  /// Warps [quad] of [source] onto an axis-aligned rectangle.
  ///
  /// The homography is solved in the inverse direction (destination → source)
  /// so sampling never leaves a hole: every destination pixel is filled by
  /// reading the source.
  img.Image? _warpQuad(img.Image source, ImageQuad quad) {
    final int dstW = math.max(
      8,
      ((_distance(quad.topLeft, quad.topRight) +
                  _distance(quad.bottomLeft, quad.bottomRight)) /
              2)
          .round(),
    );
    final int dstH = math.max(
      8,
      ((_distance(quad.topLeft, quad.bottomLeft) +
                  _distance(quad.topRight, quad.bottomRight)) /
              2)
          .round(),
    );

    final List<ImagePoint> destination = <ImagePoint>[
      const ImagePoint(0, 0),
      ImagePoint((dstW - 1).toDouble(), 0),
      ImagePoint((dstW - 1).toDouble(), (dstH - 1).toDouble()),
      ImagePoint(0, (dstH - 1).toDouble()),
    ];
    final List<double>? inverse = _solveHomography(destination, quad.points);
    if (inverse == null) {
      return null;
    }

    final img.Image out = img.Image(
      width: dstW,
      height: dstH,
      numChannels: source.numChannels,
    );
    img.fill(out, color: img.ColorRgb8(255, 255, 255));

    final int sw = source.width;
    final int sh = source.height;
    for (int y = 0; y < dstH; y++) {
      for (int x = 0; x < dstW; x++) {
        final double denominator = inverse[6] * x + inverse[7] * y + 1.0;
        if (denominator.abs() < 1e-9) {
          continue;
        }
        final double sx =
            (inverse[0] * x + inverse[1] * y + inverse[2]) / denominator;
        final double sy =
            (inverse[3] * x + inverse[4] * y + inverse[5]) / denominator;
        if (sx < -1 || sy < -1 || sx > sw || sy > sh) {
          continue;
        }
        _sampleBilinear(source, sx, sy, out.getPixel(x, y));
      }
    }
    return out;
  }

  void _sampleBilinear(img.Image source, double sx, double sy, img.Pixel dst) {
    final int x0 = sx.floor().clamp(0, source.width - 1);
    final int y0 = sy.floor().clamp(0, source.height - 1);
    final int x1 = (x0 + 1).clamp(0, source.width - 1);
    final int y1 = (y0 + 1).clamp(0, source.height - 1);
    final double fx = (sx - x0).clamp(0.0, 1.0);
    final double fy = (sy - y0).clamp(0.0, 1.0);

    final img.Pixel p00 = source.getPixel(x0, y0);
    final img.Pixel p10 = source.getPixel(x1, y0);
    final img.Pixel p01 = source.getPixel(x0, y1);
    final img.Pixel p11 = source.getPixel(x1, y1);

    dst.r = _bilerp(
      p00.r.toDouble(),
      p10.r.toDouble(),
      p01.r.toDouble(),
      p11.r.toDouble(),
      fx,
      fy,
    ).round().clamp(0, 255);
    dst.g = _bilerp(
      p00.g.toDouble(),
      p10.g.toDouble(),
      p01.g.toDouble(),
      p11.g.toDouble(),
      fx,
      fy,
    ).round().clamp(0, 255);
    dst.b = _bilerp(
      p00.b.toDouble(),
      p10.b.toDouble(),
      p01.b.toDouble(),
      p11.b.toDouble(),
      fx,
      fy,
    ).round().clamp(0, 255);
  }

  /// Solves the 8 unknowns of the projective transform mapping [from] to [to].
  List<double>? _solveHomography(
    List<ImagePoint> from,
    List<ImagePoint> to,
  ) {
    final List<List<double>> a =
        List<List<double>>.generate(8, (_) => List<double>.filled(8, 0));
    final List<double> b = List<double>.filled(8, 0);
    for (int i = 0; i < 4; i++) {
      final double x = from[i].x;
      final double y = from[i].y;
      final double u = to[i].x;
      final double v = to[i].y;
      a[2 * i] = <double>[x, y, 1, 0, 0, 0, -x * u, -y * u];
      b[2 * i] = u;
      a[2 * i + 1] = <double>[0, 0, 0, x, y, 1, -x * v, -y * v];
      b[2 * i + 1] = v;
    }
    return _solveLinear(a, b);
  }

  /// Gauss-Jordan elimination with partial pivoting.
  List<double>? _solveLinear(List<List<double>> a, List<double> b) {
    const int n = 8;
    for (int col = 0; col < n; col++) {
      int pivot = col;
      for (int row = col + 1; row < n; row++) {
        if (a[row][col].abs() > a[pivot][col].abs()) {
          pivot = row;
        }
      }
      if (a[pivot][col].abs() < 1e-12) {
        return null;
      }
      if (pivot != col) {
        final List<double> tmpRow = a[pivot];
        a[pivot] = a[col];
        a[col] = tmpRow;
        final double tmpValue = b[pivot];
        b[pivot] = b[col];
        b[col] = tmpValue;
      }
      final double divisor = a[col][col];
      for (int j = col; j < n; j++) {
        a[col][j] /= divisor;
      }
      b[col] /= divisor;
      for (int row = 0; row < n; row++) {
        if (row == col) {
          continue;
        }
        final double factor = a[row][col];
        if (factor == 0) {
          continue;
        }
        for (int j = col; j < n; j++) {
          a[row][j] -= factor * a[col][j];
        }
        b[row] -= factor * b[col];
      }
    }
    return b;
  }

  static double _distance(ImagePoint a, ImagePoint b) {
    final double dx = a.x - b.x;
    final double dy = a.y - b.y;
    return math.sqrt(dx * dx + dy * dy);
  }

  static double _polygonArea(List<ImagePoint> points) {
    double area = 0;
    for (int i = 0; i < points.length; i++) {
      final ImagePoint a = points[i];
      final ImagePoint b = points[(i + 1) % points.length];
      area += a.x * b.y - b.x * a.y;
    }
    return area.abs() / 2;
  }

  /// Re-estimates and removes skew on an already-cropped image.
  ///
  /// Estimating skew on the full frame is contaminated by table edges and the
  /// frame border; after the crop only receipt text contributes to the
  /// projection profile, so the estimate is cleaner. Returns [preparedPath]
  /// unchanged when no correction is warranted.
  Future<String> prepareDeskewed({
    required String preparedPath,
    required String outputPath,
  }) async {
    final img.Image? decoded = await _decode(preparedPath);
    if (decoded == null) {
      return preparedPath;
    }
    final int angle = _estimateSkewDegrees(decoded);
    if (angle == 0) {
      return preparedPath;
    }
    decoded.backgroundColor = img.ColorRgb8(255, 255, 255);
    final img.Image rotated = img.copyRotate(
      decoded,
      angle: -angle.toDouble(),
      interpolation: img.Interpolation.linear,
    );
    final File out = File(outputPath);
    out.parent.createSync(recursive: true);
    await out.writeAsBytes(img.encodeJpg(rotated, quality: 92));
    return outputPath;
  }

  Future<img.Image?> _decode(String path) async {
    final File file = File(path);
    if (!file.existsSync()) {
      throw ImageQualityException('File gambar tidak ditemukan.');
    }
    final img.Image? decoded = img.decodeImage(await file.readAsBytes());
    return decoded;
  }

  double _meanLuminance(img.Image image) {
    final img.Image small = image.width > 200
        ? img.copyResize(image, width: 200)
        : image;
    double sum = 0;
    int count = 0;
    for (int y = 0; y < small.height; y++) {
      for (int x = 0; x < small.width; x++) {
        final img.Pixel p = small.getPixel(x, y);
        sum += img.getLuminanceRgb(p.r.toDouble(), p.g.toDouble(), p.b.toDouble());
        count++;
      }
    }
    return count == 0 ? 255 : sum / count;
  }

  /// Variance of the (4-neighbour) Laplacian over a grayscale, downscaled copy.
  double _laplacianVariance(img.Image image) {
    final img.Image gray = img.grayscale(
      image.width > 600 ? img.copyResize(image, width: 600) : image,
    );
    final int w = gray.width;
    final int h = gray.height;
    if (w < 3 || h < 3) {
      return 0;
    }

    double sum = 0;
    double sumSq = 0;
    int count = 0;
    for (int y = 1; y < h - 1; y++) {
      for (int x = 1; x < w - 1; x++) {
        final double center = gray.getPixel(x, y).r.toDouble();
        final double lap = 4 * center -
            gray.getPixel(x - 1, y).r -
            gray.getPixel(x + 1, y).r -
            gray.getPixel(x, y - 1).r -
            gray.getPixel(x, y + 1).r;
        sum += lap;
        sumSq += lap * lap;
        count++;
      }
    }
    if (count == 0) {
      return 0;
    }
    final double mean = sum / count;
    return (sumSq / count) - (mean * mean);
  }

  /// Estimates receipt skew in degrees using a two-pass projection profile.
  ///
  /// Pass 1 (coarse): scans ±15° in 3° steps to find the rough quadrant.
  /// Pass 2 (fine): scans ±3° around that peak in 1° steps for precision.
  /// This finds larger tilts (hand-held shots, gallery imports) while keeping
  /// the cost manageable — only ~22 variance evaluations total.
  int _estimateSkewDegrees(img.Image image) {
    final img.Image small = img.copyResize(
      img.grayscale(image),
      width: image.width > 400 ? 400 : image.width,
    );

    // Pass 1 — coarse scan ±15° in 3° steps.
    double bestVariance = -1;
    int bestAngle = 0;
    for (int angle = -15; angle <= 15; angle += 3) {
      final double variance =
          _rowVariance(img.copyRotate(small, angle: angle.toDouble()));
      if (variance > bestVariance) {
        bestVariance = variance;
        bestAngle = angle;
      }
    }

    // Pass 2 — fine scan ±3° around the coarse peak in 1° steps.
    final int fineMin = (bestAngle - 3).clamp(-15, 15);
    final int fineMax = (bestAngle + 3).clamp(-15, 15);
    for (int angle = fineMin; angle <= fineMax; angle++) {
      final double variance =
          _rowVariance(img.copyRotate(small, angle: angle.toDouble()));
      if (variance > bestVariance) {
        bestVariance = variance;
        bestAngle = angle;
      }
    }

    if (bestAngle == 0) {
      return 0;
    }

    final double upright = _rowVariance(small);
    final double gain = (bestVariance - upright) / (upright.abs() + 1);

    // Only correct a skew that is clearly real. Rotating a straight receipt
    // blurs the glyphs, so the confidence bar is kept deliberately high.
    // Boundary hits at ±15° indicate the estimator locked onto the rectangular
    // frame edge (gallery photo), not onto text lines — reject those.
    final bool atBoundary = bestAngle.abs() >= 15;
    if (atBoundary || gain <= 0.3 || bestAngle.abs() < 2) {
      return 0;
    }
    return bestAngle;
  }

  double _rowVariance(img.Image gray) {
    final int w = gray.width;
    final int h = gray.height;
    if (h < 2) {
      return 0;
    }
    final List<double> rowDarkness = List<double>.filled(h, 0);
    for (int y = 0; y < h; y++) {
      double sum = 0;
      for (int x = 0; x < w; x++) {
        sum += 255 - gray.getPixel(x, y).r;
      }
      rowDarkness[y] = sum / w;
    }
    final double mean =
        rowDarkness.reduce((double a, double b) => a + b) / h;
    double variance = 0;
    for (final double v in rowDarkness) {
      variance += (v - mean) * (v - mean);
    }
    return variance / h;
  }

  /// Brightens an under-exposed capture without clipping it.
  ///
  /// `img.adjustColor(brightness:)` is a *multiplier* in package:image — 1.0 is
  /// a no-op — so passing the missing light as `brightness` multiplied every
  /// dark photo by 18..81 and blew it out to solid white, destroying the text.
  ///
  /// Gamma is the correct tool, and the exponent is solved for rather than
  /// guessed: a fixed gamma leaves a very dark capture dark (a photo at mean 40
  /// only reaches ~80 with gamma 0.59), while gamma < 1 can never clip a
  /// highlight because it maps 1.0 to 1.0. So we pick the gamma that maps the
  /// measured mean onto [targetMean].
  img.Image _normalizeBrightness(img.Image image, double brightness) {
    const double targetMean = 128;
    final double input = brightness.clamp(1.0, 254.0);
    // Solve target/255 = (input/255)^gamma. Guarded by the clamp because a
    // near-black capture would otherwise ask for an unusable exponent.
    final double gamma =
        (math.log(targetMean / 255) / math.log(input / 255)).clamp(0.35, 0.95);
    return img.adjustColor(image, gamma: gamma, contrast: 1.04);
  }

  /// Unsharp mask applied in-place on a copy of [image].
  ///
  /// Classic formula:  output = original + amount × (original − blurred)
  /// The radius-2 Gaussian captures low-frequency haze (motion blur, defocus)
  /// without eating into individual character strokes.  amount=1.2 gives a
  /// visible sharpening boost without over-amplifying sensor noise in the
  /// blank-paper regions.
  ///
  /// The blurred copy is explicit: `gaussianBlur` filters in place, so passing
  /// `image` directly would sharpen the image against itself and produce a
  /// silent no-op.
  img.Image _applyUnsharpMask(img.Image image, {double amount = 1.2}) {
    final img.Image blurred = img.gaussianBlur(img.Image.from(image), radius: 2);
    final img.Image result = img.Image(
      width: image.width,
      height: image.height,
      numChannels: image.numChannels,
    );
    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final img.Pixel orig = image.getPixel(x, y);
        final img.Pixel blur = blurred.getPixel(x, y);
        final img.Pixel dst = result.getPixel(x, y);
        dst.r = (orig.r + amount * (orig.r - blur.r)).clamp(0, 255).round();
        dst.g = (orig.g + amount * (orig.g - blur.g)).clamp(0, 255).round();
        dst.b = (orig.b + amount * (orig.b - blur.b)).clamp(0, 255).round();
      }
    }
    return result;
  }

  void _boostContrastInPlace(img.Image image) {
    // A single global contrast stretch cannot fix a receipt photographed under
    // uneven light: the bright half is already clipped while the shadowed half
    // stays flat. Local (tile-based) normalisation — the same idea as CLAHE,
    // the standard preprocessing step for document OCR — equalises each region
    // independently so faded thermal print becomes legible everywhere.
    _normalizeLocalContrastInPlace(image);
  }

  /// Tile-based local contrast normalisation with bilinear interpolation
  /// between tiles, so no tile seams appear.
  void _normalizeLocalContrastInPlace(img.Image image) {
    const int tilesX = 8;
    const int tilesY = 8;
    const double targetStd = 52;

    /// Tiles flatter than this hold no text — they are blank paper or a plain
    /// background. Amplifying them would only raise sensor noise, so they are
    /// left untouched.
    const double flatStd = 12;

    /// A tile with a little texture must never be stretched more than this.
    /// Without the cap, a nearly blank tile (std ~13) would be multiplied by
    /// 4x and the resulting noise destroys the recognizer's line detection.
    const double maxGain = 2.2;

    final int w = image.width;
    final int h = image.height;
    if (w < tilesX * 4 || h < tilesY * 4) {
      return;
    }

    final int tileW = (w / tilesX).ceil();
    final int tileH = (h / tilesY).ceil();

    // Per-tile mean, standard deviation, and the gain derived from them.
    final List<double> means = List<double>.filled(tilesX * tilesY, 128);
    final List<double> gains = List<double>.filled(tilesX * tilesY, 1);
    for (int ty = 0; ty < tilesY; ty++) {
      for (int tx = 0; tx < tilesX; tx++) {
        final int x0 = tx * tileW;
        final int y0 = ty * tileH;
        final int x1 = math.min(x0 + tileW, w);
        final int y1 = math.min(y0 + tileH, h);
        double sum = 0;
        double sumSq = 0;
        int count = 0;
        for (int y = y0; y < y1; y++) {
          for (int x = x0; x < x1; x++) {
            final img.Pixel p = image.getPixel(x, y);
            final double luma = img
                .getLuminanceRgb(
                  p.r.toDouble(),
                  p.g.toDouble(),
                  p.b.toDouble(),
                )
                .toDouble();
            sum += luma;
            sumSq += luma * luma;
            count++;
          }
        }
        final int index = ty * tilesX + tx;
        if (count > 0) {
          final double mean = sum / count;
          final double variance = math.max(sumSq / count - mean * mean, 0);
          final double std = math.sqrt(variance);
          means[index] = mean;
          gains[index] = std < flatStd
              ? 1.0
              : (targetStd / std).clamp(1.0, maxGain).toDouble();
        }
      }
    }

    for (int y = 0; y < h; y++) {
      final double gy = (y / tileH) - 0.5;
      final int ty0 = gy.floor().clamp(0, tilesY - 1);
      final int ty1 = (ty0 + 1).clamp(0, tilesY - 1);
      final double fy = (gy - ty0).clamp(0.0, 1.0);

      for (int x = 0; x < w; x++) {
        final double gx = (x / tileW) - 0.5;
        final int tx0 = gx.floor().clamp(0, tilesX - 1);
        final int tx1 = (tx0 + 1).clamp(0, tilesX - 1);
        final double fx = (gx - tx0).clamp(0.0, 1.0);

        final double m00 = means[ty0 * tilesX + tx0];
        final double m10 = means[ty0 * tilesX + tx1];
        final double m01 = means[ty1 * tilesX + tx0];
        final double m11 = means[ty1 * tilesX + tx1];
        final double g00 = gains[ty0 * tilesX + tx0];
        final double g10 = gains[ty0 * tilesX + tx1];
        final double g01 = gains[ty1 * tilesX + tx0];
        final double g11 = gains[ty1 * tilesX + tx1];

        final double mean = _bilerp(m00, m10, m01, m11, fx, fy);
        final double gain = _bilerp(g00, g10, g01, g11, fx, fy);

        final img.Pixel p = image.getPixel(x, y);
        p.r = _applyLocal(p.r.toDouble(), mean, gain);
        p.g = _applyLocal(p.g.toDouble(), mean, gain);
        p.b = _applyLocal(p.b.toDouble(), mean, gain);
      }
    }
  }

  double _bilerp(
    double v00,
    double v10,
    double v01,
    double v11,
    double fx,
    double fy,
  ) {
    final double top = v00 + (v10 - v00) * fx;
    final double bottom = v01 + (v11 - v01) * fx;
    return top + (bottom - top) * fy;
  }

  int _applyLocal(double channel, double mean, double gain) {
    // Preserve the mid-tone the tile was centred on, then stretch around it.
    final double v = (channel - mean) * gain + mean;
    return v.clamp(0, 255).round();
  }
}

/// Bright-region analysis result: the crop region when a sheet is found, plus
/// whether a dominant bright rectangle spans the frame (paper already filling
/// the shot, so no crop is needed but paper is definitely present).
class _PaperAnalysis {
  const _PaperAnalysis({required this.region, required this.fillsFrame});

  final ImageRegion? region;
  final bool fillsFrame;
}

/// A rectangle in pixel coordinates.
/// A point in image coordinates (origin top-left, y down).
class ImagePoint {
  const ImagePoint(this.x, this.y);

  final double x;
  final double y;
}

/// Four corners of a quadrilateral, ordered top-left, top-right, bottom-right,
/// bottom-left.
class ImageQuad {
  const ImageQuad(
    this.topLeft,
    this.topRight,
    this.bottomRight,
    this.bottomLeft,
  );

  final ImagePoint topLeft;
  final ImagePoint topRight;
  final ImagePoint bottomRight;
  final ImagePoint bottomLeft;

  List<ImagePoint> get points => <ImagePoint>[
        topLeft,
        topRight,
        bottomRight,
        bottomLeft,
      ];
}

class ImageRegion {
  const ImageRegion(this.left, this.top, this.right, this.bottom);

  final double left;
  final double top;
  final double right;
  final double bottom;

  double get width => right - left;
  double get height => bottom - top;
}

class ImageQualityException implements Exception {
  ImageQualityException(this.message);

  final String message;

  @override
  String toString() => 'ImageQualityException: $message';
}
