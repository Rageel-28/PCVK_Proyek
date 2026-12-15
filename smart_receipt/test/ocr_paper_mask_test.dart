/// Regresi: mask kertas harus tanpa lubang.
///
/// Mask kertas dibentuk dari piksel terang, lalu di-*close* untuk menutup
/// lubang teks. Kernel close punya batas ukuran, sehingga blok gelap besar
/// (logo, area tinta tebal, bayangan) tetap menjadi lubang. Langkah "buang
/// tinta di luar kertas" kemudian mem-*erode* mask dan menghapus tinta di
/// dalam lubang — termasuk angka asli yang berbatasan dengan lubang itu.
///
/// Akibatnya struk yang terbaca jelas kehilangan digit harga (`38,` menjadi
/// kosong) sehingga TOTAL tidak bisa dipulihkan.
library;

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:smart_receipt/ocr/classical/char_classifier.dart';
import 'package:smart_receipt/ocr/classical/gray_image.dart';
import 'package:smart_receipt/ocr/classical/lexicon.dart';
import 'package:smart_receipt/ocr/classical/lm.dart';
import 'package:smart_receipt/ocr/classical/pipeline.dart';
import 'package:smart_receipt/ocr/classical/preprocess.dart';
import 'package:smart_receipt/ocr/classical/templates.dart';
import 'package:smart_receipt/ocr/ocr_raw_text.dart';
import 'package:smart_receipt/ocr/receipt_parser.dart';

/// Kertas terang di atas latar gelap, dengan blok gelap besar di tengahnya
/// (seperti logo atau tinta tebal) yang menjadi lubang pada mask kertas.
GrayImage _paperWithDarkBlob() {
  const int w = 400;
  const int h = 600;
  final GrayImage gray = GrayImage.zeros(w, h);
  // Latar gelap.
  for (int i = 0; i < gray.length; i++) {
    gray.data[i] = 25;
  }
  // Kertas terang.
  for (int y = 20; y < 580; y++) {
    for (int x = 80; x < 320; x++) {
      gray.data[y * w + x] = 225;
    }
  }
  // Blok gelap besar di dalam kertas.
  for (int y = 200; y < 330; y++) {
    for (int x = 130; x < 280; x++) {
      gray.data[y * w + x] = 30;
    }
  }
  return gray;
}

void main() {
  test('mask kertas tidak berlubang di daerah kertas', () {
    final GrayImage gray = _paperWithDarkBlob();
    final BinaryImage? mask = paperMaskImage(gray);
    expect(mask, isNotNull, reason: 'kertas tidak terdeteksi');

    // Titik di tengah blok gelap: berada jauh di dalam kertas, jadi harus
    // ikut bertanda kertas meski pikselnya gelap.
    expect(mask!.data[265 * mask!.width + 205], isNot(0),
        reason: 'blok gelap di tengah kertas menjadi lubang mask');
  });

  test('struk dengan mask berlubang tetap memulihkan total', () {
    final LinearCharModel model = LinearCharModel.fromJsonString(
      File('assets/ocr/char_clf.json').readAsStringSync(),
    );
    final CharLM lm =
        CharLM.fromJsonString(File('assets/ocr/lm.json').readAsStringSync());
    final Lexicon lexicon = Lexicon.fromJsonString(
      File('assets/ocr/lexicon.json').readAsStringSync(),
    );
    final Templates templates = Templates.fromJsonString(
      File('assets/ocr/templates.json').readAsStringSync(),
    );
    final img.Image decoded = img.decodeImage(
      File('../testdata/random/08_alfamart_genteng_20190725.jpg')
          .readAsBytesSync(),
    )!;
    final img.Image rgb = decoded.convert(numChannels: 3);
    final PageResult result = recognizePage(
      grayFromRgb(
        rgb.getBytes(order: img.ChannelOrder.rgb),
        rgb.width,
        rgb.height,
      ),
      model,
      lm: lm,
      lexicon: lexicon,
      templates: templates,
    );
    final ParsedReceipt parsed = ReceiptParser().parse(OcrRawResult(
      lines: <OcrLine>[
        for (final RecognizedLine l in result.lines)
          OcrLine(
            text: l.text,
            left: l.left.toDouble(),
            top: l.top.toDouble(),
            right: l.right.toDouble(),
            bottom: l.bottom.toDouble(),
          ),
      ],
      fullText: result.lines.map((RecognizedLine l) => l.text).join('\n'),
    ));

    expect(parsed.total, 29800);
    expect(parsed.store.toUpperCase(), contains('ALFAMIDI'));
  });
}
