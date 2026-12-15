/// Sementara: dump baris + hasil parse untuk struk yang totalnya masih 0.
library;

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:smart_receipt/ocr/classical/char_classifier.dart';
import 'package:smart_receipt/ocr/classical/gray_image.dart';
import 'package:smart_receipt/ocr/classical/lexicon.dart';
import 'package:smart_receipt/ocr/classical/lm.dart';
import 'package:smart_receipt/ocr/classical/pipeline.dart';
import 'package:smart_receipt/ocr/classical/templates.dart';
import 'package:smart_receipt/ocr/ocr_raw_text.dart';
import 'package:smart_receipt/ocr/receipt_parser.dart';

void main() {
  test('dump', () {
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
    for (final String name in <String>[
      '04_alfamart_jatining_2_20190319.jpg',
      '07_indomaret_johar_baru_20220105.jpg',
      '08_alfamart_genteng_20190725.jpg',
      '11_indomaret_paledang_20230808.jpg',
    ]) {
      final File f = File('../testdata/random/$name');
      final img.Image decoded = img.decodeImage(f.readAsBytesSync())!;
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
      final OcrRawResult raw = OcrRawResult(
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
      );
      final ParsedReceipt p = ReceiptParser().parse(raw);
      stdout.writeln('=== $name');
      stdout.writeln('  store=${p.store} total=${p.total} '
          'date=${p.date} items=${p.items.length}');
      for (final RecognizedLine l in result.lines) {
        stdout.writeln('  [${l.confidence.toStringAsFixed(2)}] ${l.text}');
      }
    }
  });
}
