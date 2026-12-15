/// Sementara: hasil parse semua struk acak.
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
  test('parse', () {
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
    final List<File> files = Directory('../testdata/random')
        .listSync()
        .whereType<File>()
        .where((File f) => f.path.endsWith('.jpg'))
        .toList()
      ..sort((File a, File b) => a.path.compareTo(b.path));
    for (final File f in files) {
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
      final ParsedReceipt p = ReceiptParser().parse(OcrRawResult(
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
      stdout.writeln('=== ${f.uri.pathSegments.last}  lines=${result.lines.length}');
      stdout.writeln('  store=${p.store} total=${p.total} date=${p.date} '
          'items=${p.items.length}');
      for (final ParsedItem it in p.items) {
        stdout.writeln('    ${it.name} | qty=${it.qty} price=${it.price}');
      }
    }
  });
}
