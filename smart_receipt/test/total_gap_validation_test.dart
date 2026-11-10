import 'package:flutter_test/flutter_test.dart';

import 'package:smart_receipt/ocr/ocr_raw_text.dart';
import 'package:smart_receipt/ocr/receipt_parser.dart';

OcrRawResult _raw(List<String> lines) => OcrRawResult(
      lines: <OcrLine>[
        for (int i = 0; i < lines.length; i++)
          OcrLine(
            text: lines[i],
            left: 0,
            top: i * 20.0,
            right: 100,
            bottom: i * 20.0 + 18,
          ),
      ],
      fullText: lines.join('\n'),
    );

void main() {
  test('total/item mismatch produces an actionable warning', () {
    final ReceiptParser parser = ReceiptParser();
    // Items sum to 11.000 but the printed total is 33.900 (a line was lost).
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'INDOMARET',
      '14/09/2016 06:46',
      'ROTI KRIM KEJU 4 X 4500 18000',
      'CIMORY MIX BERRY 1 X 8500 8500',
      'TOTAL 33900',
      'TUNAI 40000',
    ]));

    expect(p.totalFromReceipt, isTrue);
    expect(p.total, 33900);
    // The gap warning must name both amounts and the likely cause.
    final bool hasGapWarning = p.warnings.any((String w) =>
        w.contains('berbeda dari total struk') &&
        w.contains('33.900') &&
        w.contains('terlewat OCR'));
    expect(hasGapWarning, isTrue,
        reason: 'gap must be surfaced with both amounts + likely cause. '
            'warnings=${p.warnings}');
  });

  test('receipt that adds up produces no gap warning', () {
    final ReceiptParser parser = ReceiptParser();
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'INDOMARET',
      '13/09/2026 19:14',
      'INDOMIE GORENG 2 X 3500 7000',
      'AQUA 600ML 1 X 4000 4000',
      'TOTAL 11000',
      'TUNAI 20000',
    ]));
    expect(p.items.length, 2);
    expect(p.warnings.where((String w) => w.contains('berbeda dari total')),
        isEmpty);
  });
}
