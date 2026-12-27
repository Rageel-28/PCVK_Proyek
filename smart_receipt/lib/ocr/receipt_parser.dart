import 'dart:math' as math;

import 'ocr_raw_text.dart';

/// Structured data extracted from the raw OCR text of an Indonesian receipt.
class ParsedReceipt {
  ParsedReceipt({
    required this.store,
    required this.date,
    required this.items,
    required this.total,
    required this.paymentMethod,
    int? itemsTotal,
    this.discountTotal = 0,
    this.taxTotal = 0,
    this.totalFromReceipt = false,
    this.source = 'teks',
    List<String>? rowDump,
    List<String>? warnings,
    List<String>? candidateSources,
    List<int>? candidateScores,
    this.rejectedWithoutNumbers = 0,
  })  : itemsTotal = itemsTotal ??
            items.fold<int>(0, (int sum, ParsedItem i) => sum + i.subtotal),
        rowDump = rowDump ?? const <String>[],
        warnings = warnings ?? const <String>[],
        candidateSources = candidateSources ?? const <String>[],
        candidateScores = candidateScores ?? const <int>[];

  /// Merchant name.
  final String store;

  /// Transaction date, when one could be read.
  final DateTime? date;

  /// Purchased line items.
  final List<ParsedItem> items;

  /// Total printed on the receipt, or the sum of [items] when no total line was
  /// recognised.
  final int total;

  /// Payment method, e.g. `Tunai`, `QRIS`.
  final String paymentMethod;

  /// Sum of the line items as parsed.
  final int itemsTotal;

  /// Sum of receipt-level discounts (always positive).
  final int discountTotal;

  /// Tax added on top of items (`PPN`, `PB1`, `TAX`), always positive.
  final int taxTotal;

  /// True when [total] came from a `TOTAL` line instead of being computed.
  final bool totalFromReceipt;

  /// Which reconstruction produced this result: `geometri` or `teks`.
  final String source;

  /// The reconstructed rows, one per line, for diagnostics in the UI.
  final List<String> rowDump;

  /// Non-fatal problems worth surfacing to the user.
  final List<String> warnings;

  /// Diagnostics: reconstruction sources and scores of candidates evaluated.
  final List<String> candidateSources;
  final List<int> candidateScores;
  final int rejectedWithoutNumbers;

  /// `total - itemsTotal`. Zero when the items add up to the printed total;
  /// negative for discounts, positive when the parser missed something.
  int get difference => total - itemsTotal;

  bool get isEmpty => items.isEmpty && total == 0;
}

/// One purchased line item.
class ParsedItem {
  ParsedItem({
    required this.name,
    required this.qty,
    required this.price,
    int? lineTotal,
    this.confidence,
  }) : lineTotal = lineTotal ?? qty * price;

  final String name;

  /// Quantity printed on the receipt.
  final int qty;

  /// Unit price.
  final int price;

  /// Line total as printed. Kept separate from `qty * price` because receipts
  /// sometimes apply a per-line discount, and because a quantity that does not
  /// divide the total evenly would otherwise lose a rupiah.
  final int lineTotal;

  /// Per-line recognition confidence (0.0–1.0), or null when the OCR engine
  /// does not emit per-line scores.
  final double? confidence;

  /// True when the recognizer scored this line as unreliable.
  bool get needsReadingReview =>
      confidence != null && confidence! < kLowOcrConfidence;

  int get subtotal => lineTotal;
}

/// Below this line confidence an item is flagged for reading review.
const double kLowOcrConfidence = 0.6;

class _DateParts {
  const _DateParts({required this.year, required this.month, required this.day});

  final int year;
  final int month;
  final int day;
}

/// One OCR cell with its horizontal extent. Cells on the same visual row are
/// sorted by [left] so column order is preserved.
class _Cell {
  const _Cell({
    required this.text,
    required this.left,
    required this.right,
    this.confidence,
  });

  final String text;
  final double left;
  final double right;
  final double? confidence;
}

/// A visual row of the receipt.
class _Row {
  _Row(this.cells);

  final List<_Cell> cells;

  String get text =>
      cells.map((_Cell c) => c.text.trim()).where((String t) => t.isNotEmpty).join(' ');

  /// Confidence of the leading (name) cell, or the first non-null cell score.
  double? get confidence {
    for (final _Cell c in cells) {
      if (c.confidence != null) {
        return c.confidence;
      }
    }
    return null;
  }
}

/// One plausible reading of an item row's numbers.
class _ItemCandidate {
  const _ItemCandidate({
    required this.qty,
    required this.unit,
    required this.lineTotal,
  });

  final int qty;
  final int unit;
  final int lineTotal;

  int get subtotal => lineTotal;
}

/// A parsed item plus every plausible reading of its numbers, so the parser can
/// pick the one that makes the receipt add up.
class _ItemDraft {
  _ItemDraft(this.name, this.candidates, {this.confidence});

  final String name;
  final List<_ItemCandidate> candidates;
  final double? confidence;
  int index = 0;

  _ItemCandidate get selected => candidates[index];
}

/// Parses Indonesian receipt text into items, quantities, prices and totals.
///
/// The pipeline is deliberately staged so each step can be reasoned about and
/// tested in isolation:
///
///   1. **Rows** – rebuild visual rows from ML Kit's per-cell lines using the
///      bounding boxes. Without geometry, fall back to text lines and stitch
///      stacked cells back together.
///   2. **Classify** – label each row as item / total / payment / discount /
///      noise using keyword sets.
///   3. **Interpret** – turn each item row's trailing numbers into
///      `qty`, `unit price` and `line total`, keeping every plausible reading
///      (printers differ in column order).
///   4. **Reconcile** – if the receipt prints a `TOTAL`, choose the readings
///      whose sum matches `total + discounts`. This is what stops a price from
///      being attached to the wrong item.
class ReceiptParser {
  // ---------------------------------------------------------------------------
  // Vocabulary
  // ---------------------------------------------------------------------------

  /// Words that mark a line as a total/summary rather than a purchased item.
  static final RegExp _totalWords = RegExp(
    r'\b(grand\s*total|total\s*bayar|total|jumlah|sub\s*total|subtotal|'
    r'tagihan|amount\s*due)\b',
    caseSensitive: false,
  );

  /// `SUB TOTAL` must never win over `TOTAL`.
  /// `SUB TOTAL` must never win over `TOTAL`. Varian bertanda hubung
  /// (`SUB-TOTAL`) juga harus dikenali: tanpanya baris subtotal bisa dikira
  /// total akhir ketika struk tidak mencetak `TOTAL` sama sekali.
  static final RegExp _subtotalWords = RegExp(
    r'\b(sub[\s\-]*total|subtotal)\b',
    caseSensitive: false,
  );

  static final RegExp _paymentWords = RegExp(
    r'\b(tunai|cash|debit|kredit|qris|gopay|go-?pay|ovo|dana|shopeepay|'
    r'linkaja|bca|mandiri|bri|bni|cimb|permata)\b',
    caseSensitive: false,
  );

  static final RegExp _discountWords = RegExp(
    r'\b(diskon|disc|discount|potongan|voucher|hemat)\b',
    caseSensitive: false,
  );

  /// Savings summaries that restate a discount already counted above, e.g.
  /// `ANDA HEMAT : 1,300`. Counting them would double the discount.
  static final RegExp _savingsSummary = RegExp(
    r'(anda|total)\s*hemat|harga\s*jual',
    caseSensitive: false,
  );

  /// Lines that indicate item/unit count rather than monetary total.
  /// E.g. `TOTAL ITEM : 2`, `TOTAL QTY : 3`, `TOTAL BARANG : 4`.
  static final RegExp _itemCountWords = RegExp(
    r'\b(item|items|qty|kuantitas|pcs|barang|kupon|poin|point)\b',
    caseSensitive: false,
  );

  /// Change/kembalian lines that might follow or contain the word 'total'.
  static final RegExp _changeWords = RegExp(
    r'\b(kembali|kembalian|change|kembaliannya)\b',
    caseSensitive: false,
  );

  /// Lines that carry receipt metadata rather than a purchased product.
  static final RegExp _noiseWords = RegExp(
    r'\b(kembali|kembalian|change|tunai|cash|debit|kredit|qris|gopay|go-?pay|'
    r'ovo|dana|shopeepay|linkaja|ppn|pajak|tax|dpp|diskon|discount|potongan|hemat|'
    r'voucher|poin|point|saldo|sisa|bayar|pembayaran|total|subtotal|'
    r'sub\s*total|jumlah|tagihan|grand\s*total|terima\s*kasih|terimakasih|'
    r'npwp|harga\s*jual|anda\s*hemat|'
    r'kasir|npk|struk|nota|invoice|kwitansi|faktur|receipt|transaksi|trans|trx|'
    r'tanggal|jam|waktu|telp|tel|'
    r'fax|phone|jl\.?|jalan|persero|layanan|konsumen|call|sms|email|www)\b',
    caseSensitive: false,
  );

  /// Bare numbers / phone numbers that should never be a store name.
  static final RegExp _nonStoreLine = RegExp(r'^[\d\s\-+().,:]+$');

  /// Kata penanda baris alamat toko, mis. `JL. PEMUDA. KEL.KEBUMEN. KEC.`.
  static final RegExp _addressWords = RegExp(
    r'\b(jl|jln|jalan|kel|kec|kab|kota|kabupaten|kecamatan|kelurahan|'
    r'rt|rw|npwp|telp|tel|hp|phone|fax|kode\s*pos)\b',
    caseSensitive: false,
  );

  /// Nomor telepon Indonesia yang diawali nol, mis. `0287386631`.
  static final RegExp _phoneNumber = RegExp(r'(?<!\d)0\d{8,}(?!\d)');

  /// Kode pos lima digit di ujung baris, mis. `KEBUMEN. 54330`.
  static final RegExp _postalCode = RegExp(r'(?<!\d)\d{5}(?!\d)\s*$');

  /// Merchant names printed as text somewhere on the receipt. The logo is an
  /// image, so OCR reads it as noise; the name almost always appears in a
  /// footer such as `LAYANAN KONSUMEN INDOMARET`.
  static const List<String> _knownMerchants = <String>[
    'indomaret',
    'alfamart',
    'alfamidi',
    'alfa express',
    'lawson',
    'circle k',
    'familymart',
    'hypermart',
    'transmart',
    'carrefour',
    'superindo',
    'indogrosir',
    'yogya',
    'lotte mart',
    'ranch market',
  ];

  /// Merchant stems that survive OCR errors. Checked in order after the exact
  /// names in [_knownMerchants] fail.
  static const Map<String, String> _merchantStems = <String, String>{
    'indomar': 'Indomaret',
    'alfami': 'Alfamidi',
    'famidi': 'Alfamidi',
    'alfam': 'Alfamart',
    'famart': 'Alfamart',
    'lawson': 'Lawson',
    'circle k': 'Circle K',
    'familymart': 'FamilyMart',
    'superindo': 'Superindo',
    'indogrosir': 'Indogrosir',
    'transmart': 'Transmart',
    'hypermart': 'Hypermart',
  };

  // ---------------------------------------------------------------------------
  // Numbers
  // ---------------------------------------------------------------------------

  /// A printed amount: `4500`, `18,000`, `18.000`, `Rp 4.500`, `(1,300)`.
  static final RegExp _amountShape =
      RegExp(r'^(?:\d{1,3}(?:[.,]\d{3})+|\d{1,7})$');

  /// Returns the integer value of [raw] if it is a printed amount, else `null`.
  ///
  /// Both `,` and `.` are accepted as thousands separators, matching how
  /// Indonesian receipts are printed. A parenthesised or trailing-minus value
  /// is returned negative.
  int? amountValue(String raw) {
    String t = raw.trim();
    if (t.isEmpty) {
      return null;
    }
    // Drop trailing punctuation left behind by OCR, e.g. "7.000,", "-4.800.",
    // "12.500---", or line-end noise "19.9000...-.".
    t = t.replaceAll(RegExp(r'[,:;]+$'), '');
    t = t.replaceAll(RegExp(r'\.{2,}[\-.,:;]*$'), '');
    t = t.replaceAll(RegExp(r'\-{2,}$'), '');
    t = t.replaceAll(RegExp(r'(?<=[.,]\d{3})\.+$'), '');
    // Strip `Rp` prefix, termasuk salah baca huruf kecil `p` -> `O`/`0`/`D`
    // pada `Rp38.000` -> `RO38.000` (hanya bila langsung diikuti digit).
    t = t.replaceAll(RegExp(r'^r[p0od89]\.?(?=\s*\d)', caseSensitive: false), '').trim();
    t = t.replaceAll(RegExp(r'^rp\.?', caseSensitive: false), '').trim();

    bool negative = false;
    if (t.startsWith('(') && t.endsWith(')')) {
      negative = true;
      t = t.substring(1, t.length - 1).trim();
    }
    if (t.startsWith('-')) {
      negative = true;
      t = t.substring(1).trim();
    }
    if (t.endsWith('-')) {
      negative = true;
      t = t.substring(0, t.length - 1).trim();
    }

    int? value;
    if (_amountShape.hasMatch(t)) {
      value = int.tryParse(t.replaceAll(RegExp(r'[^0-9]'), ''));
    } else {
      value = _recoverMangledAmount(t);
    }
    if (value == null) {
      return null;
    }
    return negative ? -value : value;
  }

  /// Recovers an amount whose thousands separator and/or zeros were misread by
  /// OCR, e.g. `8.700` -> `8O700`, `3.500` -> `3M5OO`, `60.631` -> `6OO631`.
  ///
  /// Indonesian receipts always print exactly three digits after the thousands
  /// separator, so the separator sits three characters from the right. We drop
  /// that character, map the remaining `O`/`o` back to `0`, and read the result
  /// as a plain integer. Returns `null` when the token is not a mangled amount
  /// (so clean numbers and phone numbers are left to the normal path).
  int? _recoverMangledAmount(String t) {
    // Harga di dalam tanda kurung `(Rp 15.500)` kehilangan `)` pada OCR 42-kelas
    // dan terbaca sebagai `0` tambahan (`15.5000`, `18.7500`, `19.9000`).
    // Karena nominal rupiah ribuan selalu tepat 3 digit sesudah pemisah,
    // bentuk `\d{1,3}[.,]\d{2}00` adalah harga ribuan + `)` -> `0`.
    final RegExpMatch? parenZero =
        RegExp(r'^(\d{1,3})[.,](\d{2}0)[0O]$').firstMatch(t);
    if (parenZero != null) {
      return int.tryParse('${parenZero.group(1)}${parenZero.group(2)}');
    }

    if (t.length < 4 || t.length > 7) {
      return null;
    }
    // A token that is already all digits is a clean number, handled by
    // [_amountShape]; only attempt recovery when a non-digit is present.
    if (RegExp(r'^\d+$').hasMatch(t)) {
      return null;
    }

    final int dotPos = t.length - 4;
    final String separator = t[dotPos];
    // The separator must be a character OCR plausibly produces for a dot.
    if (!RegExp(r'[OoMm+.,]').hasMatch(separator)) {
      return null;
    }

    final String intPart = t.substring(0, dotPos);
    final String fracPart = t.substring(t.length - 3);
    final String normInt = intPart.replaceAll(RegExp(r'[Oo]'), '0');
    final String normFrac = fracPart.replaceAll(RegExp(r'[Oo]'), '0');
    if (intPart.isEmpty || !RegExp(r'^\d+$').hasMatch(normInt)) {
      return null;
    }
    if (!RegExp(r'^\d+$').hasMatch(normFrac)) {
      return null;
    }
    return int.tryParse('$normInt$normFrac');
  }

  static bool _isMultiplier(String token) {
    final String t = token.toLowerCase();
    return t == 'x' || t == '*' || t == '@';
  }

  // ---------------------------------------------------------------------------
  // Entry point
  // ---------------------------------------------------------------------------

  ParsedReceipt parse(OcrRawResult raw) {
    // Both reconstructions are attempted and scored, because neither is
    // trustworthy on its own: geometry can be wrong if ML Kit returns useless
    // boxes, and text order is wrong for any real receipt. The score rewards a
    // printed total that matches the items, then item count.
    final List<ParsedReceipt> candidates = <ParsedReceipt>[];

    final List<_Row>? geometry = _rowsFromGeometry(raw.lines);
    if (geometry != null) {
      candidates.add(
        _parseRows(_mergeStackedCells(geometry), raw, 'geometri'),
      );
    }

    final List<_Row>? nearest = _rowsFromNearestName(raw.lines);
    if (nearest != null) {
      candidates.add(
        _parseRows(_mergeStackedCells(nearest), raw, 'kolom'),
      );
    }

    candidates.add(
      _parseRows(_mergeStackedCells(_rowsFromText(raw.lines)), raw, 'teks'),
    );

    candidates.sort((ParsedReceipt a, ParsedReceipt b) {
      final int byScore = scoreOf(b).compareTo(scoreOf(a));
      if (byScore != 0) {
        return byScore;
      }
      // Prefer geometry on a tie: it is the only reconstruction that respects
      // the receipt's table layout.
      return b.source == 'geometri' ? 1 : -1;
    });
    return candidates.first;
  }

  static final RegExp _taxWords = RegExp(
    // `pajak\s*ppn` menangani label yang tercetak menempel (`PAJAKPPN`,
    // `PAJAK PPN`) — bentuk ini umum di struk toko kue dan restoran.
    r'\b(ppn|pb1|pb\s*1|pajak\s*ppn|pajak|tax|vat|service\s*charge)\b',
    caseSensitive: false,
  );

  /// Whether [p] reconciles its parsed items against the printed total
  /// (accounting for discounts and tax).
  static bool reconciles(ParsedReceipt p) {
    if (!p.totalFromReceipt) {
      return false;
    }
    final int gap =
        (p.total + p.discountTotal - p.taxTotal - p.itemsTotal).abs();
    if (gap <= 100) {
      return true;
    }
    return (p.total + p.discountTotal - p.itemsTotal).abs() <= 100;
  }

  /// Ranks a parse result. The printed total is the strongest evidence that the
  /// rows were reconstructed correctly, so a receipt that adds up outranks one
  /// that merely found more lines.
  static int scoreOf(ParsedReceipt p) {
    int score = p.items.length * 10;
    if (p.totalFromReceipt) {
      score += 20;
      final int gap =
          (p.total + p.discountTotal - p.taxTotal - p.itemsTotal).abs();
      final int gapInclusive =
          (p.total + p.discountTotal - p.itemsTotal).abs();
      if (p.items.isNotEmpty) {
        if (gap <= 1 || gapInclusive <= 1) {
          score += 100;
        } else if (gap <= 100 || gapInclusive <= 100) {
          score += 10;
        }
      }
    }
    if (p.items.isEmpty) {
      score -= 50;
    }
    return score;
  }

  ParsedReceipt _parseRows(List<_Row> rows, OcrRawResult raw, String source) {
    final String store = _extractStore(rows);
    final DateTime? date = _extractDate(raw.fullText);
    final String payment = _extractPayment(rows);
    final int? printedTotal = _extractTotal(rows);
    final int discounts = _extractDiscounts(rows);
    final int taxes = _extractTax(rows);

    final List<_ItemDraft> drafts = <_ItemDraft>[];
    // Baris alamat toko sering berlanjut ke baris berikutnya yang hanya berisi
    // nama kota + kode pos (`KEBUMEN. 54330`). Tanpa konteks baris sebelumnya,
    // kode pos itu terbaca sebagai harga.
    bool previousWasAddress = false;
    for (final _Row row in rows) {
      // Item selalu muncul SEBELUM baris ringkasan (TOTAL, DPP, PPN,
      // pembayaran). Begitu baris ringkasan pertama muncul, baris berikutnya
      // bukan item lagi — berhenti. Ini mencegah baris DPP/PPN/TUNAI/KEMBALI
      // yang labelnya rusak OCR ikut terdeteksi sebagai item.
      if (_isSummaryRow(row.text)) {
        break;
      }
      final bool isAddress = _isAddressLine(row.text) ||
          (previousWasAddress && _isPostalContinuation(row.text));
      previousWasAddress = isAddress;
      if (isAddress) {
        continue;
      }
      final _ItemDraft? draft = _readItem(row);
      if (draft != null) {
        drafts.add(draft);
      }
    }

    // Reconciliation: choose the reading of each ambiguous row that makes the
    // items add up to the printed total (plus receipt-level discounts).
    final int? target = printedTotal == null ? null : printedTotal + discounts;
    _reconcile(drafts, target);

    final List<ParsedItem> items = <ParsedItem>[
      for (final _ItemDraft d in drafts)
        ParsedItem(
          name: d.name,
          qty: d.selected.qty,
          price: d.selected.unit,
          lineTotal: d.selected.lineTotal,
          confidence: d.confidence,
        ),
    ];

    final int itemsTotal =
        items.fold<int>(0, (int sum, ParsedItem i) => sum + i.subtotal);
    final List<String> warnings = <String>[];

    final int total;
    if (printedTotal != null) {
      total = printedTotal;
    } else {
      total = itemsTotal > discounts ? itemsTotal - discounts : itemsTotal;
      if (items.isNotEmpty) {
        warnings.add('Baris TOTAL tidak terbaca; total dihitung dari item.');
      }
    }

    if (items.isEmpty) {
      warnings.add('Tidak ada item yang terbaca dari struk.');
    } else if (printedTotal != null) {
      // Selisih wajar bukan hanya nol: PPN dicetak terpisah (total = item +
      // pajak) dan struk membulatkan rupiah (68.180 + 6.818 = 74.998 menjadi
      // 75.000). Ambang 100 rupiah sama dengan `reconciles()`.
      final int gapWithTax = (total + discounts - taxes - itemsTotal).abs();
      final int gapWithoutTax = (total + discounts - itemsTotal).abs();
      final int gap =
          gapWithTax < gapWithoutTax ? gapWithTax : gapWithoutTax;
      if (gap > 100) {
        warnings.add(
          'Total struk dan jumlah item berbeda $gap rupiah. '
          'Periksa harga item.',
        );
      }
    }

    final List<String> rowDump = <String>[
      for (final _Row row in rows)
        if (row.text.trim().isNotEmpty)
          '${row.text}   => ${_splitRow(row).numbers}',
    ];

    return ParsedReceipt(
      store: store,
      date: date,
      items: items,
      total: total,
      paymentMethod: payment,
      itemsTotal: itemsTotal,
      discountTotal: discounts,
      taxTotal: taxes,
      totalFromReceipt: printedTotal != null,
      source: source,
      rowDump: rowDump,
      warnings: warnings,
    );
  }

  // ---------------------------------------------------------------------------
  // Stage 1 — rebuild visual rows
  // ---------------------------------------------------------------------------

  /// Groups OCR cells into visual rows.
  ///
  /// ML Kit does **not** return a receipt in reading order: it emits text
  /// blocks, and on a receipt those blocks are the table's columns. The raw
  /// text therefore reads "all product names, then all quantities, then all
  /// prices", which is unusable on its own. The bounding boxes are the only
  /// link between a product and its numbers, so rows are rebuilt by clustering
  /// lines on their vertical centre and sorting each cluster left to right.
  List<_Row>? _rowsFromGeometry(List<OcrLine> lines) {
    if (lines.length < 3) {
      return null;
    }

    // Median line height is the natural unit of vertical tolerance: receipt
    // rows are about one line apart, and boxes on the same row rarely differ by
    // more than half a line.
    final List<double> heights = <double>[
      for (final OcrLine l in lines)
        if ((l.bottom - l.top).abs() > 0) (l.bottom - l.top).abs(),
    ]..sort();
    if (heights.isEmpty) {
      return null;
    }
    final double medianHeight = heights[heights.length ~/ 2];
    final double tolerance = math.max(medianHeight * 0.6, 1.0);

    final List<OcrLine> sorted = List<OcrLine>.of(lines)
      ..sort((OcrLine a, OcrLine b) {
        final int byY = a.centerY.compareTo(b.centerY);
        return byY != 0 ? byY : a.left.compareTo(b.left);
      });

    final List<List<OcrLine>> groups = <List<OcrLine>>[];
    for (final OcrLine line in sorted) {
      if (groups.isNotEmpty) {
        final List<OcrLine> current = groups.last;
        final double meanY = current
                .map((OcrLine l) => l.centerY)
                .reduce((double a, double b) => a + b) /
            current.length;
        if ((line.centerY - meanY).abs() <= tolerance) {
          current.add(line);
          continue;
        }
      }
      groups.add(<OcrLine>[line]);
    }

    return <_Row>[
      for (final List<OcrLine> group in groups)
        _Row(<_Cell>[
          for (final OcrLine line in (List<OcrLine>.of(group)
            ..sort((OcrLine a, OcrLine b) => a.left.compareTo(b.left))))
            _Cell(
              text: line.text,
              left: line.left,
              right: line.right,
              confidence: line.confidence,
            ),
        ]),
    ];
  }

  /// Pairs each numeric cell with the text line it belongs to using vertical
  /// proximity, without assuming the two columns have the same number of lines.
  ///
  /// This is the safety net for real ML Kit output. The recognizer returns the
  /// receipt as text blocks (one per column) and it merges cells it thinks are
  /// adjacent, so the quantity column may have two lines while the name column
  /// has five. Row clustering then produces ragged rows; anchoring on the text
  /// lines and attaching the nearest numbers on the right is immune to that.
  List<_Row>? _rowsFromNearestName(List<OcrLine> lines) {
    if (lines.length < 4) {
      return null;
    }

    bool isNumericLine(OcrLine line) {
      final _RowParts parts = _splitRow(
        _Row(<_Cell>[
          _Cell(text: line.text, left: line.left, right: line.right),
        ]),
      );
      final String withoutMultipliers =
          line.text.replaceAll(RegExp(r'[xX*@]'), '');
      return parts.numbers.isNotEmpty && !_hasLetters(withoutMultipliers);
    }

    final List<OcrLine> anchors =
        lines.where((OcrLine l) => !isNumericLine(l)).toList();
    final List<OcrLine> numbers =
        lines.where(isNumericLine).toList();
    if (anchors.isEmpty || numbers.isEmpty) {
      return null;
    }

    // Only meaningful when numbers actually sit to the right of the text, i.e.
    // the OCR output really is laid out as columns.
    final bool columnLayout = numbers.any(
      (OcrLine n) => anchors.any((OcrLine a) => n.left > a.left + 1),
    );
    if (!columnLayout) {
      return null;
    }

    final Map<OcrLine, List<OcrLine>> attached =
        <OcrLine, List<OcrLine>>{};
    for (final OcrLine number in numbers) {
      OcrLine? best;
      double bestDistance = double.infinity;
      for (final OcrLine anchor in anchors) {
        if (number.left <= anchor.left + 1) {
          continue;
        }
        final double distance = (number.centerY - anchor.centerY).abs();
        if (distance < bestDistance) {
          bestDistance = distance;
          best = anchor;
        }
      }
      if (best != null) {
        attached.putIfAbsent(best, () => <OcrLine>[]).add(number);
      }
    }

    return <_Row>[
      for (final OcrLine anchor in anchors)
        _Row(<_Cell>[
          _Cell(
            text: anchor.text,
            left: anchor.left,
            right: anchor.right,
            confidence: anchor.confidence,
          ),
          for (final OcrLine number in (attached[anchor] ?? <OcrLine>[])
            ..sort((OcrLine a, OcrLine b) => a.left.compareTo(b.left)))
            _Cell(
              text: number.text,
              left: number.left,
              right: number.right,
              confidence: number.confidence,
            ),
        ]),
    ];
  }

  List<_Row> _rowsFromText(List<OcrLine> lines) {
    return <_Row>[
      for (final OcrLine line in lines)
        _Row(<_Cell>[
          _Cell(
            text: line.text,
            left: line.left,
            right: line.right,
            confidence: line.confidence,
          ),
        ]),
    ];
  }

  /// Stitches rows that belong together but were emitted as separate lines.
  ///
  /// Two shapes are handled:
  ///
  /// ```
  /// 18,000          <- line total
  /// 4 4500          <- qty + unit
  /// S/ROTI KRIM...  <- name          (name below the numbers)
  /// ```
  ///
  /// and
  ///
  /// ```
  /// S/ROTI KRIM...  <- name
  /// 4 4500          <- qty + unit
  /// 18,000          <- line total    (numbers below the name)
  /// ```
  /// Token qty+pengali pada sub-baris bertumpuk (mis. `1x`, `2x`, `1K`, `1N`,
  /// `1S`, `TX`, `TI`, `TO`, `IN`, `IX`, `LX`) yang muncul sebelum harga pada
  /// format struk 2 baris.
  static int? _stackedQtyToken(String token) {
    final String t = token.trim().toUpperCase();
    if (t.length != 2) return null;
    if (RegExp(r'^[1-9][XKGNS*]$').hasMatch(t)) {
      return int.tryParse(t[0]);
    }
    if (RegExp(r'^[ILT][XKGION8*]$').hasMatch(t)) {
      return 1;
    }
    return null;
  }

  /// Format nominal bulat dengan pemisah ribuan titik (`12500` -> `12.500`)
  /// agar hasil normalisasi tidak terlihat seperti kode pos 5-digit di ujung
  /// baris (`_postalCode`).
  static String _formatThousands(int value) {
    final String digits = value.abs().toString();
    if (digits.length <= 3) return value < 0 ? '-$digits' : digits;
    final StringBuffer buf = StringBuffer();
    for (int i = 0; i < digits.length; i++) {
      if (i > 0 && (digits.length - i) % 3 == 0) {
        buf.write('.');
      }
      buf.write(digits[i]);
    }
    return value < 0 ? '-$buf' : buf.toString();
  }

  /// Normalisasi sub-baris bertumpuk berformat `qty x Rp harga [qty x Rp total]`,
  /// termasuk salah baca OCR pada `x`/`Rp` (mis. `1 X Rp 8.000 0 A.-.-.---`,
  /// `1 XRP 12.500--- 1 X RO 12.500`, `1 XRD3.200`, `- 2XRD4.500 -RO 9.0MM`,
  /// `- 1 N RD 3.500`, `- -1 IRD 8.000 1 X RO16.500`).
  String? _normalizeQtyRpStackedRow(String text) {
    final String s = text
        .replaceFirst(RegExp(r'^(?:[\s\-.,:;|]+|[Il|0O]\s+)+'), '')
        .trim();
    if (s.isEmpty) return null;

    // Harus diawali qty + pengali + penanda mata uang Rp/RO/RD/XRP/XRD/IRD.
    // Baris tanpa Rp (mis. `2 x 12.000 24.000`) dibiarkan ke jalur biasa.
    final RegExpMatch? head = RegExp(
      r'^([1-9]\d?)\s*(?:[xX*@N]\s*[rR][pP0OoDdAa89]\.?|[xX*@IA][rR][pP0OoDdAa89]\.?)',
    ).firstMatch(s);
    if (head == null) return null;

    final int? qty = int.tryParse(head.group(1)!);
    if (qty == null || qty <= 0 || qty > 99) return null;

    final String rest = s.substring(head.end);
    final List<String> words = rest
        .split(RegExp(r'[^A-Za-z0-9.,\-]+'))
        .where((String w) => w.isNotEmpty)
        .toList();
    final RegExp currencyOrMult = RegExp(
      r'^(?:[xX*@N]|[xX*@IA]?[rR][pP0OoDdAa89]\.?)$',
    );
    for (final String w in words) {
      if (currencyOrMult.hasMatch(w)) continue;
      if (RegExp(r'^[A-Za-z]{3,}$').hasMatch(w)) {
        return null;
      }
    }

    final String norm = s.replaceAllMapped(
      RegExp(r'([A-Za-z])(\d{1,3}[.,]\d{3})'),
      (Match m) => '${m.group(1)} ${m.group(2)}',
    );
    final List<String> toks = _joinSplitAmounts(
      norm.split(RegExp(r'\s+')).where((String t) => t.isNotEmpty).toList(),
    );
    final List<int> amounts = <int>[];
    for (final String tok in toks) {
      final String cleaned = tok.replaceAll(RegExp(r'\-+$'), '');
      final int? v = amountValue(cleaned);
      if (v != null && v.abs() >= 100) {
        amounts.add(v.abs());
      }
    }
    if (amounts.isEmpty) return null;
    if (amounts.length == 1) {
      return '$qty x ${_formatThousands(amounts.first)}';
    }
    return '$qty x ${_formatThousands(amounts.first)} '
        '${_formatThousands(amounts.last)}';
  }

  /// True bila baris adalah sub-baris kuantitas+harga bertumpuk
  /// (mis. `1x 8.000 8.000`, `TX 9.0.0 9.000`, `1K 10.000 10.CIUD`,
  /// `IN 5.000 5.000`, `15 5.0XD 5.000`, `TO 10.GUD0 10.0IND`, `TO 4.0IN 4.00`).
  /// Mengembalikan versi rapi (`1 x 8000 8000` atau `1 x 10000`) bila cocok,
  /// else `null`.
  String? _normalizeStackedQtyRow(String text) {
    final String? qtyRp = _normalizeQtyRpStackedRow(text);
    if (qtyRp != null) return qtyRp;

    final List<String> tokens = _joinSplitAmounts(
      text.split(RegExp(r'\s+')).where((String t) => t.isNotEmpty).toList(),
    );
    if (tokens.length < 2 || tokens.length > 5) return null;
    int? qty = _stackedQtyToken(tokens.first);
    bool digitMangledOneX = false;
    if (qty == null &&
        tokens.length >= 3 &&
        RegExp(r'^1[58]$').hasMatch(tokens.first)) {
      // OCR kadang membaca `1x` sebagai `15` atau `18` (`x` -> `5`/`8`).
      // Hanya diterima sebagai `qty=1` bila kolom harga punya token rusak
      // yang awalan ribuannya sama dengan harga valid di kolom satunya
      // (mis. `15 5.0XD 5.000`), sehingga qty asli `15 5.000 75.000` aman.
      qty = 1;
      digitMangledOneX = true;
    }
    if (qty == null) return null;
    // Jangan salah anggap baris nama produk ("IN MIE 5000", "TO GO 10000")
    // sebagai sub-baris kuantitas+harga.
    if (tokens.skip(1).any((String t) => RegExp(r'^[A-Za-z]{2,}$').hasMatch(t))) {
      return null;
    }
    final List<int> amounts = <int>[];
    final List<String> unparsed = <String>[];
    for (int i = 1; i < tokens.length; i++) {
      final int? v = amountValue(tokens[i]);
      if (v != null && v >= 100) {
        amounts.add(v);
      } else {
        unparsed.add(tokens[i]);
      }
    }
    if (digitMangledOneX) {
      if (amounts.length != 1 || unparsed.isEmpty) return null;
      final int thousands = amounts.first ~/ 1000;
      final bool prefixMatches = thousands >= 1 &&
          unparsed.any((String u) => u.startsWith('$thousands.'));
      if (!prefixMatches) return null;
      final String fmt = _formatThousands(amounts.first);
      return '1 x $fmt $fmt';
    }
    // Bila kedua kolom harga punya awalan ribuan identik tetapi nol di
    // belakangnya rusak OCR (mis. `TO 10.GUD0 10.0IND` atau `TO 4.0IN 4.00`),
    // pulihkan ribuan bulatnya hanya bila tidak ada digit 1-9 pada sufiks.
    if (amounts.isEmpty && tokens.length >= 3) {
      final RegExp corruptedThousands =
          RegExp(r'^(\d{1,3})[.,]([A-Za-z0\-]{2,4})$');
      final List<int> prefixes = <int>[];
      for (int i = 1; i < tokens.length; i++) {
        final RegExpMatch? m = corruptedThousands.firstMatch(tokens[i]);
        if (m == null) continue;
        final String suffix = m.group(2)!.toUpperCase();
        if (RegExp(r'[0ODUQ]').hasMatch(suffix)) {
          final int? p = int.tryParse(m.group(1)!);
          if (p != null && p >= 1 && p <= 999) {
            prefixes.add(p);
          }
        }
      }
      if (prefixes.length >= 2 &&
          prefixes.every((int p) => p == prefixes.first)) {
        final String fmt = _formatThousands(prefixes.first * 1000);
        return '$qty x $fmt $fmt';
      }
    }
    if (amounts.isEmpty) return null;
    if (amounts.length == 1) {
      return '$qty x ${_formatThousands(amounts.first)}';
    }
    int unit = amounts.first;
    final int lineTotal = amounts.last;
    if (qty == 1 &&
        unit != lineTotal &&
        lineTotal % 100 == 0 &&
        unit % 100 != 0 &&
        (unit - lineTotal).abs() < 1000) {
      unit = lineTotal;
    }
    return '$qty x ${_formatThousands(unit)} ${_formatThousands(lineTotal)}';
  }

  /// Token sampah yang bukan bagian nominal, mis. `--`, `-`, `|`, `+`.
  static final RegExp _artifactToken = RegExp(r'^[.\-|,:;+_=~\\/()\[\]]+$');

  /// Token yang seluruhnya berisi angka dan pemisah, termasuk nominal yang
  /// rusak OCR karena qty menempel di harga (`1.20.000` = `1` + `20.000`).
  static final RegExp _numericishToken = RegExp(r'^\d[\d.,:;+\-]*$');

  /// True when every non-multiplier token on the row is an amount (clean or
  /// OCR-mangled), e.g. `4 X 8O700 34O8OO`, or a stacked `1x <price> <total>`
  /// sub-line like `TI 8.000 8.000`.
  bool _isNumbersOnlyRow(String text) {
    if (_normalizeStackedQtyRow(text) != null) {
      return true;
    }
    final List<String> tokens = text
        .split(RegExp(r'\s+'))
        .where((String t) => t.isNotEmpty)
        .toList();
    bool hasAmount = false;
    for (final String token in tokens) {
      if (_isMultiplier(token) || _artifactToken.hasMatch(token)) {
        continue;
      }
      if (amountValue(token) == null && !_numericishToken.hasMatch(token)) {
        return false;
      }
      hasAmount = true;
    }
    return hasAmount;
  }

  List<_Row> _mergeStackedCells(List<_Row> rows) {
    final int n = rows.length;
    final List<bool> isName = List<bool>.filled(n, false);
    final List<bool> isNumbers = List<bool>.filled(n, false);

    for (int i = 0; i < n; i++) {
      final _RowParts parts = _splitRow(rows[i]);
      // `2 x 3.500` is a numbers-only row even though it contains the letter
      // `x`; a mangled amount like `8O700` also counts as a number.
      isNumbers[i] = _isNumbersOnlyRow(rows[i].text);
      isName[i] = parts.numbers.isEmpty &&
          _hasLetters(rows[i].text) &&
          !_noiseWords.hasMatch(rows[i].text) &&
          _looksLikeProductName(rows[i].text);
    }

    // Decide which numeric rows belong to which product name before emitting
    // anything, so a numeric row is never consumed by the wrong item.
    final List<int> owner = List<int>.filled(n, -1);
    for (int i = 0; i < n; i++) {
      if (!isName[i]) {
        continue;
      }

      // Numbers printed above the name belong to it only when the previous
      // item has not already claimed them. This handles both column orders:
      //   numbers / name  (Indomaret)   -> claim above
      //   name / numbers  (most others) -> claim below
      final List<int> before = <int>[];
      for (int j = i - 1; j >= 0 && j >= i - 2; j--) {
        if (!isNumbers[j] || owner[j] != -1) {
          break;
        }
        before.insert(0, j);
      }
      if (before.isNotEmpty) {
        for (final int j in before) {
          owner[j] = i;
        }
        continue;
      }

      for (int j = i + 1; j < n && j <= i + 2; j++) {
        if (!isNumbers[j] || owner[j] != -1) {
          break;
        }
        owner[j] = i;
      }
    }

    final List<_Row> out = <_Row>[];
    for (int i = 0; i < n; i++) {
      if (owner[i] != -1) {
        continue; // claimed by a product name
      }
      if (isName[i]) {
        final List<int> claimed = <int>[
          for (int j = 0; j < n; j++)
            if (owner[j] == i) j,
        ];
        if (claimed.isNotEmpty) {
          // Keep the product name first: `_splitRow` reads the trailing
          // numbers, so numbers printed above the name move after it.
          final StringBuffer text = StringBuffer(rows[i].text);
          for (final int j in claimed) {
            final String sub = _normalizeStackedQtyRow(rows[j].text) ?? rows[j].text;
            text.write(' $sub');
          }
          out.add(_Row(<_Cell>[
            _Cell(
              text: text.toString().trim(),
              left: 0,
              right: 0,
              confidence: rows[i].confidence,
            ),
          ]));
          continue;
        }
      }
      out.add(rows[i]);
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Stage 2 — split a row into name tokens and trailing numbers
  // ---------------------------------------------------------------------------

  /// Repairs amounts that ML Kit split at the thousands separator.
  ///
  /// On real receipts the recognizer frequently emits `18,` + `000`, `8,` +
  /// `500` or `(1,` + `300)` as separate tokens, especially when the column is
  /// narrow. Joining them back is essential: read on their own, `8,` becomes
  /// `8` and `500` becomes `500`, which silently corrupts the line total.
  List<String> _joinSplitAmounts(List<String> tokens) {
    final List<String> out = <String>[];
    final RegExp threeDigits = RegExp(r'^\d{3}[.,;:)\]]*$');
    final RegExp startsWithDotDigits = RegExp(r'^[.]\d{3}');

    for (int i = 0; i < tokens.length; i++) {
      final String token = tokens[i];
      final bool endsWithSeparator = RegExp(r'[.,]$').hasMatch(token);
      if (endsWithSeparator && i + 1 < tokens.length) {
        final String next = tokens[i + 1];
        // `18,` + `000`  -> `18,000`;  `(1,` + `300)` -> `(1,300)`
        if (threeDigits.hasMatch(next)) {
          out.add('$token$next');
          i++;
          continue;
        }
        // `8,` + `500` where the next token carries trailing punctuation.
        if (RegExp(r'^\d{3}$').hasMatch(next)) {
          out.add('$token$next');
          i++;
          continue;
        }
      }

      // `18` + `.000` -> `18.000` — OCR splits at the Indonesian thousands
      // separator (dot) when the dot begins a new token.
      if (i + 1 < tokens.length &&
          RegExp(r'^\d{1,3}$').hasMatch(token) &&
          startsWithDotDigits.hasMatch(tokens[i + 1])) {
        out.add('$token${tokens[i + 1]}');
        i++;
        continue;
      }

      // `18` + `.` + `000` -> `18.000` — isolated separator token between digits.
      if (i + 2 < tokens.length &&
          RegExp(r'^\d{1,3}$').hasMatch(token) &&
          (tokens[i + 1] == '.' || tokens[i + 1] == ',') &&
          threeDigits.hasMatch(tokens[i + 2])) {
        out.add('$token.${tokens[i + 2]}');
        i += 2;
        continue;
      }

      // `69` + `O` + `300` -> `69.300` — OCR membaca pemisah ribuan (titik)
      // sebagai huruf/simbol (O, +, M) sehingga nominal pecah jadi 3 token.
      // Gabungkan kembali dengan titik di posisi pemisah.
      if (i + 2 < tokens.length &&
          RegExp(r'^\d{1,3}$').hasMatch(token) &&
          RegExp(r'^[OoMm+]{1,2}$').hasMatch(tokens[i + 1]) &&
          RegExp(r'^\d{1,3}$').hasMatch(tokens[i + 2])) {
        out.add('$token.${tokens[i + 2]}');
        i += 2;
        continue;
      }

      // `34` + `0300` -> `34.300` — OCR menambah nol di depan bagian ribuan
      // (mis. "300" jadi "0300") sehingga nominal pecah jadi 2 token.
      // Gabungkan: buang nol terdepan token kedua, sisipkan titik.
      if (i + 1 < tokens.length &&
          RegExp(r'^\d{1,3}$').hasMatch(token) &&
          RegExp(r'^0\d{3}$').hasMatch(tokens[i + 1])) {
        out.add('$token.${tokens[i + 1].substring(1)}');
        i++;
        continue;
      }

      out.add(token);
    }
    return out;
  }

  _RowParts _splitRow(_Row row) {
    final List<String> tokens = _joinSplitAmounts(
      row.text
          .split(RegExp(r'\s+'))
          .where((String t) => t.isNotEmpty)
          .toList(),
    );

    // Buang artefak tepi kanan tunggal (mis. `I`, `|`, `/`, `.`) yang muncul
    // sesudah angka harga (`8.500 I`) agar pemindaian dari kanan tidak berhenti.
    while (tokens.length >= 2 &&
        RegExp(r'^[I|l/\\.,\-]+$').hasMatch(tokens.last) &&
        amountValue(tokens[tokens.length - 2]) != null) {
      tokens.removeLast();
    }

    // Harga dalam kurung `(Rp 10.235)` sering dibaca OCR 42-kelas menjadi
    // `GRP 10.2350` / `IRP 10.235D` karena `(` -> G/I/C/L dan `)` -> 0/O/D/J.
    // Bila token tepat di kiri nominal adalah penanda `(Rp` rusak tsb, buang
    // karakter kurung tutup yang menempel di ujung angka.
    if (tokens.length >= 2 &&
        RegExp(r'^[gcil(\[]rp\.?$', caseSensitive: false)
            .hasMatch(tokens[tokens.length - 2])) {
      final String cleanedLast =
          tokens.last.replaceAll(RegExp(r'\.{2,}[\-.,:;]*$'), '');
      final RegExpMatch? m =
          RegExp(r'^(\d{1,3}[.,]\d{3})[0ODJ]$').firstMatch(cleanedLast);
      if (m != null) {
        tokens[tokens.length - 1] = m.group(1)!;
      }
    }

    // Bila token paling kanan adalah nominal rusak OCR (mis. `22.96.0`,
    // `19.0GAO`) tepat sesudah harga valid di kolom sebelah kirinya
    // (`1 22.900`, `1 19.000`), buang token rusak tsb agar pemindaian dari
    // kanan tidak langsung berhenti dan tetap membaca qty + harga validnya.
    if (tokens.length >= 2 && amountValue(tokens.last) == null) {
      final int? prevVal = amountValue(tokens[tokens.length - 2]);
      final RegExpMatch? mangledRight =
          RegExp(r'^(\d{1,3})[.,][A-Za-z0-9.\-]{2,6}$').firstMatch(tokens.last);
      if (prevVal != null && prevVal >= 100 && mangledRight != null) {
        final int? prefix = int.tryParse(mangledRight.group(1)!);
        final bool sameThousands = prefix != null && prevVal ~/ 1000 == prefix;
        final bool hasQtyBefore = tokens.length >= 3 &&
            amountValue(tokens[tokens.length - 3]) != null;
        if (sameThousands || hasQtyBefore) {
          tokens.removeLast();
        }
      }
    }

    // Bila kolom harga satuan di tengah rusak OCR (mis. `1 3.4450. 3.400`,
    // `1 3.400G 3.400`), sementara qty di kirinya dan total baris di kanannya
    // valid serta awalan ribuannya cocok, buang token rusak tsb agar tidak
    // ikut masuk ke nama produk dan qty tetap terbaca.
    if (tokens.length >= 3 && amountValue(tokens[tokens.length - 2]) == null) {
      final int? rightVal = amountValue(tokens.last);
      final int? qtyVal = amountValue(tokens[tokens.length - 3]);
      final RegExpMatch? mangledMid = RegExp(
        r'^(\d{1,3})[.,][A-Za-z0-9.\-]{2,6}$',
      ).firstMatch(tokens[tokens.length - 2]);
      if (rightVal != null &&
          rightVal >= 100 &&
          qtyVal != null &&
          qtyVal > 0 &&
          qtyVal <= 99 &&
          rightVal % qtyVal == 0 &&
          mangledMid != null) {
        final int? prefix = int.tryParse(mangledMid.group(1)!);
        if (prefix != null && (rightVal ~/ qtyVal) ~/ 1000 == prefix) {
          tokens.removeAt(tokens.length - 2);
        }
      }
    }

    // Scan from the right for the trailing numeric block.
    bool hasMultiplier = false;
    int cut = tokens.length;
    while (cut > 0) {
      final String token = tokens[cut - 1];
      if (amountValue(token) != null) {
        cut--;
        continue;
      }
      if (_isMultiplier(token) && cut < tokens.length) {
        hasMultiplier = true;
        cut--;
        continue;
      }
      break;
    }

    // Positions of the amount tokens inside the numeric block.
    final List<int> amountPositions = <int>[];
    for (int i = cut; i < tokens.length; i++) {
      if (amountValue(tokens[i]) != null) {
        amountPositions.add(i);
      }
    }

    // A lone small integer is far more likely to be part of the product name
    // ("ROKOK MILD 16", "TELUR 1 KG") than a price.
    if (amountPositions.length == 1 && !hasMultiplier) {
      final String token = tokens[amountPositions.first];
      final int value = amountValue(token)!;
      // Parenthesised/minus values are discounts, never part of a name.
      if (value > 0 &&
          value < 1000 &&
          !token.contains(RegExp(r'[.,()\-]'))) {
        amountPositions.clear();
        cut = tokens.length;
      }
    }

    // Only the last three numbers are `qty`, `unit` and `line total`. Anything
    // before them belongs to the product name, e.g. the `225` in
    // "FF LOW FAT VAN 225 1 5200 5,200".
    if (amountPositions.length > 3) {
      cut = amountPositions[amountPositions.length - 3];
    }

    // Three numbers that do not multiply out usually mean the first one is a
    // pack size rather than a quantity: "FF LOW FAT VAN 225 5200 5,200". A real
    // quantity is small (receipts rarely sell 100+ units), so a value above 99
    // in that position is folded back into the name.
    if (amountPositions.length == 3 && !hasMultiplier) {
      final int a = amountValue(tokens[amountPositions[0]])!;
      final int b = amountValue(tokens[amountPositions[1]])!;
      final int c = amountValue(tokens[amountPositions[2]])!;
      final bool multiplies = a * b == c || b * c == a || a * c == b;
      if (!multiplies && a > 99 && a < 1000 && c >= 1000) {
        cut = amountPositions[0] + 1;
      }
    }

    final List<int> numbers = <int>[
      for (int i = cut; i < tokens.length; i++)
        if (amountValue(tokens[i]) case final int v) v,
    ];

    final List<String> nameTokens = tokens
        .sublist(0, cut)
        .where((String t) => t.trim().isNotEmpty)
        .toList();
    // Qty yang menempel di sel nama (`-1 FL XMAS 30 OR`) bukan bagian nama.
    // Hanya dibuang bila didahului artefak OCR (titik/strip/pipa), supaya nama
    // produk yang memang diawali angka ("2 IN 1 SHAMPOO") tidak terpotong.
    if (nameTokens.length >= 2 &&
        RegExp(r'^[.\-|,:;]+\d{1,2}$').hasMatch(nameTokens.first) &&
        RegExp(r'^[A-Za-z]').hasMatch(nameTokens[1])) {
      nameTokens.removeAt(0);
    }
    // Nominal rusak karena qty menempel ke harga (`1.20.000`, `2.8.500`) tidak
    // boleh tertinggal di ujung nama barang.
    while (nameTokens.length >= 2 &&
        RegExp(r'^\d{1,3}[.,]\d{1,3}[.,]\d{3}$').hasMatch(nameTokens.last)) {
      nameTokens.removeLast();
    }
    while (nameTokens.isNotEmpty &&
        RegExp(
          r'^(?:[gcil(\[]?rp)\.?$',
          caseSensitive: false,
        ).hasMatch(nameTokens.last)) {
      nameTokens.removeLast();
    }

    return _RowParts(
      name: _cleanName(nameTokens.join(' ')),
      numbers: numbers,
      hasMultiplier: hasMultiplier,
    );
  }

  // ---------------------------------------------------------------------------
  // Stage 3 — interpret a row as an item
  // ---------------------------------------------------------------------------

  _ItemDraft? _readItem(_Row row) {
    final _RowParts parts = _splitRow(row);
    if (parts.numbers.isEmpty || parts.name.isEmpty) {
      return null;
    }
    if (_isNonItemRow(row.text)) {
      return null;
    }
    if (!_looksLikeProductName(parts.name)) {
      return null;
    }

    final List<_ItemCandidate> candidates =
        _candidates(parts.numbers, parts.hasMultiplier);
    if (candidates.isEmpty) {
      return null;
    }
    // Harga negatif adalah diskon, retur, atau baris yang salah baca — bukan
    // barang yang dibeli. Nominal sangat kecil (< Rp 50) juga hampir selalu
    // noise OCR (mis. `... 1 1` jadi Rp 1), kecuali kantong plastik Indomaret.
    final String upperName = parts.name.toUpperCase();
    final bool allowTinyBag =
        upperName.contains('PLASTIK') || upperName.contains('KANTONG');
    final List<_ItemCandidate> purchasable = <_ItemCandidate>[
      for (final _ItemCandidate candidate in candidates)
        if (candidate.lineTotal > 0 &&
            candidate.unit > 0 &&
            (allowTinyBag || candidate.lineTotal >= 50))
          candidate,
    ];
    if (purchasable.isEmpty) {
      return null;
    }
    return _ItemDraft(parts.name, purchasable, confidence: row.confidence);
  }

  /// Every plausible `(qty, unit, lineTotal)` reading of the trailing numbers.
  ///
  /// The first candidate is the most likely one; the rest exist so
  /// [_reconcile] can switch to a different column order when the receipt
  /// total proves it.
  List<_ItemCandidate> _candidates(List<int> numbers, bool hasMultiplier) {
    if (numbers.isEmpty) {
      return const <_ItemCandidate>[];
    }

    // Keep only the last three numbers; anything earlier belongs to the name.
    final List<int> nums = numbers.length > 3
        ? numbers.sublist(numbers.length - 3)
        : numbers;

    if (nums.length >= 3) {
      final int a = nums[nums.length - 3];
      final int b = nums[nums.length - 2];
      final int c = nums[nums.length - 1];
      final List<_ItemCandidate> out = <_ItemCandidate>[];

      // `qty x unit total` — the explicit multiplier settles the order.
      if (hasMultiplier && a > 0 && a <= 999 && b >= 0) {
        out.add(_ItemCandidate(qty: a, unit: b, lineTotal: c));
      }
      // `qty unit total`
      if (a > 0 && a <= 999 && a * b == c) {
        out.add(_ItemCandidate(qty: a, unit: b, lineTotal: c));
      }
      // `qty unit- total` — tanda `-` nyasar di ujung harga satuan (mis.
      // `1 15.900- 15.900`) sementara total barisnya positif dan cocok.
      if (a > 0 && a <= 999 && b < 0 && c > 0 && a * (-b) == c) {
        out.add(_ItemCandidate(qty: a, unit: -b, lineTotal: c));
      }
      // `total qty unit` (Indomaret prints the line total above the name)
      if (b > 0 && b <= 999 && b * c == a) {
        out.add(_ItemCandidate(qty: b, unit: c, lineTotal: a));
      }
      // `qty total unit`
      if (a > 0 && a <= 999 && a * c == b) {
        out.add(_ItemCandidate(qty: a, unit: c, lineTotal: b));
      }
      // As printed, even if it does not multiply out (line-level discount).
      if (a > 0 && a <= 999 && c > 0) {
        out.add(_ItemCandidate(qty: a, unit: b, lineTotal: c));
      }
      return _dedupe(out);
    }

    if (nums.length == 2) {
      final int a = nums[0];
      final int b = nums[1];
      final List<_ItemCandidate> out = <_ItemCandidate>[];

      // `qty lineTotal` — receipts print the line total, so when it divides
      // evenly the first number is the quantity.
      if (a > 0 && a <= 99 && b % a == 0 && b ~/ a >= 100) {
        out.add(_ItemCandidate(qty: a, unit: b ~/ a, lineTotal: b));
      }
      // `qty unit`
      if (a > 0 && a <= 99) {
        out.add(_ItemCandidate(qty: a, unit: b, lineTotal: a * b));
      }
      // `unit total`
      if (a > 0 && b > 0 && b % a == 0 && b ~/ a <= 99) {
        out.add(_ItemCandidate(qty: b ~/ a, unit: a, lineTotal: b));
      }
      return _dedupe(out);
    }

    // Single amount: one unit at that price.
    return <_ItemCandidate>[
      _ItemCandidate(qty: 1, unit: nums.first, lineTotal: nums.first),
    ];
  }

  List<_ItemCandidate> _dedupe(List<_ItemCandidate> candidates) {
    final List<_ItemCandidate> out = <_ItemCandidate>[];
    final Set<String> seen = <String>{};
    for (final _ItemCandidate c in candidates) {
      if (c.qty <= 0 || c.unit < 0 || c.lineTotal < 0) {
        continue;
      }
      final String key = '${c.qty}:${c.unit}:${c.lineTotal}';
      if (seen.add(key)) {
        out.add(c);
      }
    }
    return out;
  }

  /// Picks, for each ambiguous row, the reading that brings the item sum
  /// closest to the receipt's own total. Two passes are enough to settle
  /// interacting choices.
  void _reconcile(List<_ItemDraft> drafts, int? target) {
    if (target == null || drafts.isEmpty) {
      return;
    }
    int sum() => drafts.fold<int>(0, (int s, _ItemDraft d) => s + d.selected.subtotal);

    for (int pass = 0; pass < 2; pass++) {
      for (final _ItemDraft draft in drafts) {
        if (draft.candidates.length < 2) {
          continue;
        }
        final int current = sum();
        int bestIndex = draft.index;
        int bestDiff = (current - target).abs();
        for (int i = 0; i < draft.candidates.length; i++) {
          if (i == draft.index) {
            continue;
          }
          final int candidateSum =
              current - draft.selected.subtotal + draft.candidates[i].subtotal;
          final int diff = (candidateSum - target).abs();
          if (diff < bestDiff) {
            bestDiff = diff;
            bestIndex = i;
          }
        }
        draft.index = bestIndex;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 4 — totals, discounts, payment
  // ---------------------------------------------------------------------------

  /// Finds the printed total.
  ///
  /// Searched from the bottom up, preferring `GRAND TOTAL` and skipping
  /// `SUB TOTAL`, because receipts print subtotals above the final total.
  int? _extractTotal(List<_Row> rows) {
    int? best;
    int bestRank = -1;

    for (int i = rows.length - 1; i >= 0; i--) {
      final _Row row = rows[i];
      final String text = row.text;
      if (!_hasTotalKeyword(text) ||
          _subtotalWords.hasMatch(text) ||
          _itemCountWords.hasMatch(text) ||
          _changeWords.hasMatch(text)) {
        continue;
      }
      if (_paymentWords.hasMatch(text)) {
        continue;
      }
      final int rank = _totalRank(text);
      final int? value = _valueForLabel(rows, i);
      if (value == null || value <= 0) {
        continue;
      }
      // On Indonesian receipts, a monetary total in Rupiah is never under 100
      // (products are almost always >= 500 IDR). Small values are item counts.
      if (value < 100) {
        continue;
      }
      if (rank > bestRank ||
          (rank == bestRank && (best == null || value > best))) {
        best = value;
        bestRank = rank;
      }
    }
    // Pembulatan: struk Indomaret kadang mencetak subtotal (TOTAL) lalu baris
    // PEMBULATAN, dan TOTAL akhirnya = subtotal + pembulatan. Bila baris TOTAL
    // akhir tidak terbaca (rusak OCR), rekonstruksi dari subtotal + pembulatan.
    // (Diskon TIDAK dikurangkan di sini: pada struk yang TOTAL-nya sudah final,
    // mengurangkan diskon akan meleset. Pembulatan aman karena nilainya kecil
    // dan hanya ada bila memang dicetak.)
    final int? pembulatan = _pembulatanValue(rows);
    if (pembulatan != null && best != null && (best + pembulatan) >= 100) {
      best = best + pembulatan;
    }

    // Fallback & koreksi: nominal pembayaran non-tunai (DEBIT/QRIS/dst) SAMA
    // dengan total belanja. Jadi bila baris TOTAL tidak terbaca, ATAU nilainya
    // meleset jauh dari nominal pembayaran (tanda TOTAL rusak oleh OCR), pakai
    // nominal pembayaran yang lebih bisa diandalkan.
    final int? payVal = _paymentValue(rows);
    if (payVal != null) {
      if (best == null || (best - payVal).abs() > 100) {
        best = payVal;
      }
    }
    return best;
  }

  /// Nilai baris PEMBULATAN (pembulatan rupiah), bila ada.
  int? _pembulatanValue(List<_Row> rows) {
    for (final _Row row in rows) {
      if (row.text.toUpperCase().contains('PEMBULAT') ||
          row.text.toUpperCase().contains('PEMBULATAN')) {
        final _RowParts parts = _splitRow(row);
        if (parts.numbers.isNotEmpty) {
          return parts.numbers.last;
        }
      }
    }
    return null;
  }

  /// Nominal pada baris pembayaran non-tunai (DEBIT, QRIS, dst).
  ///
  /// Pembayaran non-tunai membayarkan persis total belanja (tidak ada
  /// kembalian), jadi nominalnya adalah total. Dipakai sebagai fallback saat
  /// baris TOTAL rusak oleh OCR. Tunai/CASH dikecualikan karena nominalnya
  /// bisa lebih besar dari total (uang yang diserahkan, bukan total).
  int? _paymentValue(List<_Row> rows) {
    final RegExp nonCash = RegExp(
      r'\b(debit|kredit|qris|gopay|go-?pay|ovo|dana|shopeepay|linkaja|'
      r'bca|mandiri|bri|bni|cimb|permata)\b',
      caseSensitive: false,
    );
    for (int i = rows.length - 1; i >= 0; i--) {
      final String text = rows[i].text;
      if (!nonCash.hasMatch(text)) {
        continue;
      }
      if (_changeWords.hasMatch(text) || _totalWords.hasMatch(text)) {
        continue;
      }
      final _RowParts parts = _splitRow(rows[i]);
      if (parts.numbers.isNotEmpty) {
        final int v = parts.numbers.last;
        if (v >= 100) {
          return v;
        }
      }
    }
    return null;
  }

  int _totalRank(String text) {
    final String t = text.toLowerCase();
    if (t.contains('grand')) {
      return 4;
    }
    if (t.contains('total bayar') ||
        t.contains('total akhir') ||
        t.contains('total belanja') ||
        t.contains('total tagihan') ||
        t.contains('total pembelian') ||
        t.contains('total harga')) {
      return 3;
    }
    if (t.contains('total')) {
      return 2;
    }
    if (t.contains('jumlah') || t.contains('tagihan')) {
      return 1;
    }
    return 0;
  }

  /// Apakah baris ini mengandung kata "total" — baik yang terbaca bersih
  /// (`TOTAL`) maupun yang rusak oleh OCR (`TKDTAL`, `TOTA-L`, `TCDTAL`, dst).
  ///
  /// OCR sering merusak label TOTAL (hurufnya tebal & kecil), sehingga regex
  /// persis saja tidak cukup. Kami terima kata yang jarak editnya <= 2 dari
  /// "TOTAL" atau "JUMLAH", dengan panjang yang masuk akal (4-8 huruf).
  bool _hasTotalKeyword(String text) {
    if (_totalWords.hasMatch(text)) {
      return true;
    }
    for (final String raw in text.toUpperCase().split(RegExp(r'[^A-Z]+'))) {
      final String w = raw;
      if (w.length < 4 || w.length > 8) {
        continue;
      }
      // TOTAL harus diawali T, JUMLAH diawali J. Ini penting agar nama produk
      // yang kebetulan dekat secara jarak edit (mis. "BOTOL" jarak 2 dari
      // "TOTAL") tidak ikut dianggap baris total.
      if (w.startsWith('T') && _editDistance(w, 'TOTAL') <= 2) {
        return true;
      }
      if (w.startsWith('J') && _editDistance(w, 'JUMLAH') <= 2) {
        return true;
      }
    }
    return false;
  }

  /// Apakah baris ini baris non-item (total, DPP, PPN, pembayaran, nomor toko,
  /// dst)?
  ///
  /// OCR merusak LABEL baris-baris ini (DPP->`D+DP`, PPN->`P&DLO`,
  /// TUNAI->`TKWNAI`), sehingga regex persis saja tidak cukup. Kami hanya
  /// memeriksa KATA PERTAMA (label) baris — bukan semua kata — agar nama
  /// produk yang kebetulan mengandung kata mirip tidak ikut terfilter. Label
  /// yang jarak editnya <= 2 dari kata kunci non-item dianggap baris non-item.
  /// True bila [text] adalah baris alamat/kontak toko, bukan barang.
  ///
  /// Struk Indonesia mencetak alamat lengkap di bawah nama toko. Baris alamat
  /// sering berakhir dengan kode pos lima digit yang lalu terbaca sebagai
  /// harga, mis. `KEBUMEN. 54330` menjadi barang seharga 54.330. Syarat
  /// tambahan "minimal dua kata berhuruf" menjaga harga lima digit tanpa
  /// pemisah (`SARI ROTI 12500`) tetap dianggap harga.
  bool _isAddressLine(String text) {
    final String t = text.trim();
    if (t.isEmpty) {
      return false;
    }
    if (_addressWords.hasMatch(t)) {
      return true;
    }
    if (_phoneNumber.hasMatch(t)) {
      return true;
    }
    if (!_postalCode.hasMatch(t)) {
      return false;
    }
    final int words = RegExp(r'[A-Za-z]{2,}').allMatches(t).length;
    return words >= 2;
  }

  /// Baris lanjutan alamat: berakhir dengan kode pos lima digit dan masih
  /// memuat nama tempat (`KEBUMEN. 54330`).
  bool _isPostalContinuation(String text) {
    final String t = text.trim();
    return _postalCode.hasMatch(t) && RegExp(r'[A-Za-z]{2,}').hasMatch(t);
  }

  /// True bila baris memiliki struktur item 3 angka (`qty unit total` dengan
  /// `qty * unit == total`), mis. `SAORI S L.HTH23 1 3.400 3.400`. Baris seperti
  /// ini adalah produk yang dibeli, sehingga kecocokan fuzzy longgar pada kata
  /// pertama (mis. `SAORI` ≈ `STORE`, `DAIA` ≈ `DANA`) tidak boleh menolaknya.
  bool _hasItemArithmetic(String text) {
    final _RowParts parts = _splitRow(
      _Row(<_Cell>[_Cell(text: text, left: 0, right: 0)]),
    );
    if (parts.numbers.length < 3) return false;
    final int n = parts.numbers.length;
    final int a = parts.numbers[n - 3];
    final int b = parts.numbers[n - 2];
    final int c = parts.numbers[n - 1];
    return a > 0 && a <= 99 && b >= 100 && a * b == c;
  }

  /// Ambang jarak edit fuzzy untuk label non-item/ringkasan.
  /// - <= 4 huruf (DANA, CASH, OVO, QRIS, TAX): hanya cocok persis (0),
  ///   kecuali DPP/PPN (1) — mencegah `DAIA` cocok `DANA`.
  /// - 5 huruf (STORE, TUNAI, DEBIT, KASIR, GOPAY): maks jarak 1 — mencegah
  ///   `SAORI` cocok `STORE`.
  /// - >= 6 huruf (KEMBALI, SHOPEEPAY, PEMBULATAN, dst): maks jarak 2.
  static int _fuzzyLabelThreshold(String key) {
    if (key == 'DPP' || key == 'PPN') return 1;
    if (key.length <= 4) return 0;
    if (key.length == 5) return 1;
    return 2;
  }

  bool _isNonItemRow(String text) {
    if (_isAddressLine(text)) {
      return true;
    }
    if (_noiseWords.hasMatch(text) || _totalWords.hasMatch(text)) {
      return true;
    }
    if (_hasTotalKeyword(text)) {
      return true;
    }
    final String first = text.toUpperCase().split(RegExp(r'\s+')).first;
    final String label = first.replaceAll(RegExp(r'[^A-Z]'), '');
    if (label.length < 3 || label.length > 9) {
      return false;
    }
    final bool hasItemMath = _hasItemArithmetic(text);
    const List<String> keys = <String>[
      'DPP', 'PPN', 'PAJAK', 'TAX', 'TUNAI', 'CASH', 'DEBIT', 'KREDIT',
      'QRIS', 'GOPAY', 'SHOPEEPAY', 'KEMBALI', 'DISKON', 'POTONGAN',
      'PEMBULATAN', 'SUBTOTAL', 'STORE', 'KASIR',
    ];
    for (final String k in keys) {
      if (label == k) {
        return true;
      }
      if (hasItemMath) continue;
      final int maxEdit = _fuzzyLabelThreshold(k);
      if (maxEdit > 0 &&
          label.length >= k.length - 1 &&
          label.length <= k.length + 2 &&
          _editDistance(label, k) <= maxEdit) {
        return true;
      }
    }
    return false;
  }

  /// Apakah baris ini baris ringkasan (TOTAL, SUBTOTAL, DPP, PPN, pembayaran,
  /// kembalian, pembulatan)? Baris ringkasan menandai AKHIR daftar item —
  /// setelah baris ini, tidak ada item lagi. Dipakai untuk menghentikan
  /// deteksi item agar baris DPP/PPN/TUNAI/KEMBALI yang labelnya rusak OCR
  /// tidak ikut terdeteksi sebagai item.
  bool _isSummaryRow(String text) {
    // Baris header kolom "ITEM ... TOTAL" tidak punya nilai angka; itu BUKAN
    // baris ringkasan (ia muncul SEBELUM item). Baris ringkasan selalu punya
    // nilai (total, DPP, PPN, pembayaran).
    if (!RegExp(r'\d').hasMatch(text)) {
      return false;
    }
    if (_hasTotalKeyword(text) ||
        _subtotalWords.hasMatch(text) ||
        _savingsSummary.hasMatch(text)) {
      return true;
    }
    final String first = text.toUpperCase().split(RegExp(r'\s+')).first;
    final String label = first.replaceAll(RegExp(r'[^A-Z]'), '');
    if (label.length < 3 || label.length > 9) {
      return false;
    }
    final bool hasItemMath = _hasItemArithmetic(text);
    // Catatan: DISKON / DISC / POTONGAN sengaja TIDAK dimasukkan ke sini
    // karena pada struk Alfamart/Alfamidi baris diskon per-item (`Disc. -4,800`)
    // muncul DI TENGAH daftar barang. Jika masuk ke summary, loop berhenti dini
    // dan barang-barang di bawahnya hilang. Baris diskon tetap disaring oleh
    // `_isNonItemRow` dan dihitung oleh `_extractDiscounts`.
    const List<String> keys = <String>[
      'DPP', 'PPN', 'PAJAK', 'TAX', 'TUNAI', 'CASH', 'DEBIT', 'KREDIT',
      'QRIS', 'GOPAY', 'OVO', 'DANA', 'SHOPEEPAY', 'KEMBALI', 'KEMBALIAN',
      'PEMBULATAN', 'SUBTOTAL', 'JUMLAH', 'TAGIHAN',
    ];
    for (final String k in keys) {
      if (label == k) {
        return true;
      }
      if (hasItemMath) continue;
      final int maxEdit = _fuzzyLabelThreshold(k);
      if (maxEdit > 0 &&
          label.length >= k.length - 1 &&
          label.length <= k.length + 2 &&
          _editDistance(label, k) <= maxEdit) {
        return true;
      }
    }
    if (hasItemMath) return false;
    // Bentuk TOTAL yang rusak berat oleh OCR (TKDTAL, TK9TAL, TKDTAXZ, dst)
    // selalu diawali TK/TC (T + K/C) dan panjang 5-7 huruf. Nama produk
    // diawali TE/TR/TO dst, jadi tidak ikut cocok.
    if (label.length >= 5 && label.length <= 7) {
      if (label.startsWith('TK') || label.startsWith('TC')) {
        return true;
      }
    }
    // Bentuk DPP yang rusak (DFJP, DPID, dst): harus diawali DP/DF, bukan
    // sembarang kata berawalan D (agar produk seperti DAIA/DOVE atau baris
    // `Disc. -4,800` di tengah struk tidak menghentikan parsing item).
    if (label.length >= 3 &&
        label.length <= 4 &&
        (label.startsWith('DP') || label.startsWith('DF'))) {
      return true;
    }
    return false;
  }

  /// Jarak Levenshtein (untuk pencocokan kata yang rusak oleh OCR).
  static int _editDistance(String a, String b) {
    if (a == b) return 0;
    if (a.isEmpty) return b.length;
    if (b.isEmpty) return a.length;
    List<int> prev = List<int>.generate(b.length + 1, (int i) => i);
    for (int i = 1; i <= a.length; i++) {
      List<int> cur = <int>[i];
      for (int j = 1; j <= b.length; j++) {
        cur.add(<int>[
          prev[j] + 1,
          cur[j - 1] + 1,
          prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1),
        ].reduce((int x, int y) => x < y ? x : y));
      }
      prev = cur;
    }
    return prev[b.length];
  }

  /// Sum of all discount lines, as a positive number.
  int _extractDiscounts(List<_Row> rows) {
    int total = 0;
    bool inSummary = false;
    for (int i = 0; i < rows.length; i++) {
      final _Row row = rows[i];
      if (!inSummary && _isSummaryRow(row.text)) {
        inSummary = true;
      }
      if (_totalWords.hasMatch(row.text) ||
          _hasTotalKeyword(row.text) ||
          _savingsSummary.hasMatch(row.text)) {
        continue;
      }
      if (_discountWords.hasMatch(row.text)) {
        final int? value = _valueForLabel(rows, i);
        if (value != null) {
          total += value.abs();
        }
        continue;
      }
      // Diskon per-item di tengah daftar belanja yang label `Disc.`-nya rusak
      // OCR (mis. `IT.SC. -4.800`, `D1.SC. -5.900`): satu nominal negatif
      // bertanda `-` di depan atau `(...)` dengan nilai <= -100 dan label
      // pendek.
      if (!inSummary && !_isAddressLine(row.text)) {
        final _RowParts parts = _splitRow(row);
        if (parts.numbers.length == 1 &&
            parts.numbers.first <= -100 &&
            parts.name.length <= 12 &&
            _hasLeadingNegativeToken(row.text)) {
          total += parts.numbers.first.abs();
        }
      }
    }
    return total;
  }

  /// True bila token angka paling kanan bertanda negatif di depan (`-4.800`)
  /// atau dalam kurung (`(1,300)`), bukan tanda minus nyasar di belakang
  /// (`15.900-`).
  bool _hasLeadingNegativeToken(String text) {
    final List<String> tokens = text
        .trim()
        .split(RegExp(r'\s+'))
        .where((String t) => t.isNotEmpty)
        .toList();
    for (int i = tokens.length - 1; i >= 0; i--) {
      final String t = tokens[i];
      if (amountValue(t) != null) {
        final String stripped = t
            .replaceAll(RegExp(r'^r[p0od89]\.?', caseSensitive: false), '')
            .trim();
        return stripped.startsWith('-') ||
            (stripped.startsWith('(') && stripped.endsWith(')'));
      }
      if (!RegExp(r'^[I|l/\\.,\-]+$').hasMatch(t)) {
        break;
      }
    }
    return false;
  }

  /// Sum of explicit tax lines (`PPN`, `PB1`, `TAX`) as a positive number.
  int _extractTax(List<_Row> rows) {
    int total = 0;
    for (int i = 0; i < rows.length; i++) {
      final _Row row = rows[i];
      if (!_taxWords.hasMatch(row.text) ||
          _totalWords.hasMatch(row.text) ||
          _hasTotalKeyword(row.text)) {
        continue;
      }
      // Strip percentage tokens like `11%` so the tax rate is not read as Rp.
      final String cleaned =
          row.text.replaceAll(RegExp(r'\b\d+(?:[.,]\d+)?\s*%'), ' ');
      final _Row stripped = _Row(<_Cell>[_Cell(text: cleaned, left: 0, right: 0)]);
      final _RowParts parts = _splitRow(stripped);
      if (parts.numbers.isNotEmpty) {
        final int v = parts.numbers.last.abs();
        if (v >= 50) {
          total += v;
        }
      }
    }
    return total;
  }

  /// The amount belonging to a label row: the right-most number on the row, or
  /// the first number on the next row when OCR split the label from its value.
  int? _valueForLabel(List<_Row> rows, int index) {
    final _RowParts parts = _splitRow(rows[index]);
    if (parts.numbers.isNotEmpty) {
      return parts.numbers.last;
    }
    // "TOTAL :" on one line, "33,900" on the next.
    for (int j = index + 1; j < rows.length && j <= index + 2; j++) {
      final _RowParts next = _splitRow(rows[j]);
      if (next.numbers.isEmpty) {
        if (rows[j].text.trim().isEmpty) {
          continue;
        }
        return null;
      }
      if (_hasLetters(rows[j].text)) {
        return null;
      }
      return next.numbers.first;
    }
    return null;
  }

  String _extractPayment(List<_Row> rows) {
    for (int i = rows.length - 1; i >= 0; i--) {
      final RegExpMatch? m = _paymentWords.firstMatch(rows[i].text);
      if (m == null) {
        continue;
      }
      return _normalizePayment(m.group(1)!);
    }
    return 'Tunai';
  }

  String _normalizePayment(String raw) {
    switch (raw.toLowerCase().replaceAll('-', '')) {
      case 'cash':
        return 'Tunai';
      case 'gopay':
        return 'GoPay';
      case 'ovo':
        return 'OVO';
      case 'dana':
        return 'DANA';
      case 'qris':
        return 'QRIS';
      case 'shopeepay':
        return 'ShopeePay';
      case 'linkaja':
        return 'LinkAja';
      default:
        final String t = raw.trim();
        return t.isEmpty ? 'Tunai' : t[0].toUpperCase() + t.substring(1).toLowerCase();
    }
  }

  // ---------------------------------------------------------------------------
  // Store
  // ---------------------------------------------------------------------------

  String _extractStore(List<_Row> rows) {
    final String haystack =
        rows.map((_Row r) => r.text).join(' ').toLowerCase();
    for (final String merchant in _knownMerchants) {
      if (haystack.contains(merchant)) {
        return _titleCase(merchant);
      }
    }
    // OCR mangles merchant names in footers ("INDOMAREMBALI", "ALFAMART" with
    // a dropped letter). Match on the distinctive stem instead of the full
    // name so the store is still recognised.
    for (final MapEntry<String, String> alias in _merchantStems.entries) {
      if (haystack.contains(alias.key)) {
        return alias.value;
      }
    }

    bool previousWasAddress = false;
    for (final _Row row in rows.take(6)) {
      final String t = row.text.trim();
      final bool isAddress = _isAddressLine(t) ||
          (previousWasAddress && _isPostalContinuation(t));
      previousWasAddress = isAddress;
      if (t.length < 3 || t.length > 40) {
        continue;
      }
      if (_nonStoreLine.hasMatch(t) || _datePattern.hasMatch(t)) {
        continue;
      }
      if (isAddress) {
        continue;
      }
      if (_noiseWords.hasMatch(t) || _paymentWords.hasMatch(t)) {
        continue;
      }
      // Baris barang berakhir dengan harga; nama toko tidak.
      if (RegExp(r'\d{3,}\s*$').hasMatch(t)) {
        continue;
      }
      if (_digitRatio(t) > 0.4) {
        continue;
      }
      final String letters = t.replaceAll(RegExp(r'[^A-Za-z]'), '');
      if (letters.length >= 3) {
        return _titleCase(t);
      }
    }
    return 'Struk Tanpa Nama';
  }

  double _digitRatio(String s) {
    if (s.isEmpty) {
      return 0;
    }
    return s.replaceAll(RegExp(r'[^0-9]'), '').length / s.length;
  }

  String _titleCase(String s) {
    return s
        .toLowerCase()
        .split(' ')
        .map((String w) =>
            w.isEmpty ? w : '${w[0].toUpperCase()}${w.substring(1)}')
        .join(' ');
  }

  // ---------------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------------

  bool _hasLetters(String text) => RegExp(r'[A-Za-z]').hasMatch(text);

  /// True when [name] plausibly is a product name rather than metadata.
  ///
  /// The leading character is not required to be a letter: OCR routinely reads
  /// `S/ROTI` as `5/ROTI`. The letter ratio is what rejects register lines such
  /// as `2.0. 31 914115/ALIA MU/01`.
  ///
  /// Thresholds are intentionally lenient (≥ 2 letters, ≥ 30% letter ratio)
  /// because minimarket receipts abbreviate aggressively (`GG FLT 12`,
  /// `FF LW FAT 225`), so the product name often contains more digits and
  /// symbols than letters.
  bool _looksLikeProductName(String name) {
    final String t = name.trim();
    if (t.isEmpty) {
      return false;
    }
    final int letters = t.replaceAll(RegExp(r'[^A-Za-z]'), '').length;
    if (letters < 2) {
      return false;
    }
    return letters / t.length >= 0.3;
  }

  String _cleanName(String s) {
    return s
        .replaceAll(RegExp(r'[\s.\-:*]+$'), '')
        .replaceAll(RegExp(r'^\s*[.\-,:;|]+\s*'), '')
        .replaceFirst(RegExp(r'^[Il|0O]\s+(?=\d+[.)]\s)'), '')
        .replaceAll(RegExp(r'^\s*\d+[.)]\s*'), '')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();
  }

  // ---------------------------------------------------------------------------
  // Date
  // ---------------------------------------------------------------------------

  static final RegExp _datePattern = RegExp(
    r'(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})',
  );

  static final RegExp _timePattern = RegExp(r'(\d{1,2})[:.](\d{2})');

  /// Colon-separated time, preferred over [_timePattern] because a dotted date
  /// (`14.09.16`) also looks like `hh.mm`.
  static final RegExp _timeColon = RegExp(r'(\d{1,2}):(\d{2})');

  /// Matches a plausible date: `dd/mm/yyyy`, `dd-mm-yy`, `dd.mm.yy` or
  /// `yyyy-mm-dd`. Tolerates stray spaces around separators (`13/09/ 2026`)
  /// and uses `(?!\d)` so it does not fire inside an NPWP.
  static final RegExp _dateCandidate = RegExp(
    r'(?<!\d)(\d{1,4})\s*([/\-.])\s*(\d{1,2})\s*([/\-.])\s*(\d{1,4})(?!\d)',
  );

  static final RegExp _dateNoise = RegExp(
    r'\b(npwp|telp|tel|phone|hp|no\.?\s*(telp|hp)|fax)\b',
    caseSensitive: false,
  );

  DateTime? _extractDate(String fullText) {
    _DateParts? date;
    String? dateLine;
    for (final String line in fullText.split('\n')) {
      if (_dateNoise.hasMatch(line)) {
        continue;
      }
      date = _parseDateCandidate(line);
      if (date != null) {
        dateLine = line;
        break;
      }
    }
    date ??= _parseDateCandidate(fullText);
    if (date == null) {
      return null;
    }

    int hour = 0;
    int minute = 0;
    final String timeSource = dateLine ?? fullText;
    final RegExpMatch? t =
        _timeColon.firstMatch(timeSource) ?? _timePattern.firstMatch(timeSource);
    if (t != null) {
      hour = int.tryParse(t.group(1)!) ?? 0;
      minute = int.tryParse(t.group(2)!) ?? 0;
      if (hour > 23 || minute > 59) {
        hour = 0;
        minute = 0;
      }
    }
    try {
      return DateTime(date.year, date.month, date.day, hour, minute);
    } catch (_) {
      return null;
    }
  }

  _DateParts? _parseDateCandidate(String text) {
    for (final RegExpMatch m in _dateCandidate.allMatches(text)) {
      final int a = int.parse(m.group(1)!);
      final String sep1 = m.group(2)!;
      final String sep2 = m.group(4)!;
      final int c = int.parse(m.group(5)!);

      // Titik hanya boleh berpasangan dengan titik; `/` dan `-` boleh campur
      // karena OCR sering menukar keduanya (mis. `25-10/2023`).
      if ((sep1 == '.') != (sep2 == '.')) {
        continue;
      }

      int day;
      int month;
      int year;

      if (a > 31) {
        if (a < 1900 || a > 2100) {
          continue;
        }
        year = a;
        month = int.parse(m.group(3)!);
        day = c;
      } else {
        if (c < 100) {
          year = 2000 + c;
        } else if (c >= 1900 && c <= 2100) {
          year = c;
        } else {
          continue;
        }
        day = a;
        month = int.parse(m.group(3)!);
      }

      // Dotted dates are common (`14.09.16`), but a dotted number is also how
      // amounts are written, so only accept shapes that cannot be an amount.
      if (sep1 == '.') {
        final bool isDmy = m.group(1)!.length <= 2 &&
            m.group(3)!.length == 2 &&
            (m.group(5)!.length == 2 || m.group(5)!.length == 4);
        final bool isYmd = m.group(1)!.length == 4 &&
            m.group(3)!.length == 2 &&
            m.group(5)!.length == 2;
        if (!isDmy && !isYmd) {
          continue;
        }
      }

      if (month < 1 || month > 12 || day < 1 || day > 31) {
        continue;
      }
      // OCR sering membaca `19` sebagai `34`. Tahun masa depan berarti tanggal
      // itu salah baca, bukan tanggal struk yang sebenarnya.
      if (year > DateTime.now().year) {
        continue;
      }
      return _DateParts(year: year, month: month, day: day);
    }
    return null;
  }
}

/// A row split into its product name and its trailing numbers.
class _RowParts {
  const _RowParts({
    required this.name,
    required this.numbers,
    required this.hasMultiplier,
  });

  final String name;
  final List<int> numbers;
  final bool hasMultiplier;
}
