/// Regresi: angka pada struk nyata sering keluar dari OCR dengan sisa tanda
/// baca di ujungnya (`10.500.11.`, `4.700...`, `500.`, `15.500.T.`).
///
/// Sebelum perbaikan, parser memeriksa token dari kanan lalu BERHENTI di token
/// kotor pertama. Akibatnya angka bersih di sebelah kirinya tidak pernah
/// terbaca, `items` menjadi kosong, dan Daftar Item di aplikasi kosong
/// walaupun teks OCR-nya jelas mengandung harga.
library;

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
  final ReceiptParser parser = ReceiptParser();

  group('amountValue menerima sisa tanda baca OCR', () {
    test('titik di ujung angka', () {
      expect(parser.amountValue('500.'), 500);
      expect(parser.amountValue('4.700...'), 4700);
      expect(parser.amountValue('10.500'), 10500);
    });

    test('sisa titik + huruf setelah nominal', () {
      expect(parser.amountValue('10.500.11.'), 10500);
      expect(parser.amountValue('15.500.T.'), 15500);
    });

    test('sampah tanpa angka tetap bukan angka', () {
      expect(parser.amountValue('+I.'), isNull);
      expect(parser.amountValue('200.11'), isNull);
      expect(parser.amountValue('0287386631'), isNull);
    });

    test('angka kecil di dalam nama produk tidak menjadi harga', () {
      // "ROTI 5." harus tetap dianggap nama, bukan harga 5 rupiah.
      expect(parser.amountValue('5.'), isNull);
    });
  });

  group('baris item nyata dari struk', () {
    test('baris dengan sisa titik di ujung nominal', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        '..RBM CSN VP S&S 20 T  10.500 10.500.11.',
        '.. ALFA TIS FRZ 50 T  4.700 4.700...',
      ]));

      expect(p.items, hasLength(2));
      expect(p.items[0].subtotal, 10500);
      expect(p.items[1].subtotal, 4700);
    });

    test('baris dengan qty dan harga yang dipisah sampah', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'KC. BANDUNG L  1  200  200.11',
      ]));

      expect(p.items, hasLength(1));
      expect(p.items.single.qty, 1);
      expect(p.items.single.price, 200);
      expect(p.items.single.subtotal, 200);
    });

    test('sampah "+I." setelah nominal tidak membatalkan baris', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'COCA ITE.T. 3 15.400 +I.',
      ]));

      expect(p.items, hasLength(1));
      expect(p.items.single.price, 15400);
    });

    test('baris pembayaran tetap bukan item', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'TEH 4500',
        'TUNAO. 15.500.T.',
      ]));

      expect(p.items, hasLength(1));
      expect(p.items.single.name.toUpperCase(), contains('TEH'));
    });
  });

  group('dua angka tercetak tidak diubah menjadi tiga', () {
    test('qty + nominal: nominal adalah line total, bukan harga satuan', () {
      // Regresi dari struk nyata: `COCA ITE.T. 3 15.400` hanya mencetak dua
      // angka. Parser lama mengalikannya menjadi 3 x 15.400 = 46.200 — angka
      // yang tidak pernah dicetak printer, dan membuat total struk meledak.
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'COCA ITE.T. 3 15.400 +I.',
      ]));

      expect(p.items, hasLength(1));
      expect(p.items.single.qty, 1);
      expect(p.items.single.price, 15400);
      expect(p.items.single.subtotal, 15400);
    });

    test('nominal yang habis dibagi tetap dibaca sebagai qty x harga', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'TEH GLS 3 12.000',
      ]));

      expect(p.items.single.qty, 3);
      expect(p.items.single.price, 4000);
      expect(p.items.single.subtotal, 12000);
    });

    test('tanda x eksplisit tetap dikalikan', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'TEH GLS 2 x 3.500',
      ]));

      expect(p.items.single.qty, 2);
      expect(p.items.single.price, 3500);
      expect(p.items.single.subtotal, 7000);
    });
  });

  group('tidak mengorbankan perilaku lama', () {
    test('telepon dan NPWP bukan barang', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        '080291659013.1',
        'NPPP-- OT.478.787.3-428.000.T',
        'TEH 4500',
      ]));

      expect(p.items, hasLength(1));
      expect(p.items.single.name.toUpperCase(), contains('TEH'));
    });

    test('kode barang bukan barang', () {
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'KODE UN.BK.. OA4E887E.BC.I',
        'TEH 4500',
      ]));

      expect(p.items, hasLength(1));
      expect(p.items.single.name.toUpperCase(), contains('TEH'));
    });

    test('angka kecil di ujung nama tidak menjadi harga', () {
      // `16` pada "ROKOK MILD 16" adalah ukuran batang, bukan harga. Baris itu
      // tidak punya harga sama sekali, jadi tidak boleh menjadi item.
      final ParsedReceipt p = parser.parse(_raw(<String>[
        'ROKOK MILD 16',
        'TEH 4500',
      ]));

      expect(p.items, hasLength(1));
      expect(p.items.single.name.toUpperCase(), contains('TEH'));
    });
  });
}
