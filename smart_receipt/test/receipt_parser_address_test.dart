/// Regresi: baris alamat/kontak toko tidak boleh menjadi barang atau nama toko.
///
/// Struk minimarket Indonesia mencetak alamat lengkap tepat di bawah nama
/// toko, misalnya:
///
///     INDOMARET PESONA ANGGREK
///     KEBUMEN 0 0287386631
///     JL. PEMUDA. KEL.KEBUMEN. KEC.KEBUMEN. KAB.
///     KEBUMEN. 54330
///     TEH GLS LESS.SGR 350   2   3800   6.200
///
/// Kode pos lima digit di ujung baris alamat terbaca sebagai harga, sehingga
/// alamat muncul sebagai barang seharga 54.330. Baris alamat juga sering
/// terpilih sebagai nama toko karena nama merchant gagal dikenali OCR.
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

  test('baris alamat dengan kode pos bukan barang', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'INDOMARET PESONA ANGGREK',
      'KEBUMEN 0 0287386631',
      'JL. PEMUDA. KEL.KEBUMEN. KEC.KEBUMEN. KAB.',
      'KEBUMEN. 54330',
      'TEH GLS LESS.SGR 350 2 3800 6.200',
      'TOTAL 3.800',
    ]));

    expect(p.items, hasLength(1));
    expect(p.items.single.name.toUpperCase(), contains('TEH'));
    expect(p.total, 3800);
  });

  test('NPWP, telepon, dan RT/RW bukan barang', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'ALFAMART CINERE',
      'NPWP 01.234.567.8-901.000',
      'TELP 021-5551234',
      'RT. 04 RW. 02 KEL. CINERE',
      'SARI ROTI 4500',
      'TOTAL 4.500',
    ]));

    expect(p.items, hasLength(1));
    expect(p.items.single.name.toUpperCase(), contains('SARI'));
    expect(p.total, 4500);
  });

  test('nama toko dipilih dari baris merchant, bukan alamat', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'JL. PEMUDA NO 12',
      'ALFAMART CINERE',
      'KEC. CINERE KAB. DEPOK 16511',
      'SARI ROTI 4500',
      'TOTAL 4.500',
    ]));

    expect(p.store.toUpperCase(), contains('ALFAMART'));
    expect(p.store.toUpperCase(), isNot(contains('JL.')));
  });

  test('baris barang tidak pernah menjadi nama toko', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'KEBUMEN 0 0287386631',
      'JL. PEMUDA. KEL.KEBUMEN. KEC.KEBUMEN. KAB.',
      'KEBUMEN. 54330',
      'TEH GLS LESS.SGR 350 2 3800 6.200',
      'TOTAL 3.800',
    ]));

    expect(p.store.toUpperCase(), isNot(contains('TEH')));
    expect(p.store.toUpperCase(), isNot(contains('3800')));
    expect(p.store, isNot(contains('54330')));
  });

  test('diskon per-item di tengah struk Alfamidi tidak menghentikan parsing item', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'ALFAMIDI KAMPUNG UTAN 2',
      'SOFTIES DSHPE5S 1 15.900 15.900',
      'DISC. -4.800',
      'SAORI S L.HTH23 1 3.400 3.400',
      'NAPOLEON HS STR 1 22.900 22.900',
      'DISC. -5.900',
      'INDFD BGK 335ML 1 19.000 19.000',
      'DISC. -1.200',
      'TOTAL ITEM 4 61.200',
      'TOTAL DISC. 11.900',
      'TOTAL BELANJA 49.300',
      'TUNAI 100.000',
    ]));

    expect(p.items, hasLength(4));
    expect(p.items.map((ParsedItem i) => i.lineTotal).toList(),
        <int>[15900, 3400, 22900, 19000]);
    expect(p.discountTotal, 11900);
    expect(p.total, 49300);
  });

  test('produk berawalan huruf D (DAIA/DOVE) tidak dianggap baris DPP', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'ALFAMART SIDOMORO',
      'DAIA DETERJEN 800G 1 18.500 18.500',
      'DOVE SHAMPO 160ML 1 24.000 24.000',
      'TOTAL BELANJA 42.500',
      'DPP 38.288',
      'PPN 4.212',
    ]));

    expect(p.items, hasLength(2));
    expect(p.items[0].name.toUpperCase(), contains('DAIA'));
    expect(p.items[1].name.toUpperCase(), contains('DOVE'));
    expect(p.total, 42500);
  });

  test('format 2-baris 1x/TX/TI/TO/IN/1K dan RO38.000 terbaca lengkap tanpa Rp 1 noise', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'ALFAMART JOODA',
      'CIMORY',
      'IN 2-.00 2.000',
      'CIMORY RARETNUT',
      'TX 9.040 9.000',
      'FRESTEA RA40',
      'TI 8.000 8.000',
      'ICE CREA. AICE',
      'IN 5.000 5.000',
      'KATIRTER',
      'TO 10.GUD0 10.0IND',
      'LE MINERALE',
      'TO 4.000 4.00',
      'TOTAI RO38.000',
      'NN-....1.-I.3.2.8NAI PRID1363.0MID10 1 1',
    ]));

    expect(p.store, 'Alfamart');
    expect(p.total, 38000);
    expect(p.itemsTotal, 38000);
    expect(p.items, hasLength(6));
    expect(
      p.items.map((ParsedItem i) => i.lineTotal).toList(),
      <int>[2000, 9000, 8000, 5000, 10000, 4000],
    );
    expect(p.items[1].price, 9000);
  });

  test('format 2-baris dengan 15/TO 4.0IN 4.00 dan nama toko OIFAMART/AIFAMART terbaca utuh', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'OIFAMART JOGJA',
      'CIMORY',
      'IN 2.000 2.5N',
      'CIMORY IARET.IT',
      'TO 9.0N 9.000',
      'FRESTEA RA4.',
      'IN 8.000 8.00',
      'ICE CREAS ADA',
      '15 5.0XD 5.000',
      'KANRTER',
      'TX 10.CID0 10.0IND',
      'LE MINERALE',
      'TO 4.0IN 4.00',
      'TOTAI RO38.000',
    ]));

    expect(p.store, 'Alfamart');
    expect(p.total, 38000);
    expect(p.itemsTotal, 38000);
    expect(p.items, hasLength(6));
    expect(
      p.items.map((ParsedItem i) => i.lineTotal).toList(),
      <int>[2000, 9000, 8000, 5000, 10000, 4000],
    );
  });

  test('harga kolom kanan rusak (22.96.0, 19.0GAO) dan minus nyasar (15.900-) tidak membuang item', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'ALFAMIDI KAMPUNIT.C.O IVITAN 2',
      'KACANG UTARA 2IKPU21',
      'GRL..WR S.9OPRATMTA.N RT.0005 RW. 09',
      'KRITIK & SA.R-AN..1500C-/O-.9.ALFACA.-.6L-AMU.CO.IO',
      'WA/SMS.. 08111C.-.%.0888',
      'SZ.GTIES DS..IPEC.S 1 15.900- 15.900',
      'IT.SC. -4.800',
      'SAORI S L.HTA23 1 3.4450. 3.400',
      'NAPOLEON HS SIR 1 22.900 22.96.0',
      'D1.SC. -5.900',
      '-IN..5.NTD OR9K 3-JSM2. 1 19.000 19.0GAO',
      'DISC -1.200',
      'T-OT-DI ITE.T+. 4 61.20-.N',
      'TI0..T-A-I.. BETANJ-.-A-.. 49.364NO',
    ]));

    expect(p.store, 'Alfamidi');
    expect(p.items, hasLength(4));
    expect(
      p.items.map((ParsedItem i) => i.lineTotal).toList(),
      <int>[15900, 3400, 22900, 19000],
    );
    expect(p.items[1].name, 'SAORI S L.HTA23');
    expect(p.itemsTotal, 61200);
    expect(p.discountTotal, 11900);
    expect(p.total, 49300);
  });
}
