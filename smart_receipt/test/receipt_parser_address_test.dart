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

  test('harga dalam kurung (Rp XX.XXX) -> GRP/IRP XX.XXX0 dan NO TRANSAKSI tidak jadi item', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      '..ISCOK .CO...',
      'INDOMARET',
      'JL H.R. RASUNA SARI KAV. X-2.',
      'JAKARTA SEIATAN',
      'TG1.. 25-10/2023  18..35..40',
      'NO TRANSAKSI..  7739921',
      'KASIR SARI',
      '1. INDOMIE GORENG 5S GRP  15.5000',
      '2. SARI ROTI COKLAT IRP  6.8000',
      '3. AQUA 600M1 GRP  3.2000',
      '. 4. TELUR AYAM 1KG GRP  28.9000',
      '.-. 5. SABUN LIFEBUOY GRP  18.7500',
      '6. UITRA MIIK COKLAT 1L GRP 19.9000...-.',
      'SUB TOTAL.. RO 93.050 I-',
      'PPN 11%.. RO  10.235',
      'TOTAL Rp  103.285',
      '-..2 TRIMMAI.. PRD  110.000',
      '-... KEMBATIAN.. RO  6.715',
      'TERIMA KASIH',
      'NPWP.. 01.234.567.8-091.000',
    ]));

    expect(p.store, 'Indomaret');
    expect(p.date, isNotNull);
    expect(p.date!.year, 2023);
    expect(p.date!.month, 10);
    expect(p.date!.day, 25);
    expect(p.items, hasLength(6));
    expect(
      p.items.map((ParsedItem i) => i.name).toList(),
      <String>[
        'INDOMIE GORENG 5S',
        'SARI ROTI COKLAT',
        'AQUA 600M1',
        'TELUR AYAM 1KG',
        'SABUN LIFEBUOY',
        'UITRA MIIK COKLAT 1L',
      ],
    );
    expect(
      p.items.map((ParsedItem i) => i.lineTotal).toList(),
      <int>[15500, 6800, 3200, 28900, 18750, 19900],
    );
    expect(p.itemsTotal, 93050);
    expect(p.total, 103285);
  });

  test('sub-baris 1 x Rp / 2XRD / 1 XRP dan SOOBTOTAL/SUSTOTAL tidak jadi item', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'JL MEIATI L. 12A. JAKARTA.I',
      'A0. TRANS.. 1234567890 I I',
      'KASIR BULDI SANTOSO. I',
      '1. IROOPMIE GORENG SPC',
      '1 XRD3.200',
      '2. TEH BOTOO SOTO ROTAK',
      '- 2XRD4.500 -RO 9.0MM',
      '.... 3. INDOMARET AIR MINERALE 600M1-',
      '0 1 X RD  3.500',
      'I 4. ROTI IN-DMNARET COKLAT',
      'I 1 X Rp 8.000 1 X RO  16.500',
      '6. CHITATO SAPI PANGGANG-',
      '1 XRP 12.500--- 1 X RO  12.500',
      'SOOTOTAL.. RO  52.700',
      'PPN 11%.. RO  5.270',
      'TOTAL Rp -  57.970',
      'TUNAI RD  100.000',
      'KEMBALI RD  42.030',
      'OONO.O.INDOMIARET.CKD.IKI....',
    ]));

    expect(p.store, 'Indomaret');
    expect(p.total, 57970);
    expect(p.items, hasLength(5));
    expect(
      p.items.map((ParsedItem i) => i.name).toList(),
      <String>[
        'IROOPMIE GORENG SPC',
        'TEH BOTOO SOTO ROTAK',
        'INDOMARET AIR MINERALE 600M1',
        'ROTI IN-DMNARET COKLAT',
        'CHITATO SAPI PANGGANG',
      ],
    );
    expect(
      p.items.map((ParsedItem i) => i.lineTotal).toList(),
      <int>[3200, 9000, 3500, 16500, 12500],
    );
    expect(p.items[1].qty, 2);
    expect(p.items[1].price, 4500);
    expect(p.items.any((ParsedItem i) => i.name.contains('SOOBTOTAL')), isFalse);
    expect(p.items.any((ParsedItem i) => i.name.contains('TRANS')), isFalse);
  });

  test('sub-baris DX 2.000 2.000 dan OM 9.0N 9.0.0 tergabung penuh 6/6 item = 38.000', () {
    final ParsedReceipt p = parser.parse(_raw(<String>[
      'ALFAMART JOSIA',
      'JL KEUNAIGAN',
      'JOSIA',
      '08897082739',
      '18.7.2024 08..49.281',
      'CIMORY',
      'DX  2.000 2.000',
      'CIMORY HARETNUT',
      'OM 9.0N  9.0.0',
      'FRESTEA KA00',
      'IX  8.000 8.000',
      'ICE CREAM AICE',
      'TX  5.000 5.000',
      'KANRTER',
      'IX  10.000 10.000',
      'LE MINERALE',
      'IX  4.000 4.000',
      'TOTAI Rp  38.000',
      'TUKI Rp  38.000',
      'LUNAS',
      'KASIR.. SINTA',
      'TERIMA KASIH',
    ]));

    expect(p.store, 'Alfamart');
    expect(p.total, 38000);
    expect(p.itemsTotal, 38000);
    expect(p.items, hasLength(6));
    expect(
      p.items.map((ParsedItem i) => i.name).toList(),
      <String>[
        'CIMORY',
        'CIMORY HARETNUT',
        'FRESTEA KA00',
        'ICE CREAM AICE',
        'KANRTER',
        'LE MINERALE',
      ],
    );
    expect(
      p.items.map((ParsedItem i) => i.lineTotal).toList(),
      <int>[2000, 9000, 8000, 5000, 10000, 4000],
    );
  });
}
