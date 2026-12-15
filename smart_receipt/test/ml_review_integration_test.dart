import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';

import 'package:smart_receipt/ml/item_classifier.dart';
import 'package:smart_receipt/ml/suggested_category.dart';
import 'package:smart_receipt/models/categories.dart';
import 'package:smart_receipt/models/receipt_model.dart' as db;
import 'package:smart_receipt/screens/review_transaction.dart';
import 'package:smart_receipt/widgets/app_widgets.dart';

import 'support/model_assets.dart';

/// Aset dibaca sekali: model 1,8 MB, jadi mendekode ulang per test hanya
/// memperlambat suite.
late Map<String, dynamic> _catalog;
late Map<String, dynamic> _rules;

Map<String, dynamic> _readJson(String path) =>
    jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;

/// Memuat classifier dari aset yang dikirim, sama seperti aplikasi saat startup.
Future<ItemClassifier> _classifier() {
  return loadShippedClassifier(catalogJson: _catalog, rulesJson: _rules);
}

/// Classifier yang menghitung berapa kali [classify] dipanggil.
///
/// Dipakai untuk membuktikan debounce benar-benar menunda klasifikasi dan bahwa
/// menutup sheet membatalkan timer yang masih tertunda.
class _CountingClassifier extends ItemClassifier {
  int classifyCalls = 0;

  @override
  Future<ItemPrediction> classify(String rawText) async {
    classifyCalls++;
    return super.classify(rawText);
  }
}

Future<_CountingClassifier> _countingClassifier() async {
  final _CountingClassifier c = _CountingClassifier();
  await c.loadFromBytes(
    contractBytes: shippedContractBytes(),
    tfliteBytes: shippedTfliteBytes(),
    catalogJson: _catalog,
    rulesJson: _rules,
  );
  return c;
}

/// Receipt tanpa item, sehingga satu-satunya chip kategori di layar adalah
/// chip di dalam sheet item — pencarian teks tidak ambigu.
db.Receipt _emptyReceipt() {
  final DateTime stamp = DateTime(2026, 9, 13, 19, 14);
  return db.Receipt(
    storeName: 'Indomaret',
    transactionDate: stamp,
    totalAmount: 0,
    taxAmount: 0,
    subtotal: 0,
    paymentMethod: 'Tunai',
    status: 'saved',
    createdAt: stamp,
    transactions: const <db.Transaction>[],
  );
}

/// Receipt dengan satu item, untuk menguji mode edit.
db.Receipt _receiptWithItem() {
  final DateTime stamp = DateTime(2026, 9, 13, 19, 14);
  return db.Receipt(
    storeName: 'Indomaret',
    transactionDate: stamp,
    totalAmount: 3500,
    taxAmount: 0,
    subtotal: 3500,
    paymentMethod: 'Tunai',
    status: 'saved',
    createdAt: stamp,
    transactions: <db.Transaction>[
      db.Transaction(
        receiptId: 0,
        categoryId: 2,
        itemName: 'Teh Kotak',
        quantity: 1,
        unitPrice: 3500,
        totalPrice: 3500,
        discount: 0,
        createdAt: stamp,
      ),
    ],
  );
}

/// Menampilkan layar edit transaksi dengan [receipt].
///
/// [classifier] null berarti provider tidak dipasang sama sekali, meniru route
/// atau test yang tidak membawa classifier.
Future<void> _pumpReview(
  WidgetTester tester,
  ItemClassifier? classifier,
  db.Receipt receipt,
) async {
  final Widget screen = ReviewTransactionScreen.edit(
    receipt: receipt,
    categoryName: kCategoryNameForId,
  );

  await tester.pumpWidget(
    classifier == null
        ? MaterialApp(home: screen)
        : Provider<ItemClassifier>.value(
            value: classifier,
            child: MaterialApp(home: screen),
          ),
  );
  await tester.pumpAndSettle();
}

/// Menampilkan layar edit transaksi lalu membuka sheet "Tambah Item".
Future<void> _openItemSheet(
  WidgetTester tester,
  ItemClassifier? classifier,
) async {
  await _pumpReview(tester, classifier, _emptyReceipt());
  await tester.tap(find.widgetWithText(SecondaryButton, 'Tambah Item'));
  await tester.pumpAndSettle();
}

/// Mengetik ke field nama item lalu menunggu debounce 250 ms selesai.
Future<void> _typeName(WidgetTester tester, String text) async {
  await tester.enterText(find.byType(TextField).first, text);
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 300));
  await tester.pump();
}

/// True bila chip kategori di dalam sheet menampilkan [name].
Finder _chip(String name) => find.widgetWithText(CategoryChip, name);

Finder get _checkHint => find.text('Kategori perlu dicek');

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() {
    _catalog = _readJson(ItemClassifier.catalogAsset);
    _rules = _readJson(ItemClassifier.rulesAsset);
  });

  group('suggestCategory', () {
    test('nama item yang yakin menyarankan kategori', () async {
      final ItemClassifier c = await _classifier();
      final SuggestedCategory? s = await suggestCategory(c, 'mie instan goreng');

      expect(s, isNotNull);
      expect(s!.label, 'Makanan');
      expect(s.categoryId, 1);
      expect(s.showCheckHint, isFalse);
    });

    test('teks kosong tidak menyarankan apa pun', () async {
      final ItemClassifier c = await _classifier();
      expect(await suggestCategory(c, '***'), isNull);
      expect(await suggestCategory(c, ''), isNull);
      expect(await suggestCategory(c, '   '), isNull);
    });

    test('classifier yang belum siap tidak menyarankan apa pun', () async {
      expect(await suggestCategory(ItemClassifier(), 'mie instan goreng'), isNull);
    });

    test('prediksi ragu menyarankan kategori tetapi meminta dicek', () async {
      final ItemClassifier c = await _classifier();
      final SuggestedCategory? s = await suggestCategory(c, 'xyzzy');

      expect(s, isNotNull);
      expect(s!.label, 'Makanan');
      expect(s.categoryId, 1);
      expect(s.showCheckHint, isTrue);
    });

    test('label model dipetakan ke id aplikasi, bukan nama aplikasi', () async {
      // Model memberi label 'Pakaian & Fashion'; itu bukan salah satu dari 9
      // nama kategori aplikasi. categoryId 8-lah yang harus dipakai UI.
      final ItemClassifier c = await _classifier();
      final SuggestedCategory? s = await suggestCategory(c, 'Kemeja Batik Pria');

      expect(s, isNotNull);
      expect(s!.label, 'Pakaian & Fashion');
      expect(s.categoryId, 8);
      expect(s.showCheckHint, isFalse);
    });

    test('classifier yang belum siap tidak menyarankan apa pun', () async {
      expect(await suggestCategory(ItemClassifier(), 'mie instan goreng'), isNull);
    });
  });

  group('sheet item', () {
    testWidgets('mengetik nama item mengisi chip kategori', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      expect(_chip('Lainnya'), findsOneWidget);

      await _typeName(tester, 'mie instan goreng');

      expect(_chip('Makanan'), findsOneWidget);
      expect(_chip('Lainnya'), findsNothing);
      expect(_checkHint, findsNothing);
    });

    testWidgets('label model dipetakan ke nama kategori aplikasi', (
      WidgetTester tester,
    ) async {
      // Jebakan yang dijaga: memakai `suggestion.label` langsung akan
      // menampilkan 'Pakaian & Fashion', yang bukan nama kategori aplikasi.
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      await _typeName(tester, 'Kemeja Batik Pria');

      expect(_chip('Pakaian'), findsOneWidget);
      expect(_chip('Pakaian & Fashion'), findsNothing);
    });

    testWidgets('prediksi ragu tetap mengisi chip dan menampilkan petunjuk', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      await _typeName(tester, 'xyzzy');

      // Tebakan terbaik tetap dipakai — 'Lainnya' bukan pilihan pengguna.
      expect(_chip('Makanan'), findsOneWidget);
      expect(_checkHint, findsOneWidget);
    });

    testWidgets('tebakan lama diganti saat nama berubah', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      await _typeName(tester, 'mie instan goreng');
      expect(_chip('Makanan'), findsOneWidget);

      // 'KABELDATAUSBTYPE-C' -> Elektronik (confidence 0.257, perlu dicek).
      await _typeName(tester, 'KABELDATAUSBTYPE-C');

      expect(_chip('Elektronik'), findsOneWidget);
      expect(_chip('Makanan'), findsNothing);
      expect(_checkHint, findsOneWidget);
    });

    testWidgets('nama dikosongkan mengembalikan chip ke Lainnya', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      await _typeName(tester, 'mie instan goreng');
      expect(_chip('Makanan'), findsOneWidget);

      await _typeName(tester, '');

      expect(_chip('Lainnya'), findsOneWidget);
      expect(_chip('Makanan'), findsNothing);
      expect(_checkHint, findsNothing);
    });

    testWidgets('petunjuk cek hilang saat nama kembali yakin', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      await _typeName(tester, 'xyzzy');
      expect(_checkHint, findsOneWidget);

      await _typeName(tester, 'mie instan goreng');

      expect(_checkHint, findsNothing);
      expect(_chip('Makanan'), findsOneWidget);
    });

    testWidgets('pilihan manual tidak ditimpa oleh ketikan berikutnya', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      await _typeName(tester, 'mie instan goreng');
      expect(_chip('Makanan'), findsOneWidget);

      // Pengguna memilih kategori lain secara manual.
      await tester.tap(find.text('Ubah'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Elektronik'));
      await tester.pumpAndSettle();
      expect(_chip('Elektronik'), findsOneWidget);

      // Ketikan berikutnya tidak boleh mengembalikan chip ke Makanan.
      await _typeName(tester, 'mie instan goreng lagi');
      expect(_chip('Elektronik'), findsOneWidget);
      expect(_chip('Makanan'), findsNothing);
    });

    testWidgets('pilihan manual bertahan saat nama tidak dikenali', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _openItemSheet(tester, c);

      await tester.tap(find.text('Ubah'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Kesehatan'));
      await tester.pumpAndSettle();
      expect(_chip('Kesehatan'), findsOneWidget);

      // Tanpa saran (fallback), chip manual tidak boleh di-reset ke Lainnya.
      await _typeName(tester, '***');
      expect(_chip('Kesehatan'), findsOneWidget);
      expect(_chip('Lainnya'), findsNothing);
    });

    testWidgets('debounce menunda klasifikasi 250 ms', (
      WidgetTester tester,
    ) async {
      final _CountingClassifier c = await _countingClassifier();
      await _openItemSheet(tester, c);

      await tester.enterText(find.byType(TextField).first, 'mie instan goreng');
      await tester.pump();

      // Belum 250 ms: belum ada klasifikasi, chip masih default.
      expect(c.classifyCalls, 0);
      expect(_chip('Lainnya'), findsOneWidget);

      await tester.pump(const Duration(milliseconds: 100));
      expect(c.classifyCalls, 0);
      expect(_chip('Lainnya'), findsOneWidget);

      await tester.pump(const Duration(milliseconds: 200));
      await tester.pump();

      expect(c.classifyCalls, 1);
      expect(_chip('Makanan'), findsOneWidget);
    });

    testWidgets('menutup sheet di tengah debounce membatalkan timer', (
      WidgetTester tester,
    ) async {
      final _CountingClassifier c = await _countingClassifier();
      await _openItemSheet(tester, c);

      await tester.enterText(find.byType(TextField).first, 'mie instan goreng');
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));
      expect(c.classifyCalls, 0);

      await tester.tap(find.text('Batal'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      // Timer belum sempat menyala dan sheet sudah ditutup. Bila dispose()
      // lupa membatalkannya, framework melaporkan timer yang masih tertunda
      // saat test berakhir.
      expect(c.classifyCalls, 0);
    });

    testWidgets('tanpa provider classifier sheet tetap bekerja', (
      WidgetTester tester,
    ) async {
      await _openItemSheet(tester, null);

      await _typeName(tester, 'mie instan goreng');

      expect(_chip('Lainnya'), findsOneWidget);
      expect(_checkHint, findsNothing);
    });

    testWidgets('classifier tidak siap: tanpa saran, tanpa crash, manual jalan', (
      WidgetTester tester,
    ) async {
      // Kontrak rusak: `isReady` false, persis seperti aset yang hilang/rusak.
      final ItemClassifier c = await loadShippedClassifier(
        contractBytes: Uint8List.fromList(<int>[0, 1, 2, 3]),
        catalogJson: _catalog,
        rulesJson: _rules,
      );
      expect(c.isReady, isFalse);

      await _openItemSheet(tester, c);

      await _typeName(tester, 'mie instan goreng');
      expect(_chip('Lainnya'), findsOneWidget);
      expect(_checkHint, findsNothing);

      // Pemilihan manual tetap berfungsi seperti sebelum fitur ML.
      await tester.tap(find.text('Ubah'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Kesehatan'));
      await tester.pumpAndSettle();

      expect(_chip('Kesehatan'), findsOneWidget);
    });

    testWidgets('mode edit tidak mengubah kategori item lama', (
      WidgetTester tester,
    ) async {
      final ItemClassifier c = await _classifier();
      await _pumpReview(tester, c, _receiptWithItem());

      // Membuka item yang sudah ada lewat kartunya.
      await tester.tap(find.text('Teh Kotak'));
      await tester.pumpAndSettle();
      expect(_chip('Minuman'), findsWidgets);

      await _typeName(tester, 'mie instan goreng');

      // Kategori tersimpan tidak boleh berubah hanya karena nama diketik ulang.
      expect(_chip('Makanan'), findsNothing);
      expect(_chip('Minuman'), findsWidgets);
    });
  });
}
