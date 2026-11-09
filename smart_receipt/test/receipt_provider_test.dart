import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;
import 'package:sqflite_common_ffi/sqflite_ffi.dart' hide Transaction;

import 'package:smart_receipt/data/receipt_adapter.dart';
import 'package:smart_receipt/helpers/database_helper.dart';
import 'package:smart_receipt/models/receipt_model.dart';
import 'package:smart_receipt/providers/receipt_provider.dart';
import 'package:smart_receipt/services/receipt_image_store.dart';

Receipt _receipt({
  required String store,
  required DateTime date,
  required double total,
  required int categoryId,
  required double itemTotal,
  String? imagePath,
}) {
  return Receipt(
    storeName: store,
    transactionDate: date,
    totalAmount: total,
    taxAmount: 0,
    subtotal: total,
    paymentMethod: 'QRIS',
    imagePath: imagePath,
    status: 'saved',
    createdAt: date,
    transactions: <Transaction>[
      Transaction(
        receiptId: 0,
        categoryId: categoryId,
        itemName: 'Item',
        quantity: 1,
        unitPrice: itemTotal,
        totalPrice: itemTotal,
        discount: 0,
        createdAt: date,
      ),
    ],
  );
}

/// Image store that counts persist calls so tests can pin the exact number
/// of times a photo is written during a save flow.
class _CountingImageStore extends ReceiptImageStore {
  _CountingImageStore({required Directory directory})
      : super(directory: directory);

  int persistCallCount = 0;

  @override
  Future<String?> persist(String? sourcePath) {
    persistCallCount += 1;
    return super.persist(sourcePath);
  }
}

void main() {
  setUpAll(() {
    sqfliteFfiInit();
    databaseFactory = databaseFactoryFfi;
  });

  late Directory dir;
  late DatabaseHelper helper;
  late ReceiptImageStore imageStore;
  late ReceiptProvider provider;

  setUp(() async {
    dir = Directory.systemTemp.createTempSync('smart_receipt_provider_');
    helper = DatabaseHelper(overridePath: p.join(dir.path, 'test.db'));
    imageStore = ReceiptImageStore(directory: dir);
    provider = ReceiptProvider(
      dbHelper: helper,
      imageStore: imageStore,
    );
    await provider.loadData();
  });

  tearDown(() async {
    await helper.close();
    if (dir.existsSync()) {
      dir.deleteSync(recursive: true);
    }
  });

  test('starts empty', () {
    expect(provider.receipts, isEmpty);
    expect(provider.totalThisMonth, 0);
    expect(provider.totalAllTime, 0);
    expect(provider.spendingByCategory, isEmpty);
    expect(provider.monthOverMonthChange, isNull);
  });

  test('a saved receipt immediately feeds every aggregate', () async {
    final DateTime now = DateTime.now();
    await provider.addReceipt(
      _receipt(
        store: 'Indomaret',
        date: now,
        total: 50000,
        categoryId: 1,
        itemTotal: 50000,
      ),
    );

    expect(provider.receipts.length, 1);
    expect(provider.receipts.single.storeName, 'Indomaret');
    expect(provider.receipts.single.transactions.length, 1);
    expect(provider.totalThisMonth, 50000);
    expect(provider.totalAllTime, 50000);
    expect(provider.countThisMonth, 1);
    expect(provider.countAllTime, 1);
    expect(provider.spendingByCategory['Makanan'], 50000);
    expect(provider.monthlyTotals.last.total, 50000);
    expect(provider.recentReceipts(3).length, 1);
    expect(provider.averagePerDayThisMonth, greaterThan(0));
  });

  test('month over month change compares with the previous month', () async {
    final DateTime now = DateTime.now();
    final DateTime lastMonth = DateTime(now.year, now.month - 1, 15);
    final DateTime thisMonth = DateTime(now.year, now.month, 10);

    await provider.addReceipt(
      _receipt(
        store: 'Bulan Lalu',
        date: lastMonth,
        total: 100000,
        categoryId: 1,
        itemTotal: 100000,
      ),
    );
    await provider.addReceipt(
      _receipt(
        store: 'Bulan Ini',
        date: thisMonth,
        total: 150000,
        categoryId: 2,
        itemTotal: 150000,
      ),
    );

    expect(provider.totalThisMonth, 150000);
    expect(provider.totalLastMonth, 100000);
    expect(provider.monthOverMonthChange, closeTo(0.5, 1e-9));
    // Item-level category totals are per category, not mixed together.
    expect(provider.spendingByCategory['Minuman'], 150000);
  });

  test('deleting a receipt removes it from every aggregate', () async {
    final DateTime now = DateTime.now();
    final int id = await provider.addReceipt(
      _receipt(
        store: 'Hapus',
        date: now,
        total: 25000,
        categoryId: 1,
        itemTotal: 25000,
      ),
    );
    expect(provider.totalThisMonth, 25000);

    await provider.deleteReceipt(id);

    expect(provider.receipts, isEmpty);
    expect(provider.totalThisMonth, 0);
    expect(provider.totalAllTime, 0);
    expect(provider.spendingByCategory, isEmpty);
  });

  test('persists scanned receipt image locally and maps it to UI transaction', () async {
    final File capturedTemp = File(p.join(dir.path, 'temp_capture.jpg'))
      ..writeAsBytesSync(<int>[0xFF, 0xD8, 0xFF, 0xD9]);

    final int id = await provider.addReceipt(
      _receipt(
        store: 'Alfamart',
        date: DateTime.now(),
        total: 35000,
        categoryId: 1,
        itemTotal: 35000,
        imagePath: capturedTemp.path,
      ),
    );

    final Receipt saved = provider.receipts.single;
    expect(saved.imagePath, isNotNull);
    expect(saved.imagePath, isNot(equals(capturedTemp.path)));
    expect(File(saved.imagePath!).existsSync(), isTrue);

    final uiTx = toUiTransaction(saved, provider.categoryNameFor);
    expect(uiTx.imagePath, saved.imagePath);

    // Deleting the receipt also cleans up the stored local image.
    final String storedPath = saved.imagePath!;
    await provider.deleteReceipt(id);
    expect(File(storedPath).existsSync(), isFalse);
  });

  test('addReceipt persists the photo exactly once', () async {
    final _CountingImageStore countingStore =
        _CountingImageStore(directory: dir);
    final ReceiptProvider countingProvider = ReceiptProvider(
      dbHelper: helper,
      imageStore: countingStore,
    );
    await countingProvider.loadData();

    final File capturedTemp = File(p.join(dir.path, 'temp_once.jpg'))
      ..writeAsBytesSync(<int>[0xFF, 0xD8, 0xFF, 0xD9]);

    await countingProvider.addReceipt(
      _receipt(
        store: 'Sekali Simpan',
        date: DateTime.now(),
        total: 10000,
        categoryId: 1,
        itemTotal: 10000,
        imagePath: capturedTemp.path,
      ),
    );

    expect(countingStore.persistCallCount, 1);
    final Receipt saved = countingProvider.receipts.single;
    expect(saved.imagePath, isNot(equals(capturedTemp.path)));
    expect(File(saved.imagePath!).existsSync(), isTrue);
  });

  test('addReceipt with null imagePath never calls persist', () async {
    final _CountingImageStore countingStore =
        _CountingImageStore(directory: dir);
    final ReceiptProvider countingProvider = ReceiptProvider(
      dbHelper: helper,
      imageStore: countingStore,
    );
    await countingProvider.loadData();

    await countingProvider.addReceipt(
      _receipt(
        store: 'Tanpa Foto',
        date: DateTime.now(),
        total: 10000,
        categoryId: 1,
        itemTotal: 10000,
      ),
    );

    expect(countingStore.persistCallCount, 0);
    expect(countingProvider.receipts.single.imagePath, isNull);
  });

  test('periodSummary matches SpendingAnalytics for a 3-month window', () async {
    final DateTime now = DateTime.now();
    await provider.addReceipt(_receipt(
      store: 'Bulan Ini',
      date: DateTime(now.year, now.month, 5),
      total: 75000,
      categoryId: 1,
      itemTotal: 75000,
    ));
    await provider.addReceipt(_receipt(
      store: 'Dua Bulan Lalu',
      date: DateTime(now.year, now.month - 2, 10),
      total: 50000,
      categoryId: 2,
      itemTotal: 50000,
    ));

    final DateTime nextMonth = DateTime(now.year, now.month + 1);
    final DateTime threeMonthsAgo = DateTime(now.year, now.month - 2);

    final PeriodSummary summary = provider.periodSummary(
      from: threeMonthsAgo,
      toExclusive: nextMonth,
      months: 3,
    );

    expect(summary.total, 125000);
    expect(summary.count, 2);
    expect(summary.byCategory['Makanan'], 75000);
    expect(summary.byCategory['Minuman'], 50000);
    expect(summary.growth, isNull); // previous 3-month window is empty
  });

  test('periodSummary growth compares with the previous window', () async {
    final DateTime now = DateTime.now();
    await provider.addReceipt(_receipt(
      store: 'Kemarin',
      date: DateTime(now.year, now.month - 1, 10),
      total: 100000,
      categoryId: 1,
      itemTotal: 100000,
    ));
    await provider.addReceipt(_receipt(
      store: 'Sekarang',
      date: DateTime(now.year, now.month, 3),
      total: 150000,
      categoryId: 1,
      itemTotal: 150000,
    ));

    final DateTime thisMonth = DateTime(now.year, now.month);
    final PeriodSummary summary = provider.periodSummary(
      from: thisMonth,
      toExclusive: DateTime(now.year, now.month + 1),
      months: 1,
    );

    expect(summary.total, 150000);
    expect(summary.growth, closeTo(0.5, 1e-9));
  });

  test('trimmedMonthlyTotals drops leading empty months', () async {
    final DateTime now = DateTime.now();
    // First receipt lands in the 3rd of the 6 default months.
    await provider.addReceipt(_receipt(
      store: 'Bulan Ketiga',
      date: DateTime(now.year, now.month - 3, 8),
      total: 40000,
      categoryId: 1,
      itemTotal: 40000,
    ));

    final List<MonthlyTotal> trimmed = provider.trimmedMonthlyTotals;
    expect(trimmed.length, 4); // months -3, -2, -1, 0
    expect(trimmed.first.total, 40000);
  });

  test('category names resolve through the seeded categories', () {
    expect(provider.categoryNameFor(1), 'Makanan');
    expect(provider.categoryNameFor(999), 'Lainnya');
    expect(provider.getCategoryById(2)?.name, 'Minuman');
  });
}
