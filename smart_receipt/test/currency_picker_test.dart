// Widget test for the currency picker in Settings.
//
// The picker is opened from the tile; the controller is global, so the sheet
// works without a full app shell behind it.
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:smart_receipt/screens/settings.dart';
import 'package:smart_receipt/theme/currency_controller.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    SharedPreferences.setMockInitialValues(<String, Object>{});
  });

  Widget harness() => CurrencyScope(
        controller: currencyController,
        // Phone-sized surface: the settings column is taller than the default
        // 800x600 test viewport and would overflow it.
        child: MediaQuery(
          data: const MediaQueryData(size: Size(390, 844)),
          child: MaterialApp(home: SettingsScreen()),
        ),
      );

  testWidgets('tile shows the current choice and opens the picker', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(harness());
    await tester.pumpAndSettle();

    expect(find.text('IDR (Rp)'), findsOneWidget);

    await tester.tap(find.text('Mata Uang'));
    await tester.pumpAndSettle();

    // The sheet lists every supported currency with its symbol.
    expect(find.text('Rupiah Indonesia'), findsOneWidget);
    expect(find.text('US Dollar'), findsOneWidget);
    expect(find.text('Japanese Yen'), findsOneWidget);
    // The honesty note is there: symbols change, values do not.
    expect(find.textContaining('tidak dikonversi'), findsOneWidget);
  });

  testWidgets('picking a currency updates the tile and the controller', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(harness());
    await tester.pumpAndSettle();

    await tester.tap(find.text('Mata Uang'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('US Dollar'));
    await tester.pumpAndSettle();

    expect(currencyController.code, 'usd');
    expect(find.text('USD (\$)'), findsOneWidget);
  });
}
