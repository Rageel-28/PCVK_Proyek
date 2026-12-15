import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:smart_receipt/models/models.dart';
import 'package:smart_receipt/theme/currency_controller.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    SharedPreferences.setMockInitialValues(<String, Object>{});
  });

  group('CurrencyController', () {
    test('defaults to Rupiah', () {
      final CurrencyController c = CurrencyController();
      expect(c.code, 'idr');
      expect(c.symbol, 'Rp');
    });

    test('setCode changes symbol and notifies listeners', () {
      final CurrencyController c = CurrencyController();
      int notified = 0;
      c.addListener(() => notified++);
      c.setCode('usd');
      expect(c.code, 'usd');
      expect(c.symbol, '\$');
      expect(notified, 1);
    });

    test('an unknown code is ignored', () {
      final CurrencyController c = CurrencyController();
      int notified = 0;
      c.addListener(() => notified++);
      c.setCode('gbp');
      expect(c.code, 'idr');
      expect(c.symbol, 'Rp');
      expect(notified, 0);
    });

    test('setCode persists the choice', () async {
      final CurrencyController c = CurrencyController();
      await c.setCode('sgd');
      final SharedPreferences prefs = await SharedPreferences.getInstance();
      expect(prefs.getString('currency'), 'sgd');
    });

    test('load restores the persisted choice', () async {
      SharedPreferences.setMockInitialValues(<String, Object>{
        'currency': 'jpy',
      });
      final CurrencyController c = CurrencyController();
      await c.load();
      expect(c.code, 'jpy');
      expect(c.symbol, '¥');
    });

    test('setCode with the same code does not notify', () {
      final CurrencyController c = CurrencyController();
      int notified = 0;
      c.addListener(() => notified++);
      c.setCode('idr');
      expect(notified, 0);
    });

    test('options expose the six supported currencies', () {
      expect(
        CurrencyController().options.map((CurrencyOption o) => o.code),
        containsAll(<String>['idr', 'usd', 'eur', 'sgd', 'myr', 'jpy']),
      );
    });
  });

  group('rupiah formatting', () {
    test('defaults to Rupiah', () {
      expect(rupiah(1420000), 'Rp1.420.000');
    });

    test('uses the given symbol', () {
      expect(rupiah(1420000, symbol: '\$'), '\$1.420.000');
      expect(rupiah(-1420000, symbol: '\$'), '-\$1.420.000');
    });

    test('zero and small values', () {
      expect(rupiah(0), 'Rp0');
      expect(rupiah(500, symbol: '€'), '€500');
    });
  });
}
