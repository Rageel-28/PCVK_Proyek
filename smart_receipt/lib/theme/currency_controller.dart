import 'package:flutter/widgets.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// A currency the user can pick in Settings: its code, a display name, and
/// the symbol written before amounts.
class CurrencyOption {
  const CurrencyOption({
    required this.code,
    required this.label,
    required this.symbol,
  });

  final String code;
  final String label;
  final String symbol;
}

/// The currencies available in Settings.
///
/// Only the symbol follows the choice — amounts are never converted. Receipts
/// are scanned in whatever currency they printed, so a converted figure would
/// be a guess presented as a fact.
const List<CurrencyOption> kCurrencies = <CurrencyOption>[
  CurrencyOption(code: 'idr', label: 'Rupiah Indonesia', symbol: 'Rp'),
  CurrencyOption(code: 'usd', label: 'US Dollar', symbol: '\$'),
  CurrencyOption(code: 'eur', label: 'Euro', symbol: '€'),
  CurrencyOption(code: 'sgd', label: 'Singapore Dollar', symbol: 'S\$'),
  CurrencyOption(code: 'myr', label: 'Ringgit Malaysia', symbol: 'RM'),
  CurrencyOption(code: 'jpy', label: 'Japanese Yen', symbol: '¥'),
];

/// App-wide currency choice, shared by every screen that prints an amount.
///
/// Mirrors [themeController] in theme_controller.dart: a global ChangeNotifier
/// whose value survives a restart through SharedPreferences. Persistence
/// failures are swallowed so widget tests (which have no plugin) still work.
class CurrencyController extends ChangeNotifier {
  CurrencyController();

  static const String _prefsKey = 'currency';
  static const String _defaultCode = 'idr';

  String _code = _defaultCode;

  String get code => _code;

  String get symbol =>
      kCurrencies.firstWhere((CurrencyOption o) => o.code == _code).symbol;

  List<CurrencyOption> get options => kCurrencies;

  Future<void> setCode(String code) async {
    final String normalized = code.toLowerCase();
    if (normalized == _code) {
      return;
    }
    if (!kCurrencies.any((CurrencyOption o) => o.code == normalized)) {
      return;
    }
    _code = normalized;
    notifyListeners();
    await _persist();
  }

  /// Restores the last choice. Safe to call before runApp.
  Future<void> load() async {
    try {
      final SharedPreferences prefs = await SharedPreferences.getInstance();
      final String stored = prefs.getString(_prefsKey) ?? _defaultCode;
      if (kCurrencies.any((CurrencyOption o) => o.code == stored)) {
        _code = stored;
        notifyListeners();
      }
    } catch (_) {
      // No storage available (e.g. tests): keep the default.
    }
  }

  Future<void> _persist() async {
    try {
      final SharedPreferences prefs = await SharedPreferences.getInstance();
      await prefs.setString(_prefsKey, _code);
    } catch (_) {
      // Best effort.
    }
  }
}

  /// Single shared controller, like [themeController]. Screens that show an
  /// amount read the symbol through [CurrencyScope.watch]; a direct read of
  /// [symbol] is acceptable only at call time, e.g. inside a dialog or a
  /// sheet opened after the change, where freshness is guaranteed.
final CurrencyController currencyController = CurrencyController();

/// Exposes [currencyController] to the widget tree, so a screen showing an
/// amount repaints when the currency choice changes.
class CurrencyScope extends InheritedNotifier<CurrencyController> {
  const CurrencyScope({
    super.key,
    required CurrencyController controller,
    required super.child,
  }) : super(notifier: controller);

  /// Marks the calling widget as depending on the currency choice.
  ///
  /// Falls back to the global controller when no scope is above this widget
  /// (widget tests push only the screen under test), so screens never crash
  /// for lack of scope — the choice just stops being reactive there. A test
  /// that asserts on a currency change must wrap its subject in a
  /// [CurrencyScope], as test/currency_picker_test.dart does.
  static CurrencyController watch(BuildContext context) {
    final CurrencyController? controller =
        context.dependOnInheritedWidgetOfExactType<CurrencyScope>()?.notifier;
    return controller ?? currencyController;
  }
}
