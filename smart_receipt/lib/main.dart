import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import 'theme/app_colors.dart';
import 'providers/receipt_provider.dart';
import 'screens/scan_receipt.dart';
import 'screens/splash_screen.dart';
import 'services/ml_classifier_service.dart';
import 'theme/theme_controller.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await themeController.load();
  runApp(const SmartReceiptApp());
}

class SmartReceiptApp extends StatefulWidget {
  const SmartReceiptApp({super.key});

  @override
  State<SmartReceiptApp> createState() => _SmartReceiptAppState();
}

class _SmartReceiptAppState extends State<SmartReceiptApp>
    with WidgetsBindingObserver {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    themeController.setPlatformDark(_deviceIsDark);
    themeController.addListener(_onThemeChanged);
  }

  @override
  void dispose() {
    themeController.removeListener(_onThemeChanged);
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  void _onThemeChanged() {
    if (mounted) {
      setState(() {});
    }
  }

  bool get _deviceIsDark =>
      WidgetsBinding.instance.platformDispatcher.platformBrightness ==
      Brightness.dark;

  @override
  void didChangePlatformBrightness() {
    themeController.setPlatformDark(_deviceIsDark);
    if (mounted) {
      setState(() {});
    }
  }

  ThemeData _theme(AppPalette palette, Brightness brightness) {
    return ThemeData(
      useMaterial3: true,
      brightness: brightness,
      scaffoldBackgroundColor: palette.bg,
      appBarTheme: const AppBarTheme(
        centerTitle: true,
        elevation: 0,
      ),
      colorScheme: ColorScheme.fromSeed(
        seedColor: palette.navy,
        brightness: brightness,
        primary: palette.navy,
        surface: palette.bg,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final bool dark = themeController.isDark;
    return MultiProvider(
      providers: [
        // Local SQLite storage for saved receipts.
        ChangeNotifierProvider<ReceiptProvider>(
          create: (_) => ReceiptProvider()..loadData(),
        ),
        // TF-IDF + Naive Bayes model, loaded once for the whole app
        // (parsing the asset on every screen visit cost ~hundreds of ms).
        Provider<MLClassifierService>(
          create: (_) => MLClassifierService()..loadModel(),
          dispose: (_, MLClassifierService s) => s.dispose(),
        ),
      ],
      child: ThemeScope(
        controller: themeController,
        child: MaterialApp(
          title: 'Smart Receipt',
          debugShowCheckedModeBanner: false,
          theme: _theme(AppPalette.light, Brightness.light),
          darkTheme: _theme(AppPalette.dark, Brightness.dark),
          themeMode: dark ? ThemeMode.dark : ThemeMode.light,
          home: const SplashScreen(),
          routes: {
            '/scan': (_) => const ScanReceiptScreen(),
          },
        ),
      ),
    );
  }
}