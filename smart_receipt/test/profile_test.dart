import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:smart_receipt/main.dart';
import 'package:smart_receipt/screens/profile.dart';
import 'package:smart_receipt/screens/settings.dart';
import 'package:smart_receipt/services/profile_avatar_store.dart';
import 'package:smart_receipt/theme/currency_controller.dart';
import 'package:smart_receipt/theme/profile_controller.dart';
import 'package:smart_receipt/widgets/profile_avatar.dart';

import 'support/temp_dir.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() async {
    SharedPreferences.setMockInitialValues(<String, Object>{});
    await profileController.setName(ProfileController.defaultName);
    await profileController.setAvatarPath(null);
  });

  group('ProfileController', () {
    test('defaults to Rian Pratama with no photo', () {
      final ProfileController c = ProfileController();
      expect(c.name, 'Rian Pratama');
      expect(c.firstName, 'Rian');
      expect(c.initial, 'R');
      expect(c.avatarPath, isNull);
    });

    test('setName trims, updates derived fields and notifies', () async {
      final ProfileController c = ProfileController();
      int notified = 0;
      c.addListener(() => notified++);

      await c.setName('  budi santoso  ');

      expect(c.name, 'budi santoso');
      expect(c.firstName, 'budi');
      expect(c.initial, 'B');
      expect(notified, 1);
    });

    test('empty or whitespace-only names are ignored', () async {
      final ProfileController c = ProfileController();
      int notified = 0;
      c.addListener(() => notified++);

      await c.setName('   ');
      await c.setName('');

      expect(c.name, 'Rian Pratama');
      expect(notified, 0);
    });

    test('persists name and avatar, and load restores them', () async {
      final ProfileController c = ProfileController();
      await c.setName('Budi Santoso');
      await c.setAvatarPath('/tmp/avatar.jpg');

      final SharedPreferences prefs = await SharedPreferences.getInstance();
      expect(prefs.getString('profile_name'), 'Budi Santoso');
      expect(prefs.getString('profile_avatar_path'), '/tmp/avatar.jpg');

      final ProfileController restored = ProfileController();
      await restored.load();
      expect(restored.name, 'Budi Santoso');
      expect(restored.firstName, 'Budi');
      expect(restored.initial, 'B');
      expect(restored.avatarPath, '/tmp/avatar.jpg');
    });

    test('clearing the avatar removes the stored path', () async {
      final ProfileController c = ProfileController();
      await c.setAvatarPath('/tmp/avatar.jpg');
      await c.setAvatarPath(null);

      final SharedPreferences prefs = await SharedPreferences.getInstance();
      expect(prefs.getString('profile_avatar_path'), isNull);
      expect(c.avatarPath, isNull);
    });

    test('load keeps the defaults when nothing is stored', () async {
      final ProfileController c = ProfileController();
      await c.load();
      expect(c.name, 'Rian Pratama');
      expect(c.avatarPath, isNull);
    });
  });

  group('ProfileAvatarStore', () {
    late Directory tmp;

    setUp(() {
      tmp = Directory.systemTemp.createTempSync('smart_receipt_profile_');
    });

    tearDown(() async {
      await deleteTempDir(tmp);
    });

    test('copies a gallery pick into managed storage', () async {
      final File source = File('${tmp.path}/picked.jpg');
      await source.writeAsBytes(<int>[1, 2, 3, 4]);
      final Directory docs = Directory('${tmp.path}/docs');

      final String? stored =
          await ProfileAvatarStore(directory: docs).persist(source.path);

      expect(stored, isNotNull);
      expect(stored, isNot(source.path));
      expect(stored, contains('profile_images'));
      expect(await File(stored!).readAsBytes(), <int>[1, 2, 3, 4]);
    });

    test('returns null for missing or empty sources', () async {
      final ProfileAvatarStore store =
          ProfileAvatarStore(directory: Directory('${tmp.path}/docs'));
      expect(await store.persist('${tmp.path}/missing.jpg'), isNull);
      expect(await store.persist(null), isNull);
      expect(await store.persist(''), isNull);
    });

    test('remove deletes only files it manages', () async {
      final Directory docs = Directory('${tmp.path}/docs');
      final ProfileAvatarStore store = ProfileAvatarStore(directory: docs);
      final File source = File('${tmp.path}/keep.jpg');
      await source.writeAsBytes(<int>[7]);
      final String? stored = await store.persist(source.path);

      await store.remove(stored);
      expect(File(stored!).existsSync(), isFalse);

      await store.remove(source.path);
      expect(source.existsSync(), isTrue);
    });
  });

  group('Profile screen', () {
    Widget harness() => ProfileScope(
          controller: profileController,
          child: CurrencyScope(
            controller: currencyController,
            child: MediaQuery(
              data: const MediaQueryData(size: Size(390, 844)),
              child: const MaterialApp(home: SettingsScreen()),
            ),
          ),
        );

    testWidgets('settings card has no email and opens the profile screen', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(harness());
      await tester.pumpAndSettle();

      expect(find.text('Rian Pratama'), findsOneWidget);
      expect(find.textContaining('@'), findsNothing);

      await tester.tap(find.text('Rian Pratama'));
      await tester.pumpAndSettle();

      expect(find.byType(ProfileScreen), findsOneWidget);
      expect(find.text('Profil'), findsOneWidget);
      expect(find.text('Ubah Foto'), findsOneWidget);
    });

    testWidgets('saving a new name updates the controller and the card', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(harness());
      await tester.pumpAndSettle();

      await tester.tap(find.text('Rian Pratama'));
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), '  Budi Santoso ');
      await tester.tap(find.text('Simpan'));
      await tester.pumpAndSettle();

      expect(profileController.name, 'Budi Santoso');
      expect(find.text('Nama disimpan'), findsOneWidget);

      await tester.tap(find.byIcon(Icons.arrow_back));
      await tester.pumpAndSettle();

      expect(find.text('Budi Santoso'), findsOneWidget);
      expect(find.text('Rian Pratama'), findsNothing);
    });

    testWidgets('an empty name is rejected', (WidgetTester tester) async {
      await tester.pumpWidget(harness());
      await tester.pumpAndSettle();

      await tester.tap(find.text('Rian Pratama'));
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), '   ');
      await tester.tap(find.text('Simpan'));
      await tester.pumpAndSettle();

      expect(find.text('Nama tidak boleh kosong'), findsOneWidget);
      expect(profileController.name, 'Rian Pratama');
    });

    testWidgets('dashboard greeting and avatar follow the profile', (
      WidgetTester tester,
    ) async {
      await profileController.setName('Budi Santoso');

      await tester.pumpWidget(const SmartReceiptApp());
      await tester.pump(const Duration(seconds: 2));
      await tester.pump();

      expect(find.text('Selamat datang, Budi'), findsOneWidget);
      expect(find.text('Selamat datang, Rian'), findsNothing);
      expect(find.byType(ProfileAvatar), findsOneWidget);
    });
  });
}
