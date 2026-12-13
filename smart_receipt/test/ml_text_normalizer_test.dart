import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/text_normalizer.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final IndonesianTextPreprocessor pre = IndonesianTextPreprocessor();

  setUpAll(() {
    pre.loadFromRules(
      jsonDecode(File('assets/text_normalization_id.json').readAsStringSync())
          as Map<String, dynamic>,
    );
  });

  test('versi preprocessing sama dengan ML/preprocessing.py', () {
    expect(IndonesianTextPreprocessor.version, 'flutter_id_v1');
  });

  test('normalisasi kosong tidak melempar', () {
    expect(pre.normalize(''), '');
    expect(pre.normalize('***'), '');
    expect(pre.normalize('12345'), '');
  });

  test('paritas dengan pipeline Python pada seluruh kasus fixture', () {
    final Map<String, dynamic> fixture = jsonDecode(
      File('test/fixtures/preprocessing_parity.json').readAsStringSync(),
    ) as Map<String, dynamic>;
    final List<dynamic> cases = fixture['cases'] as List<dynamic>;
    expect(cases.length, greaterThanOrEqualTo(300));
    expect(
      cases.map((dynamic c) => (c as Map<String, dynamic>)['raw']).toSet().length,
      cases.length,
      reason: 'fixture tidak boleh memuat raw ganda',
    );

    final List<String> mismatches = <String>[];
    for (final dynamic c in cases) {
      final Map<String, dynamic> pair = c as Map<String, dynamic>;
      final String raw = pair['raw'] as String;
      final String expected = pair['expected'] as String;
      final String actual = pre.normalize(raw);
      if (actual != expected) {
        mismatches.add('raw="$raw"\n  expected="$expected"\n  actual  ="$actual"');
      }
    }
    expect(
      mismatches,
      isEmpty,
      reason: mismatches.take(5).join('\n---\n'),
    );
  });
}
