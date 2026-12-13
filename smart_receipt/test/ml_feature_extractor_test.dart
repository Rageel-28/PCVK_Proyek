import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/feature_extractor.dart';
import 'package:smart_receipt/ml/model_contract.dart';

import 'support/model_assets.dart';

/// Model mini yang meniru bentuk artefak asli: dua blok, bobot 1/akar(2),
/// sehingga gabungan keduanya (masing-masing L2 = 1) juga bernorma 1.
///
/// [weight] mengisi kedua blok; [wordWeight]/[charWeight] menimpanya
/// per blok (dipakai untuk membuktikan bobot benar-benar diterapkan).
Map<String, dynamic> _tinyBlocks({
  double? weight,
  double? wordWeight,
  double? charWeight,
}) {
  final double w = weight ?? 1 / math.sqrt(2);
  return <String, dynamic>{
    'word': <String, dynamic>{
      'analyzer': 'word',
      'ngram_range': <int>[1, 2],
      'sublinear_tf': true,
      'lowercase': true,
      'norm': 'l2',
      'token_pattern': r'(?u)\b\w\w+\b',
      'vocabulary': <String, int>{'mie': 0, 'instan': 1, 'mie instan': 2},
      'idf': <double>[1.0, 1.0, 1.0],
      'weight': wordWeight ?? w,
    },
    'char_wb': <String, dynamic>{
      'analyzer': 'char_wb',
      'ngram_range': <int>[2, 2],
      'sublinear_tf': true,
      'lowercase': true,
      'norm': 'l2',
      'vocabulary': <String, int>{' m': 0, 'mi': 1, 'ie': 2},
      'idf': <double>[1.0, 1.0, 1.0],
      'weight': charWeight ?? w,
    },
  };
}

FeatureExtractor _tiny({
  double? weight,
  double? wordWeight,
  double? charWeight,
}) =>
    FeatureExtractor.fromJson(
      _tinyBlocks(
        weight: weight,
        wordWeight: wordWeight,
        charWeight: charWeight,
      ),
    );

/// Ekstraktor dengan blok kata kosong, supaya fitur `char_wb` bisa diuji
/// sendirian.
FeatureExtractor _charOnly({
  required List<int> ngramRange,
  required Map<String, int> vocabulary,
  bool sublinearTf = true,
}) {
  return FeatureExtractor.fromJson(<String, dynamic>{
    'word': <String, dynamic>{
      'analyzer': 'word',
      'ngram_range': <int>[1, 1],
      'sublinear_tf': sublinearTf,
      'lowercase': true,
      'vocabulary': <String, int>{},
      'idf': <double>[],
      'weight': 1.0,
    },
    'char_wb': <String, dynamic>{
      'analyzer': 'char_wb',
      'ngram_range': ngramRange,
      'sublinear_tf': sublinearTf,
      'lowercase': true,
      'vocabulary': vocabulary,
      'idf': <double>[for (int i = 0; i < vocabulary.length; i++) 1.0],
      'weight': 1.0,
    },
  });
}

double _norm(SparseVector v) =>
    math.sqrt(
      v.values.values.fold<double>(0.0, (double s, double x) => s + x * x),
    );

void main() {
  test('dimensi = jumlah fitur dua blok', () {
    expect(_tiny().dimension, 6);
  });

  test('vektor hasil transform ternormalisasi L2', () {
    final SparseVector v = _tiny().transform('mie instan');
    expect(_norm(v), closeTo(1.0, 1e-9));
  });

  test('bobot diterapkan per blok, bukan diabaikan', () {
    // 'mie instan' -> blok kata [1, 1, 1]/akar(3), blok char [1, 1, 1]/akar(3).
    // word.dimension = 3, jadi indeks 0 milik blok kata dan indeks 3 milik
    // char_wb.
    final SparseVector base = _tiny(wordWeight: 1.0, charWeight: 1.0)
        .transform('mie instan');
    final SparseVector doubled = _tiny(wordWeight: 2.0, charWeight: 1.0)
        .transform('mie instan');

    final double unit = 1 / math.sqrt(3);
    expect(base.values[0], closeTo(unit, 1e-12));
    expect(base.values[3], closeTo(unit, 1e-12));

    // Komponen blok kata berlipat dua persis; komponen char_wb tidak berubah.
    expect(doubled.values[0], closeTo(2 * unit, 1e-12));
    expect(doubled.values[3], closeTo(unit, 1e-12));
  });

  test('teks tanpa token dikenal menghasilkan vektor kosong', () {
    expect(_tiny().transform('xyz').values, isEmpty);
  });

  test('input kosong menghasilkan vektor kosong tanpa melempar', () {
    expect(_tiny().transform('').values, isEmpty);
  });

  test('norm selain l2 ditolak, bukan diabaikan', () {
    final Map<String, dynamic> blocks = _tinyBlocks();
    (blocks['word'] as Map<String, dynamic>)['norm'] = 'l1';
    expect(() => FeatureExtractor.fromJson(blocks), throwsArgumentError);
  });

  test('norm null eksplisit ditolak, bukan diperlakukan sebagai l2', () {
    final Map<String, dynamic> block =
        _tinyBlocks()['word'] as Map<String, dynamic>;
    block['norm'] = null;
    expect(() => FeatureBlock.fromJson(block), throwsArgumentError);
  });

  test('sublinear_tf false memakai tf mentah', () {
    final FeatureExtractor fx = FeatureExtractor.fromJson(<String, dynamic>{
      'word': <String, dynamic>{
        'analyzer': 'word',
        'ngram_range': <int>[1, 1],
        'sublinear_tf': false,
        'lowercase': true,
        'vocabulary': <String, int>{'aa': 0, 'bb': 1},
        'idf': <double>[1.0, 1.0],
        'weight': 1.0,
      },
      'char_wb': <String, dynamic>{
        'analyzer': 'char_wb',
        'ngram_range': <int>[2, 2],
        'sublinear_tf': false,
        'lowercase': true,
        'vocabulary': <String, int>{},
        'idf': <double>[],
        'weight': 1.0,
      },
    });
    final SparseVector v = fx.transform('aa aa bb');
    // tf mentah: aa=2, bb=1 -> [2, 1] / akar(5).
    expect(v.values[0], closeTo(2 / math.sqrt(5), 1e-12));
    expect(v.values[1], closeTo(1 / math.sqrt(5), 1e-12));
  });

  test('sublinear_tf yang absen memakai default sklearn (false)', () {
    final FeatureExtractor fx = FeatureExtractor.fromJson(<String, dynamic>{
      'word': <String, dynamic>{
        'analyzer': 'word',
        'ngram_range': <int>[1, 1],
        'lowercase': true,
        'vocabulary': <String, int>{'aa': 0, 'bb': 1},
        'idf': <double>[1.0, 1.0],
        'weight': 1.0,
      },
      'char_wb': <String, dynamic>{
        'analyzer': 'char_wb',
        'ngram_range': <int>[2, 2],
        'lowercase': true,
        'vocabulary': <String, int>{},
        'idf': <double>[],
        'weight': 1.0,
      },
    });
    final SparseVector v = fx.transform('aa aa bb');
    expect(v.values[0], closeTo(2 / math.sqrt(5), 1e-12));
    expect(v.values[1], closeTo(1 / math.sqrt(5), 1e-12));
  });

  test('char_wb: kata pendek berhenti setelah satu putaran n', () {
    // Kata 'a' -> padded ' a ' (panjang 3). n=2 menghasilkan ' a' dan 'a ';
    // n=3 menghasilkan ' a ' lalu loop berhenti karena offset tetap 0. Tanpa
    // aturan break itu, n=4 akan mengulang ' a ' sehingga hitungannya 2, bukan
    // 1, dan bobot ketiga fitur tidak lagi sama.
    final SparseVector v = _charOnly(
      ngramRange: <int>[2, 4],
      vocabulary: <String, int>{' a': 0, 'a ': 1, ' a ': 2},
    ).transform('a');

    expect(v.values.keys.toSet(), <int>{0, 1, 2});
    for (final double value in v.values.values) {
      expect(value, closeTo(1 / math.sqrt(3), 1e-12));
    }
  });

  test('char_wb: kata lebih pendek dari minN tidak menyumbang gram asing', () {
    // 'ab' -> padded ' ab ': replay tetap mengirim ' ab' dan 'ab ' (panjang 3)
    // walau kata lebih pendek dari minN; jadi tidak ada fitur hanya karena
    // gram-nya tidak ada di kosakata.
    final SparseVector v = _charOnly(
      ngramRange: <int>[3, 3],
      vocabulary: <String, int>{'abc': 0},
    ).transform('ab');

    expect(v.values, isEmpty);
  });

  test('fitur char_wb memakai offset word.dimension', () {
    final FeatureExtractor fx = FeatureExtractor.fromJson(<String, dynamic>{
      'word': <String, dynamic>{
        'analyzer': 'word',
        'ngram_range': <int>[1, 1],
        'sublinear_tf': true,
        'lowercase': true,
        'vocabulary': <String, int>{'zz': 0},
        'idf': <double>[1.0],
        'weight': 1.0,
      },
      'char_wb': <String, dynamic>{
        'analyzer': 'char_wb',
        'ngram_range': <int>[2, 2],
        'sublinear_tf': true,
        'lowercase': true,
        'vocabulary': <String, int>{' a': 0, 'ab': 1, 'b ': 2},
        'idf': <double>[1.0, 1.0, 1.0],
        'weight': 1.0,
      },
    });
    // 'ab' tidak dikenal blok kata (kosakata hanya 'zz'), jadi semua fitur
    // berasal dari char_wb dan harus bergeser satu kolom.
    expect(fx.dimension, 4);
    final SparseVector v = fx.transform('ab');
    expect(v.values.keys.toSet(), <int>{1, 2, 3});
    expect(v.values[3], closeTo(1 / math.sqrt(3), 1e-12));
  });

  test('teks sangat panjang tidak meledak', () {
    final String long = List<String>.filled(400, 'mie instan').join(' ');
    final Stopwatch sw = Stopwatch()..start();
    _tiny().transform(long);
    sw.stop();
    expect(sw.elapsedMilliseconds, lessThan(200));
  });

  test('konfigurasi aset produksi termuat dan menghasilkan vektor unit', () {
    final ModelContract contract =
        ModelContract.fromBytes(shippedContractBytes());
    final FeatureExtractor fx = contract.features;
    expect(fx.dimension, 30000);
    final SparseVector v = fx.transform('mie instan goreng');
    expect(v.values, isNotEmpty);
    final double norm =
        v.values.values.fold(0.0, (double s, double x) => s + x * x);
    expect(norm, closeTo(1.0, 1e-9));
  });
}
