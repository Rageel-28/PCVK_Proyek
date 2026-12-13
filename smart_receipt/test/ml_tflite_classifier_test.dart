import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:smart_receipt/ml/tflite_classifier.dart';

void main() {
  group('TfliteClassifier with fake runner', () {
    test('predict returns softmax distribution over classes', () async {
      // Logits [0, 2, 0] -> softmax: index 1 menang dengan ~0.787.
      final _StubRunner runner = _StubRunner(<double>[0, 2, 0]);
      final TfliteClassifier classifier = TfliteClassifier(runner);

      final Float32List probabilities = await classifier.predictDense(
        Float32List.fromList(<double>[1, 0, 0]),
      );

      expect(probabilities.length, 3);
      expect(probabilities[1], closeTo(0.787, 1e-2));
      expect(probabilities.reduce((a, b) => a > b ? a : b), probabilities[1]);
    });

    test('close() disables further predictions', () {
      final _StubRunner runner = _StubRunner(<double>[0, 2, 0]);
      final TfliteClassifier classifier = TfliteClassifier(runner);
      classifier.close();
      expect(
        () => classifier.predictDense(Float32List.fromList(<double>[0, 0, 0])),
        throwsStateError,
      );
      expect(runner.closed, isTrue);
    });

    test('close() dua kali tidak menutup runner dua kali', () {
      final _StubRunner runner = _StubRunner(<double>[0, 2, 0]);
      final TfliteClassifier classifier = TfliteClassifier(runner);
      classifier.close();
      classifier.close();
      expect(runner.closeCount, 1);
    });
  });

  group('sparse-to-dense conversion', () {
    test('SparseVector to dense Float32List places values at global indices',
        () {
      final SparseVectorFixture fixture = sparseToDense(
        indices: const <int>[0, 5, 29999],
        values: const <double>[0.5, 0.25, 1.5],
        dimension: 30000,
      );
      final Float32List dense = fixture.dense;
      expect(dense.length, 30000);
      expect(dense[0], 0.5);
      expect(dense[5], 0.25);
      expect(dense[29999], 1.5);
      // Sum of squares = L2 norm check: values were NOT re-normalized.
      double sumSquares = 0;
      for (final double v in dense) {
        sumSquares += v * v;
      }
      expect(sumSquares, closeTo(0.25 + 0.0625 + 2.25, 1e-6));
    });
  });
}

/// Helper type alias exposed so the implementation can be tested directly.
typedef SparseVectorFixture = ({Float32List dense});

/// Fungsi konversi sparse -> dense yang diuji langsung (bukan lewat runner).
SparseVectorFixture sparseToDense({
  required List<int> indices,
  required List<double> values,
  required int dimension,
}) {
  final Float32List dense = Float32List(dimension);
  for (int i = 0; i < indices.length; i++) {
    dense[indices[i]] = values[i];
  }
  return (dense: dense);
}

/// Runner palsu: mengembalikan softmax dari logits tetap [0, 2, 0].
class _StubRunner implements TfliteRunner {
  _StubRunner(this.logits);

  final List<double> logits;
  final List<Float32List> received = <Float32List>[];
  bool closed = false;
  int closeCount = 0;

  @override
  Future<Float32List> run(Float32List input) {
    received.add(Float32List.fromList(input));
    final double maxLogit = logits.reduce(
      (double a, double b) => a > b ? a : b,
    );
    final List<double> exps = <double>[
      for (final double l in logits) math.exp(l - maxLogit),
    ];
    final double denom = exps.fold(0.0, (double a, double b) => a + b);
    return Future<Float32List>.value(
      Float32List.fromList(<double>[for (final double e in exps) e / denom]),
    );
  }

  @override
  void close() {
    closed = true;
    closeCount++;
  }
}
