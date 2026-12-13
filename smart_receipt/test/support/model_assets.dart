import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:smart_receipt/ml/item_classifier.dart';

/// Pembacaan aset model yang dikirim, dipakai bersama seluruh test ML.
///
/// Aplikasi memuat lewat `rootBundle`; test host membaca berkas dari `assets/`
/// langsung supaya tidak bergantung pada binding aset Flutter.

Uint8List shippedContractBytes() =>
    File('assets/model_kategori_linear.bin').readAsBytesSync();

Uint8List shippedTfliteBytes() =>
    File('assets/model_kategori_linear.tflite').readAsBytesSync();

Map<String, dynamic> readJsonAsset(String path) =>
    jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;

/// Memuat classifier dengan aset yang dikirim, sama seperti `main.dart`.
///
/// [contractBytes] bisa diganti test degradasi untuk mensimulasikan berkas
/// rusak tanpa mengubah fixture bersama.
Future<ItemClassifier> loadShippedClassifier({
  Uint8List? contractBytes,
  Map<String, dynamic>? catalogJson,
  Map<String, dynamic>? rulesJson,
}) async {
  final ItemClassifier classifier = ItemClassifier();
  await classifier.loadFromBytes(
    contractBytes: contractBytes ?? shippedContractBytes(),
    tfliteBytes: shippedTfliteBytes(),
    catalogJson: catalogJson ?? readJsonAsset(ItemClassifier.catalogAsset),
    rulesJson: rulesJson ?? readJsonAsset(ItemClassifier.rulesAsset),
  );
  return classifier;
}
