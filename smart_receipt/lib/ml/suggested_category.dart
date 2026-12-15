import 'item_classifier.dart';

/// Saran kategori untuk satu baris item yang sedang diketik pengguna.
///
/// [label] adalah label **model** (mis. `'Pakaian & Fashion'`), bukan nama
/// kategori aplikasi. UI harus memetakan [categoryId] lewat
/// `kCategoryNameForId` sebelum menulisnya ke state kategori, karena sebagian
/// label model (15 label) tidak ada di daftar kategori aplikasi (9 nama).
class SuggestedCategory {
  const SuggestedCategory({
    required this.label,
    required this.categoryId,
    required this.showCheckHint,
  });

  /// Label pemenang dari classifier, apa adanya.
  final String label;

  /// Id kategori aplikasi (`kAppCategories`), selalu 1..9.
  final int categoryId;

  /// True bila prediksi masih di bawah ambang review: kategori boleh dipakai
  /// sebagai tebakan, tetapi pengguna perlu memeriksanya.
  final bool showCheckHint;
}

/// Mengembalikan saran kategori untuk [rawName], atau null bila tidak ada yang
/// layak disarankan.
///
/// Null dikembalikan saat classifier belum siap (aset model hilang), input
/// kosong/spasi saja, hasil normalisasi kosong (fallback), atau confidence 0.
/// Memanggil [ItemClassifier.classify] tidak pernah melempar, jadi fungsi ini
/// juga tidak.
Future<SuggestedCategory?> suggestCategory(
  ItemClassifier classifier,
  String rawName,
) async {
  // Menghindari normalisasi untuk input yang jelas tidak akan menghasilkan
  // apa pun; `classify` sendiri akan jatuh ke fallback untuk ini.
  if (rawName.trim().isEmpty) {
    return null;
  }
  if (!classifier.isReady) {
    return null;
  }

  final ItemPrediction prediction = await classifier.classify(rawName);
  if (prediction.source == ItemPredictionSource.fallback) {
    return null;
  }
  if (prediction.confidence == 0) {
    return null;
  }

  return SuggestedCategory(
    label: prediction.topLabel,
    categoryId: prediction.categoryId,
    showCheckHint: prediction.needsReview,
  );
}
