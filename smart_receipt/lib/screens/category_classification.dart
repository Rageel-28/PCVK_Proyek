import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../ml/item_classifier.dart';
import '../models/models.dart';
import '../navigation/app_route.dart';
import '../ocr/ocr_service.dart';
import '../ocr/receipt_parser.dart';
import '../services/receipt_image_store.dart';
import '../theme/app_colors.dart';
import '../widgets/app_widgets.dart';
import '../widgets/receipt_photo_preview.dart';
import '../theme/theme_controller.dart';
import 'review_transaction.dart';

/// Mengklasifikasi setiap item struk menjadi satu [ItemPrediction].
///
/// Fungsi top-level murni (tanpa widget, tanpa I/O) supaya jalur klasifikasi
/// bisa dites langsung. Urutan prediksi sama dengan urutan [items], sehingga
/// pemanggil cukup memakai indeks yang sama untuk memasangkannya kembali.
///
/// [ItemClassifier.classify] tidak pernah melempar — termasuk saat model belum
/// selesai dimuat, di mana hasilnya prediksi fallback yang menandai
/// `needsReview` — jadi daftar kembali selalu sepanjang [items].
Future<List<ItemPrediction>> classifyItems(
  ItemClassifier classifier,
  List<ParsedItem> items,
) async =>
    <ItemPrediction>[
      for (final ParsedItem item in items) await classifier.classify(item.name),
    ];

/// Screen 5 - Category Classification.
///
/// Mengklasifikasi nama item hasil OCR dengan [ItemClassifier] (katalog produk
/// + model regresi logistik on-device) lalu meneruskannya ke layar review.
///
/// Model **tidak** dimuat di sini: `main.dart` sudah menyediakannya lewat
/// `Provider<ItemClassifier>` dengan `lazy: false`. Bila model masih dibaca saat
/// layar ini tampil (`isReady == false`), layar tetap menampilkan item dengan
/// kategori `Lainnya` dan menandainya perlu dicek — bukan crash, bukan spinner
/// yang menggantung.
class CategoryClassificationScreen extends StatefulWidget {
  const CategoryClassificationScreen({super.key, required this.scan});

  /// Hasil pipeline OCR (teks mentah + struk yang sudah diparse).
  final OcrScanResult scan;

  @override
  State<CategoryClassificationScreen> createState() =>
      _CategoryClassificationScreenState();
}

class _CategoryClassificationScreenState
    extends State<CategoryClassificationScreen> {
  late final ItemClassifier _classifier;
  late final List<ParsedItem> _items;
  List<ItemPrediction> _predictions = const <ItemPrediction>[];
  int _reviewCount = 0;

  @override
  void initState() {
    super.initState();
    _items = widget.scan.parsed.items;
    // Diambil sekali, tanpa listen: layar ini tidak bereaksi pada perubahan
    // classifier. Provider yang tidak terpasang (route/widget test yang lupa
    // menyediakannya) tidak boleh melempar; classifier kosong menghasilkan
    // prediksi fallback, sama seperti model yang belum siap.
    _classifier = _resolveClassifier();
    _loadPredictions();
  }

  /// Menghitung prediksi secara async (TFLite); hasilnya diterapkan setelah
  /// frame pertama agar state awal tetap valid bila klasifikasi lambat.
  ///
  /// Jika [ItemClassifier.load] dari startup masih berjalan, tunggu sampai
  /// selesai sebelum menjalankan klasifikasi agar item tidak jatuh permanen
  /// ke fallback hanya karena pengguna membuka layar lebih cepat dari load.
  Future<void> _loadPredictions() async {
    if (_classifier.isLoading) {
      await _classifier.waitUntilLoaded();
      if (!mounted) {
        return;
      }
    }
    final List<ItemPrediction> predictions =
        await classifyItems(_classifier, _items);
    if (!mounted) {
      return;
    }
    setState(() {
      _predictions = predictions;
      _reviewCount =
          predictions.where((ItemPrediction p) => p.needsReview).length;
    });
  }

  ItemClassifier _resolveClassifier() {
    try {
      return Provider.of<ItemClassifier>(context, listen: false);
    } catch (_) {
      return ItemClassifier();
    }
  }

  /// Membuka layar review dengan prediksi yang baru dihitung.
  ///
  /// Satu-satunya titik navigasi keluar layar ini.
  void _openReview() {
    Navigator.push(
      context,
      appRoute(
        ReviewTransactionScreen(scan: widget.scan, predictions: _predictions),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    ThemeScope.watch(context);
    final bool ready = _classifier.isReady;

    return Scaffold(
      key: ValueKey<AppPalette>(AppColors.palette),
      backgroundColor: AppColors.bg,
      body: SafeArea(
        bottom: false,
        child: Column(
          children: <Widget>[
            AppTopBar(
              title: 'Klasifikasi Kategori',
              subtitle: ready ? 'Katalog + model on-device' : 'Klasifikasi manual',
              onBack: () => Navigator.maybePop(context),
            ),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(22, 6, 22, 24),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    _StoreSummary(scan: widget.scan),
                    const SizedBox(height: 16),
                    _ReceiptPhotoSection(scan: widget.scan),
                    _ModelCard(isReady: ready),
                    if (_reviewCount > 0) ...<Widget>[
                      const SizedBox(height: 12),
                      _ReviewNotice(count: _reviewCount),
                    ],
                    const SizedBox(height: 18),
                    SectionHeader(
                      title: 'Hasil Klasifikasi',
                      trailing: Text(
                        '${_predictions.length} item',
                        style: TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w500,
                          color: AppColors.textMuted,
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    if (_predictions.isEmpty)
                      const _NoItemsCard()
                    else
                      for (int i = 0; i < _predictions.length; i++)
                        _ClassificationCard(
                          item: _items[i],
                          prediction: _predictions[i],
                        ),
                  ],
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(22, 8, 22, 22),
              child: PrimaryButton(
                label: 'Lanjut ke Review',
                icon: Icons.arrow_forward,
                onPressed: _openReview,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Ringkasan toko, tanggal dan metode bayar yang dibaca OCR.
class _StoreSummary extends StatelessWidget {
  const _StoreSummary({required this.scan});

  final OcrScanResult scan;

  @override
  Widget build(BuildContext context) {
    final DateTime? date = scan.parsed.date;
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(18),
      ),
      child: Row(
        children: <Widget>[
          const IconBox(icon: Icons.storefront_outlined),
          const SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  scan.parsed.store,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 15,
                    fontWeight: FontWeight.w700,
                    color: AppColors.textDark,
                  ),
                ),
                const SizedBox(height: 3),
                Text(
                  date != null
                      ? '${formatDateTime(date)} • ${scan.parsed.paymentMethod}'
                      : 'Hasil OCR • ${scan.parsed.paymentMethod}',
                  style: TextStyle(fontSize: 12, color: AppColors.textMuted),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// Foto struk supaya hasil klasifikasi bisa dicek terhadap struk aslinya.
///
/// Tidak menampilkan apa pun bila foto tidak tersedia, sehingga struk tanpa
/// gambar tidak menyisakan celah kosong.
class _ReceiptPhotoSection extends StatelessWidget {
  const _ReceiptPhotoSection({required this.scan});

  final OcrScanResult scan;

  @override
  Widget build(BuildContext context) {
    final String path = scan.sourcePath;
    if (path.isEmpty || !ReceiptImageStore.exists(path)) {
      return const SizedBox.shrink();
    }

    return Padding(
      padding: const EdgeInsets.only(bottom: 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          SectionHeader(
            title: 'Foto Struk',
            trailing: Text(
              'Ketuk untuk memperbesar',
              style: TextStyle(
                fontSize: 11.5,
                fontWeight: FontWeight.w500,
                color: AppColors.textMuted,
              ),
            ),
          ),
          const SizedBox(height: 12),
          ReceiptPhotoPreview(
            imagePath: path,
            heroTag: 'classification-receipt-photo',
            height: 180,
          ),
        ],
      ),
    );
  }
}

/// Status kesiapan [ItemClassifier] (`isReady`).
class _ModelCard extends StatelessWidget {
  const _ModelCard({required this.isReady});

  /// True bila model sudah termuat dan boleh dipakai [ItemClassifier.classify].
  final bool isReady;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: AppColors.card,
        borderRadius: BorderRadius.circular(20),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(
                  color: AppColors.navy,
                  borderRadius: BorderRadius.circular(13),
                ),
                child: Icon(Icons.hub_outlined, size: 21, color: AppColors.orange),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      isReady
                          ? 'Katalog + Model Kategori'
                          : 'Klasifikasi Manual',
                      style: TextStyle(
                        fontSize: 14.5,
                        fontWeight: FontWeight.w700,
                        color: AppColors.textDark,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      isReady
                          ? 'Cocok katalog produk, lalu model linear • on-device'
                          : 'Model belum siap • kategori perlu dicek manual',
                      style: TextStyle(
                        fontSize: 11.5,
                        color: AppColors.textMuted,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),
          _ModelStatus(isReady: isReady),
        ],
      ),
    );
  }
}

class _ModelStatus extends StatelessWidget {
  const _ModelStatus({required this.isReady});

  final bool isReady;

  @override
  Widget build(BuildContext context) {
    final Color accent = isReady ? AppColors.green : AppColors.amber;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: AppColors.iconBox,
        borderRadius: BorderRadius.circular(13),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            isReady ? Icons.verified_outlined : Icons.info_outline,
            size: 18,
            color: accent,
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              isReady
                  ? 'Model aktif: dijalankan on-device.'
                  : 'Model belum selesai dimuat; hasil di bawah bersifat '
                      'perkiraan.',
              style: TextStyle(
                fontSize: 11.5,
                height: 1.35,
                color: AppColors.textLabel,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Memberi tahu berapa item yang perlu dikonfirmasi di layar review.
class _ReviewNotice extends StatelessWidget {
  const _ReviewNotice({required this.count});

  final int count;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: AppColors.amber.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: <Widget>[
          Icon(Icons.rule_folder_outlined, size: 20, color: AppColors.amber),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              '$count item perlu dicek karena keyakinannya rendah atau model '
              'belum siap. Perbaiki kategorinya di langkah review.',
              style: TextStyle(
                fontSize: 12,
                height: 1.4,
                color: AppColors.textLabel,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _NoItemsCard extends StatelessWidget {
  const _NoItemsCard();

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: <Widget>[
          Icon(Icons.info_outline, color: AppColors.amber),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              'OCR tidak menemukan baris item yang bisa diklasifikasi. '
              'Anda masih bisa menambah item secara manual di langkah review.',
              style: TextStyle(
                fontSize: 12.5,
                height: 1.4,
                color: AppColors.textLabel,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Satu baris item beserta prediksinya, plus penanda "Perlu dicek".
class _ClassificationCard extends StatelessWidget {
  const _ClassificationCard({required this.item, required this.prediction});

  final ParsedItem item;
  final ItemPrediction prediction;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _PredictionCard(item: item, prediction: prediction),
        if (prediction.needsReview)
          Padding(
            padding: const EdgeInsets.only(left: 4, right: 4, bottom: 12),
            child: Row(
              children: <Widget>[
                Icon(Icons.info_outline, size: 13, color: AppColors.amber),
                const SizedBox(width: 6),
                Text(
                  'Perlu dicek',
                  style: TextStyle(
                    fontSize: 11.5,
                    fontWeight: FontWeight.w600,
                    color: AppColors.amber,
                  ),
                ),
              ],
            ),
          ),
      ],
    );
  }
}

/// Kartu satu item: nama, kategori aplikasi, label model dan bilah keyakinan.
class _PredictionCard extends StatelessWidget {
  const _PredictionCard({required this.item, required this.prediction});

  final ParsedItem item;
  final ItemPrediction prediction;

  @override
  Widget build(BuildContext context) {
    // Nama kategori aplikasi berasal dari id, bukan dari label model: model
    // punya label yang tidak semuanya ada di taksonomi aplikasi.
    final String categoryName = kCategoryNameForId(prediction.categoryId);
    final Category c = categoryByName(categoryName);
    final bool needsReview = prediction.needsReview;

    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: AppColors.card,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              IconBox(
                icon: c.icon,
                size: 38,
                iconSize: 19,
                background: c.color.withValues(alpha: 0.14),
                color: c.color,
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      item.name,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w700,
                        color: AppColors.textDark,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      '${prediction.topLabel} • ${_sourceLabel(prediction.source)}',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 11,
                        color: AppColors.textMuted,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              CategoryChip(category: categoryName, dense: true),
            ],
          ),
          const SizedBox(height: 13),
          Row(
            children: <Widget>[
              Text(
                needsReview ? 'Keyakinan (perlu dicek)' : 'Keyakinan',
                style: TextStyle(
                  fontSize: 11,
                  color: needsReview ? AppColors.amber : AppColors.textMuted,
                  fontWeight: needsReview ? FontWeight.w700 : FontWeight.w400,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(
                    // `confidence` selalu 0.0 pada jalur fallback, jadi bilah
                    // kosong adalah sinyal yang benar: tidak ada tebakan.
                    value: prediction.confidence.clamp(0.0, 1.0),
                    minHeight: 7,
                    backgroundColor: AppColors.track,
                    valueColor: AlwaysStoppedAnimation<Color>(c.color),
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Text(
                '${(prediction.confidence * 100).round()}%',
                style: TextStyle(
                  fontSize: 11.5,
                  fontWeight: FontWeight.w700,
                  color: AppColors.textDark,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  /// Asal prediksi, supaya pengguna tahu seberapa jauh boleh percaya.
  static String _sourceLabel(ItemPredictionSource source) {
    switch (source) {
      case ItemPredictionSource.catalog:
        return 'katalog';
      case ItemPredictionSource.model:
        return 'model';
      case ItemPredictionSource.fallback:
        return 'tanpa model';
    }
  }
}
