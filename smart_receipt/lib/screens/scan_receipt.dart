import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

import '../theme/app_colors.dart';
import '../navigation/app_route.dart';
import '../widgets/app_widgets.dart';
import 'ocr_processing.dart';
import '../ocr/image_quality.dart';
import '../widgets/receipt_mock.dart';
import '../theme/theme_controller.dart';

/// Screen 2 - Scan Receipt.
///
/// Captures a real receipt image from the device camera or gallery, then hands
/// the file path to the OCR pipeline.
class ScanReceiptScreen extends StatefulWidget {
  const ScanReceiptScreen({super.key});

  @override
  State<ScanReceiptScreen> createState() => _ScanReceiptScreenState();
}

class _ScanReceiptScreenState extends State<ScanReceiptScreen> {
  final ImagePicker _picker = ImagePicker();
  bool _busy = false;

  Future<void> _capture(ImageSource source) async {
    if (_busy) {
      return;
    }
    setState(() => _busy = true);
    try {
      final bool fromGallery = source == ImageSource.gallery;
      final XFile? picked = await _picker.pickImage(
        source: source,
        // The camera is framed tightly, so a 2400px cap keeps memory in check
        // without hurting legibility. A gallery photo is full-resolution and the
        // receipt may occupy only part of it, so it is capped higher than a
        // capture — but still at the preprocessor's own limit (3000px), because
        // anything larger is resized away before OCR. Capping here instead of
        // after decode avoids holding a 16+ MP bitmap in memory, which is what
        // makes a modern phone photo fail on a memory-tight device.
        maxWidth: fromGallery ? 3000 : 2400,
        maxHeight: fromGallery ? 3000 : 2400,
        imageQuality: fromGallery ? 100 : 92,
      );
      if (picked == null) {
        return;
      }
      if (!mounted) {
        return;
      }

      // Reject a photo that plainly holds no paper — a desk, a keyboard, the
      // floor — before spending time on OCR. The check is deliberately lenient
      // and the user can always choose to continue.
      bool hasPaper = true;
      try {
        hasPaper = await ImagePreprocessor().containsReceiptPaper(picked.path);
      } catch (_) {
        hasPaper = true; // never block the flow on a preprocessing hiccup
      }
      if (!hasPaper) {
        if (!mounted) {
          return;
        }
        final bool proceed = await _confirmWithoutReceipt();
        if (!proceed || !mounted) {
          return;
        }
      }

      if (!mounted) {
        return;
      }
      Navigator.pushReplacement(
        context,
        appRoute(OcrProcessingScreen(imagePath: picked.path)),
      );
    } on PlatformException catch (e) {
      if (!mounted) {
        return;
      }
      final bool denied = e.code == 'photo_access_denied' ||
          e.code == 'camera_access_denied' ||
          (e.message ?? '').toLowerCase().contains('permission');
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            denied
                ? 'Akses galeri ditolak. Aktifkan di Pengaturan › Smart Receipt '
                    '› Foto.'
                : 'Gagal mengambil gambar: ${e.message ?? e.code}',
          ),
        ),
      );
    } catch (e) {
      if (!mounted) {
        return;
      }
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Gagal mengambil gambar: $e')),
      );
    } finally {
      if (mounted) {
        setState(() => _busy = false);
      }
    }
  }

  /// Asks whether to continue when the photo shows no obvious receipt paper.
  Future<bool> _confirmWithoutReceipt() async {
    final bool? proceed = await showDialog<bool>(
      context: context,
      builder: (BuildContext context) => AlertDialog(
        title: const Text('Struk tidak terdeteksi'),
        content: const Text(
          'Foto ini tampaknya tidak berisi struk. Pastikan struk terlihat '
          'utuh dan mengisi sebagian besar bingkai, dengan latar yang tidak '
          'terlalu gelap.',
        ),
        actions: <Widget>[
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Foto Ulang'),
          ),
          TextButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Lanjutkan'),
          ),
        ],
      ),
    );
    return proceed ?? false;
  }

  @override
  Widget build(BuildContext context) {
    ThemeScope.watch(context);
    return Scaffold(
      key: ValueKey<AppPalette>(AppColors.palette),
      backgroundColor: AppColors.bg,
      body: SafeArea(
        bottom: false,
        child: Column(
          children: <Widget>[
            AppTopBar(
              title: 'Scan Struk',
              subtitle: 'Ambil foto struk belanja',
              onBack: () => Navigator.maybePop(context),
            ),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(22, 6, 22, 20),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    const _Viewfinder(),
                    const SizedBox(height: 18),
                    const _TipCard(),
                  ],
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(22, 6, 22, 22),
              child: Column(
                children: <Widget>[
                  PrimaryButton(
                    label: _busy ? 'Memproses…' : 'Ambil Foto',
                    icon: Icons.photo_camera_outlined,
                    onPressed: _busy ? null : () => _capture(ImageSource.camera),
                  ),
                  const SizedBox(height: 12),
                  SecondaryButton(
                    label: 'Pilih dari Galeri',
                    icon: Icons.image_outlined,
                    onPressed:
                        _busy ? null : () => _capture(ImageSource.gallery),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _Viewfinder extends StatelessWidget {
  const _Viewfinder();

  @override
  Widget build(BuildContext context) {
    return AspectRatio(
      aspectRatio: 0.84,
      child: Container(
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(24),
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: AppColors.viewfinderGradient,
          ),
        ),
        child: Stack(
          children: <Widget>[
            Center(
              child: Opacity(
                opacity: 0.9,
                child: Transform.rotate(
                  angle: -0.02,
                  child: const ReceiptMock(width: 156),
                ),
              ),
            ),
            Positioned(top: 16, left: 16, child: _corner(top: true, left: true)),
            Positioned(top: 16, right: 16, child: _corner(top: true, right: true)),
            Positioned(bottom: 16, left: 16, child: _corner(bottom: true, left: true)),
            Positioned(bottom: 16, right: 16, child: _corner(bottom: true, right: true)),
            const Positioned(
              top: 20,
              left: 20,
              right: 20,
              child: Row(
                children: <Widget>[
                  _Pill(label: 'AUTO', icon: Icons.auto_awesome),
                  Spacer(),
                  _RoundIcon(icon: Icons.flash_on),
                  SizedBox(width: 10),
                  _RoundIcon(icon: Icons.grid_on),
                ],
              ),
            ),
            const Positioned(
              left: 0,
              right: 0,
              bottom: 26,
              child: Text(
                'Posisikan struk di dalam bingkai',
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontSize: 12.5,
                  fontWeight: FontWeight.w600,
                  color: Color(0xFFC7CBD6),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _corner({bool top = false, bool left = false, bool bottom = false, bool right = false}) {
    return Container(
      width: 34,
      height: 34,
      decoration: BoxDecoration(
        border: Border(
          top: top ? BorderSide(color: AppColors.orange, width: 3) : BorderSide.none,
          bottom: bottom ? BorderSide(color: AppColors.orange, width: 3) : BorderSide.none,
          left: left ? BorderSide(color: AppColors.orange, width: 3) : BorderSide.none,
          right: right ? BorderSide(color: AppColors.orange, width: 3) : BorderSide.none,
        ),
        borderRadius: BorderRadius.only(
          topLeft: top && left ? const Radius.circular(10) : Radius.zero,
          topRight: top && right ? const Radius.circular(10) : Radius.zero,
          bottomLeft: bottom && left ? const Radius.circular(10) : Radius.zero,
          bottomRight: bottom && right ? const Radius.circular(10) : Radius.zero,
        ),
      ),
    );
  }
}

class _Pill extends StatelessWidget {
  const _Pill({required this.label, required this.icon});

  final String label;
  final IconData icon;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: AppColors.orange,
        borderRadius: BorderRadius.circular(20),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(icon, size: 14, color: const Color(0xFF3A2A00)),
          const SizedBox(width: 5),
          Text(
            label,
            style: const TextStyle(
              fontSize: 10.5,
              fontWeight: FontWeight.w800,
              letterSpacing: 0.5,
              color: Color(0xFF3A2A00),
            ),
          ),
        ],
      ),
    );
  }
}

class _RoundIcon extends StatelessWidget {
  const _RoundIcon({required this.icon});

  final IconData icon;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 34,
      height: 34,
      decoration: BoxDecoration(
        color: Colors.white.withValues(alpha: 0.12),
        shape: BoxShape.circle,
      ),
      child: Icon(icon, size: 18, color: Colors.white),
    );
  }
}

class _TipCard extends StatelessWidget {
  const _TipCard();

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: AppColors.promoBg,
        borderRadius: BorderRadius.circular(20),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Icon(Icons.lightbulb_outline, size: 18, color: AppColors.amber),
              SizedBox(width: 8),
              Text(
                'Tips hasil OCR terbaik',
                style: TextStyle(
                  fontSize: 13.5,
                  fontWeight: FontWeight.w700,
                  color: AppColors.textDark,
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          const _Tip(text: 'Pastikan seluruh struk berada di dalam bingkai'),
          const _Tip(text: 'Gunakan pencahayaan yang cukup, hindari bayangan'),
          const _Tip(text: 'Tahan kamera stabil agar teks tidak buram'),
        ],
      ),
    );
  }
}

class _Tip extends StatelessWidget {
  const _Tip({required this.text});

  final String text;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 8),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Container(
            margin: const EdgeInsets.only(top: 5),
            width: 6,
            height: 6,
            decoration: BoxDecoration(
              color: AppColors.amber,
              shape: BoxShape.circle,
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              text,
              style: TextStyle(
                fontSize: 12.5,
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
