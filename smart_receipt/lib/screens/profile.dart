import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

import '../theme/app_colors.dart';
import '../theme/profile_controller.dart';
import '../services/profile_avatar_store.dart';
import '../widgets/app_widgets.dart';
import '../widgets/profile_avatar.dart';

/// Screen 13 - Profile: edit the display name and the avatar photo.
///
/// There is no account or login; everything edited here is stored locally
/// through [ProfileController] and shown on the Settings card and the
/// dashboard greeting.
class ProfileScreen extends StatefulWidget {
  const ProfileScreen({super.key, this.picker, this.avatarStore});

  /// Injected in tests; production uses a real [ImagePicker].
  final ImagePicker? picker;
  final ProfileAvatarStore? avatarStore;

  @override
  State<ProfileScreen> createState() => _ProfileScreenState();
}

class _ProfileScreenState extends State<ProfileScreen> {
  late final TextEditingController _nameController;
  late final ImagePicker _picker;
  late final ProfileAvatarStore _store;

  String? _nameError;
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    _nameController = TextEditingController(text: profileController.name);
    _picker = widget.picker ?? ImagePicker();
    _store = widget.avatarStore ?? ProfileAvatarStore();
  }

  @override
  void dispose() {
    _nameController.dispose();
    super.dispose();
  }

  Future<void> _pickAvatar() async {
    if (_busy) {
      return;
    }
    final bool hasPhoto = profileController.avatarPath != null;

    final String? action = await showModalBottomSheet<String>(
      context: context,
      backgroundColor: AppColors.bg,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (BuildContext ctx) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const Padding(
              padding: EdgeInsets.fromLTRB(22, 18, 22, 10),
              child: Text(
                'Foto Profil',
                style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
              ),
            ),
            ListTile(
              leading: Icon(
                Icons.photo_library_outlined,
                color: AppColors.textDark,
              ),
              title: Text(
                'Pilih dari Galeri',
                style: TextStyle(color: AppColors.textDark),
              ),
              onTap: () => Navigator.pop(ctx, 'gallery'),
            ),
            if (hasPhoto)
              ListTile(
                leading: Icon(Icons.delete_outline, color: AppColors.red),
                title: Text(
                  'Hapus Foto',
                  style: TextStyle(color: AppColors.red),
                ),
                onTap: () => Navigator.pop(ctx, 'remove'),
              ),
            const SizedBox(height: 8),
          ],
        ),
      ),
    );

    if (action == null || !mounted) {
      return;
    }

    if (action == 'remove') {
      final String? old = profileController.avatarPath;
      await profileController.setAvatarPath(null);
      await _store.remove(old);
      return;
    }

    if (action != 'gallery') {
      return;
    }

    setState(() => _busy = true);
    try {
      final XFile? picked = await _picker.pickImage(
        source: ImageSource.gallery,
        maxWidth: 512,
        maxHeight: 512,
        imageQuality: 85,
      );
      if (picked == null) {
        return;
      }
      final String? stored = await _store.persist(picked.path);
      if (stored == null) {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('Gagal menyimpan foto profil')),
          );
        }
        return;
      }
      final String? old = profileController.avatarPath;
      await profileController.setAvatarPath(stored);
      await _store.remove(old);
    } finally {
      if (mounted) {
        setState(() => _busy = false);
      }
    }
  }

  Future<void> _saveName() async {
    final String value = _nameController.text.trim();
    if (value.isEmpty) {
      setState(() => _nameError = 'Nama tidak boleh kosong');
      return;
    }
    setState(() => _nameError = null);
    FocusScope.of(context).unfocus();
    await profileController.setName(value);
    if (!mounted) {
      return;
    }
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('Nama disimpan'),
        duration: Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ProfileController profile = ProfileScope.watch(context);
    return Scaffold(
      key: ValueKey<AppPalette>(AppColors.palette),
      backgroundColor: AppColors.bg,
      body: SafeArea(
        child: Column(
          children: <Widget>[
            AppTopBar(
              title: 'Profil',
              onBack: () => Navigator.of(context).pop(),
            ),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(22, 10, 22, 28),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    Center(
                      child: GestureDetector(
                        onTap: _pickAvatar,
                        child: Stack(
                          clipBehavior: Clip.none,
                          children: <Widget>[
                            ProfileAvatar(
                              name: profile.name,
                              avatarPath: profile.avatarPath,
                              size: 104,
                            ),
                            Positioned(
                              right: -2,
                              bottom: -2,
                              child: Container(
                                width: 34,
                                height: 34,
                                decoration: BoxDecoration(
                                  color: AppColors.buttonBg,
                                  shape: BoxShape.circle,
                                  border: Border.all(
                                    color: AppColors.bg,
                                    width: 3,
                                  ),
                                ),
                                child: Icon(
                                  Icons.photo_camera_outlined,
                                  size: 16,
                                  color: AppColors.onButton,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    Center(
                      child: TextButton(
                        onPressed: _busy ? null : _pickAvatar,
                        child: Text(
                          'Ubah Foto',
                          style: TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                            color: AppColors.orange,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(height: 18),
                    SheetLabel('Nama'),
                    const SizedBox(height: 8),
                    Container(
                      decoration: BoxDecoration(
                        color: AppColors.card,
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(
                          color: _nameError == null
                              ? AppColors.border
                              : AppColors.red,
                          width: 1.2,
                        ),
                      ),
                      child: TextField(
                        controller: _nameController,
                        textCapitalization: TextCapitalization.words,
                        textInputAction: TextInputAction.done,
                        maxLength: 40,
                        onSubmitted: (_) => _saveName(),
                        onChanged: (_) {
                          if (_nameError != null) {
                            setState(() => _nameError = null);
                          }
                        },
                        inputFormatters: <TextInputFormatter>[
                          LengthLimitingTextInputFormatter(40),
                        ],
                        style: TextStyle(
                          fontSize: 14,
                          fontWeight: FontWeight.w600,
                          color: AppColors.textDark,
                        ),
                        decoration: InputDecoration(
                          isDense: true,
                          counterText: '',
                          contentPadding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 14,
                          ),
                          hintText: 'Masukkan nama',
                          hintStyle: TextStyle(
                            fontSize: 13.5,
                            fontWeight: FontWeight.w400,
                            color: AppColors.textMuted,
                          ),
                          border: InputBorder.none,
                        ),
                      ),
                    ),
                    if (_nameError != null) ...<Widget>[
                      const SizedBox(height: 6),
                      Text(
                        _nameError!,
                        style: TextStyle(fontSize: 11.5, color: AppColors.red),
                      ),
                    ],
                    const SizedBox(height: 24),
                    PrimaryButton(
                      label: 'Simpan',
                      icon: Icons.check,
                      onPressed: _saveName,
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
