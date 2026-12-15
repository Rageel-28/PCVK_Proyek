import 'dart:io';

import 'package:path_provider/path_provider.dart';

/// Keeps the profile photo in the app's documents directory.
///
/// `image_picker` hands back a file in the app's temporary directory, which the
/// OS is free to purge at any time. Copying the picked image into managed
/// storage keeps the avatar durable across restarts, the same way
/// [ReceiptImageStore] does for receipt photos.
class ProfileAvatarStore {
  ProfileAvatarStore({Directory? directory}) : _override = directory;

  /// Injected in tests so nothing touches the real documents directory.
  final Directory? _override;

  static const String _folder = 'profile_images';

  Future<Directory> _targetDirectory() async {
    final Directory base = _override ?? await getApplicationDocumentsDirectory();
    final Directory dir = Directory('${base.path}/$_folder');
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    return dir;
  }

  /// Copies [sourcePath] into permanent storage and returns the new path.
  ///
  /// Returns [sourcePath] unchanged when it is already inside the managed
  /// folder, and `null` when the source is missing or the copy fails.
  Future<String?> persist(String? sourcePath) async {
    if (sourcePath == null || sourcePath.isEmpty) {
      return null;
    }
    final File source = File(sourcePath);
    if (!source.existsSync()) {
      return null;
    }

    final Directory dir = await _targetDirectory();
    if (source.parent.absolute.path == dir.absolute.path) {
      return source.path;
    }

    final String extension = _extensionOf(sourcePath);
    final String name =
        'avatar_${DateTime.now().millisecondsSinceEpoch}$extension';
    final File target = File('${dir.path}/$name');
    try {
      await source.copy(target.path);
      return target.path;
    } catch (_) {
      return null;
    }
  }

  /// Deletes a stored avatar, if it is one we manage.
  Future<void> remove(String? imagePath) async {
    if (imagePath == null || imagePath.isEmpty) {
      return;
    }
    final Directory dir = await _targetDirectory();
    final File file = File(imagePath);
    if (file.parent.absolute.path != dir.absolute.path) {
      return;
    }
    if (file.existsSync()) {
      try {
        await file.delete();
      } catch (_) {
        // A leftover file is harmless; never fail an avatar change over it.
      }
    }
  }

  /// Whether [imagePath] still points at a readable file.
  static bool exists(String? imagePath) {
    if (imagePath == null || imagePath.isEmpty) {
      return false;
    }
    return File(imagePath).existsSync();
  }

  static String _extensionOf(String path) {
    final int dot = path.lastIndexOf('.');
    if (dot < 0 || dot == path.length - 1) {
      return '.jpg';
    }
    final String ext = path.substring(dot).toLowerCase();
    const Set<String> allowed = <String>{'.jpg', '.jpeg', '.png', '.heic'};
    return allowed.contains(ext) ? ext : '.jpg';
  }
}
