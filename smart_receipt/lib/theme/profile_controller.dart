import 'package:flutter/widgets.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// App-wide profile state: the display name and the optional avatar photo.
///
/// There is no account in this app, so the profile is purely local. It mirrors
/// [themeController] / [currencyController]: a global [ChangeNotifier] whose
/// values survive a restart through SharedPreferences, with persistence
/// failures swallowed so widget tests (which have no plugin) still work.
class ProfileController extends ChangeNotifier {
  static const String _nameKey = 'profile_name';
  static const String _avatarKey = 'profile_avatar_path';

  /// Name shown on a fresh install. Kept as "Rian Pratama" so existing
  /// screenshots and tests ("Selamat datang, Rian") keep matching.
  static const String defaultName = 'Rian Pratama';

  String _name = defaultName;
  String? _avatarPath;

  String get name => _name;

  /// Path to the stored avatar photo, or null when the user has not picked one.
  String? get avatarPath => _avatarPath;

  /// First word of [name], used for the dashboard greeting.
  String get firstName {
    final String trimmed = _name.trim();
    if (trimmed.isEmpty) {
      return defaultName.split(' ').first;
    }
    return trimmed.split(RegExp(r'\s+')).first;
  }

  /// First letter of [name], used when there is no avatar photo.
  String get initial {
    final String trimmed = _name.trim();
    if (trimmed.isEmpty) {
      return 'R';
    }
    return trimmed.substring(0, 1).toUpperCase();
  }

  /// Stores a trimmed, non-empty name. Empty input is ignored so the profile
  /// can never end up nameless.
  Future<void> setName(String value) async {
    final String trimmed = value.trim();
    if (trimmed.isEmpty || trimmed == _name) {
      return;
    }
    _name = trimmed;
    notifyListeners();
    await _persist();
  }

  /// Points the avatar at [path] (managed storage), or clears it when null.
  Future<void> setAvatarPath(String? path) async {
    final String? next = (path == null || path.isEmpty) ? null : path;
    if (next == _avatarPath) {
      return;
    }
    _avatarPath = next;
    notifyListeners();
    await _persist();
  }

  /// Restores the saved profile. Safe to call before `runApp`.
  Future<void> load() async {
    try {
      final SharedPreferences prefs = await SharedPreferences.getInstance();
      final String? storedName = prefs.getString(_nameKey);
      final String? storedAvatar = prefs.getString(_avatarKey);
      bool changed = false;
      if (storedName != null && storedName.trim().isNotEmpty) {
        _name = storedName.trim();
        changed = true;
      }
      if (storedAvatar != null && storedAvatar.isNotEmpty) {
        _avatarPath = storedAvatar;
        changed = true;
      }
      if (changed) {
        notifyListeners();
      }
    } catch (_) {
      // No storage available (e.g. widget tests): keep the defaults.
    }
  }

  Future<void> _persist() async {
    try {
      final SharedPreferences prefs = await SharedPreferences.getInstance();
      await prefs.setString(_nameKey, _name);
      if (_avatarPath == null) {
        await prefs.remove(_avatarKey);
      } else {
        await prefs.setString(_avatarKey, _avatarPath!);
      }
    } catch (_) {
      // Best effort.
    }
  }
}

/// Single shared controller, like [themeController] and [currencyController].
final ProfileController profileController = ProfileController();

/// Exposes [profileController] to the widget tree so screens showing the
/// profile repaint when the name or photo changes.
class ProfileScope extends InheritedNotifier<ProfileController> {
  const ProfileScope({
    super.key,
    required ProfileController controller,
    required super.child,
  }) : super(notifier: controller);

  /// Marks the calling widget as depending on the profile.
  ///
  /// Falls back to the global controller when no scope is above this widget
  /// (widget tests push only the screen under test), matching [CurrencyScope].
  static ProfileController watch(BuildContext context) {
    final ProfileController? controller =
        context.dependOnInheritedWidgetOfExactType<ProfileScope>()?.notifier;
    return controller ?? profileController;
  }
}
