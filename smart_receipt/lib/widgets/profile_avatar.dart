import 'dart:io';

import 'package:flutter/material.dart';

import '../theme/app_colors.dart';

/// Circular profile avatar: the stored photo when there is one, otherwise the
/// user's initial on a deterministic colour derived from [name].
class ProfileAvatar extends StatelessWidget {
  const ProfileAvatar({
    super.key,
    required this.name,
    this.avatarPath,
    this.size = 40,
  });

  final String name;
  final String? avatarPath;
  final double size;

  String get _initial {
    final String trimmed = name.trim();
    if (trimmed.isEmpty) {
      return 'R';
    }
    return trimmed.substring(0, 1).toUpperCase();
  }

  @override
  Widget build(BuildContext context) {
    final Widget fallback = Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: AppColors.avatarColor(name),
        shape: BoxShape.circle,
      ),
      alignment: Alignment.center,
      child: Text(
        _initial,
        style: TextStyle(
          fontSize: size * 0.4,
          fontWeight: FontWeight.w800,
          color: Colors.white,
        ),
      ),
    );

    final String? path = avatarPath;
    if (path == null || path.isEmpty || !File(path).existsSync()) {
      return fallback;
    }

    return ClipOval(
      child: Image.file(
        File(path),
        width: size,
        height: size,
        fit: BoxFit.cover,
        errorBuilder: (BuildContext context, Object error, StackTrace? stack) =>
            fallback,
      ),
    );
  }
}
