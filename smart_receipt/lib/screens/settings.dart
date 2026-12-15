import 'package:flutter/material.dart';

import '../theme/app_colors.dart';
import '../theme/currency_controller.dart';
import '../navigation/app_nav.dart';
import '../widgets/app_widgets.dart';
import '../theme/theme_controller.dart';

/// Screen 12 - Settings.
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  @override
  void initState() {
    super.initState();
    themeController.addListener(_onThemeChanged);
  }

  @override
  void dispose() {
    themeController.removeListener(_onThemeChanged);
    super.dispose();
  }

  void _onThemeChanged() {
    if (mounted) {
      setState(() {});
    }
  }

  /// Bottom-sheet picker for the display currency. Only the symbol changes —
  /// amounts are never converted — and the choice persists via the controller.
  Future<void> _pickCurrency(BuildContext context) async {
    final String? picked = await showModalBottomSheet<String>(
      context: context,
      backgroundColor: AppColors.bg,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (BuildContext ctx) => SafeArea(
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
            const Padding(
              padding: EdgeInsets.fromLTRB(22, 18, 22, 10),
              child: Text(
                'Pilih Mata Uang',
                style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(22, 0, 22, 8),
              child: Text(
                'Hanya simbol yang berubah, nilai tidak dikonversi.',
                style: TextStyle(fontSize: 12, color: AppColors.textMuted),
              ),
            ),
            for (final CurrencyOption option in currencyController.options)
              ListTile(
                leading: SizedBox(
                  width: 48,
                  child: Text(
                    option.symbol,
                    style: const TextStyle(
                        fontSize: 15, fontWeight: FontWeight.w700),
                  ),
                ),
                title: Text(option.label),
                trailing: option.code == currencyController.code
                    ? Icon(Icons.check_circle, color: AppColors.green)
                    : null,
                onTap: () => Navigator.pop(ctx, option.code),
              ),
            const SizedBox(height: 8),
          ],
          ),
        ),
      ),
    );
    if (picked != null) {
      await currencyController.setCode(picked);
      if (mounted) {
        setState(() {});
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      key: ValueKey<AppPalette>(AppColors.palette),
      backgroundColor: AppColors.bg,
      body: SafeArea(
        bottom: false,
        child: FloatingNavBody(
          nav: AppBottomNav(
            activeIndex: 4,
            onSelect: (int i) => navigateTab(context, i),
            onScan: () => openScan(context),
          ),
          child: Column(
          children: <Widget>[
            const AppTopBar(title: 'Pengaturan'),
            Expanded(
              child: SingleChildScrollView(
                padding: EdgeInsets.fromLTRB(
                  22,
                  6,
                  22,
                  24 + AppBottomNav.clearance(context),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    const _ProfileCard(),
                    const SizedBox(height: 20),
                    _SettingsGroup(
                      children: <Widget>[
                        _SwitchTile(
                          icon: Icons.dark_mode_outlined,
                          title: 'Mode Gelap',
                          value: themeController.isDark,
                          onChanged: themeController.setDark,
                        ),
                        const _Divider(),
                        _LinkTile(
                          icon: Icons.payments_outlined,
                          title: 'Mata Uang',
                          trailingText:
                              '${currencyController.code.toUpperCase()} (${currencyController.symbol})',
                          onTap: () => _pickCurrency(context),
                        ),
                        const _Divider(),
                        const _LinkTile(
                          icon: Icons.language_outlined,
                          title: 'Bahasa',
                          trailingText: 'Indonesia',
                        ),
                        const _Divider(),
                        const _LinkTile(
                          icon: Icons.info_outline,
                          title: 'Tentang Aplikasi',
                          trailingText: '1.0.0',
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
        ),
      ),
    );
  }
}

class _ProfileCard extends StatelessWidget {
  const _ProfileCard();

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: AppColors.card,
        borderRadius: BorderRadius.circular(20),
      ),
      child: Row(
        children: <Widget>[
          Container(
            width: 54,
            height: 54,
            decoration: BoxDecoration(
              color: AppColors.avatarColor('Rian Pratama'),
              shape: BoxShape.circle,
            ),
            child: Center(
              child: Text(
                'R',
                style: TextStyle(
                  fontSize: 22,
                  fontWeight: FontWeight.w800,
                  color: Colors.white,
                ),
              ),
            ),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  'Rian Pratama',
                  style: TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w700,
                    color: AppColors.textDark,
                  ),
                ),
                const SizedBox(height: 3),
                Text(
                  'rian@student.polinema.ac.id',
                  style: TextStyle(fontSize: 12, color: AppColors.textMuted),
                ),
              ],
            ),
          ),
          Icon(Icons.chevron_right, size: 22, color: AppColors.textMuted),
        ],
      ),
    );
  }
}

/// Rounded card that groups the settings rows, with a hairline between them.
class _SettingsGroup extends StatelessWidget {
  const _SettingsGroup({required this.children});

  final List<Widget> children;

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: AppColors.card,
        borderRadius: BorderRadius.circular(18),
      ),
      child: Column(children: children),
    );
  }
}

class _Divider extends StatelessWidget {
  const _Divider();

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(left: 64),
      child: Divider(height: 1, color: AppColors.border),
    );
  }
}

/// A settings row: icon, title, optional current value.
///
/// No chevron and no tap target. Every row that used this widget either opens
/// a screen that does not exist yet or cannot be changed at all, so the chevron
/// promised an action that never happened.
class _LinkTile extends StatelessWidget {
  const _LinkTile({
    required this.icon,
    required this.title,
    this.trailingText,
    this.onTap,
  });

  final IconData icon;
  final String title;
  final String? trailingText;

  /// Optional: when set the whole tile is tappable (currency picker). Tiles
  /// without it stay inert and lose the ripple.
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final Widget row = Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      child: Row(
        children: <Widget>[
          IconBox(
            icon: icon,
            size: 36,
            iconSize: 18,
            background: AppColors.iconBox,
            color: AppColors.iconMuted,
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Text(
              title,
              style: TextStyle(
                fontSize: 14,
                fontWeight: FontWeight.w600,
                color: AppColors.textDark,
              ),
            ),
          ),
          if (trailingText != null)
            Text(
              trailingText!,
              style: TextStyle(fontSize: 12.5, color: AppColors.textMuted),
            ),
          if (onTap != null) const SizedBox(width: 4),
          if (onTap != null)
            Icon(
              Icons.chevron_right,
              size: 18,
              color: AppColors.textMuted,
            ),
        ],
      ),
    );
    if (onTap == null) return row;
    return InkWell(onTap: onTap, child: row);
  }
}

class _SwitchTile extends StatelessWidget {
  const _SwitchTile({
    required this.icon,
    required this.title,
    required this.value,
    required this.onChanged,
  });

  final IconData icon;
  final String title;
  final bool value;
  final ValueChanged<bool> onChanged;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      child: Row(
        children: <Widget>[
          IconBox(icon: icon, size: 36, iconSize: 18),
          const SizedBox(width: 14),
          Expanded(
            child: Text(
              title,
              style: TextStyle(
                fontSize: 14,
                fontWeight: FontWeight.w600,
                color: AppColors.textDark,
              ),
            ),
          ),
          Switch(
            value: value,
            onChanged: onChanged,
            activeThumbColor: Colors.white,
            activeTrackColor: AppColors.switchActive,
            materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
        ],
      ),
    );
  }
}
