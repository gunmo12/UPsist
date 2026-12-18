import 'package:flutter/material.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';

class VoiceFeatureSettings {
  static const key = 'upsist.voiceCorrectionDisabled';
  static const _storage = FlutterSecureStorage();
  static Future<bool> loadDisabled() async =>
      await _storage.read(key: key) == 'true';
  static Future<void> saveDisabled(bool value) =>
      _storage.write(key: key, value: value.toString());
}

class VoiceFeatureOption extends StatelessWidget {
  const VoiceFeatureOption({
    super.key,
    required this.disabled,
    required this.onChanged,
  });
  final bool disabled;
  final ValueChanged<bool?>? onChanged;
  @override
  Widget build(BuildContext context) => SwitchListTile.adaptive(
    key: const Key('voice-feature-switch'),
    contentPadding: EdgeInsets.zero,
    secondary: const Icon(Icons.mic_none_rounded, color: Color(0xFF171717)),
    title: const Text(
      '음성 교정 사용',
      style: TextStyle(fontWeight: FontWeight.w600, color: Color(0xFF171717)),
    ),
    subtitle: const Text(
      '녹음·파일로 음성을 교정할 수 있어요.',
      style: TextStyle(color: Color(0xFF777777), fontSize: 13),
    ),
    activeThumbColor: Colors.white,
    activeTrackColor: const Color(0xFF176B3A),
    value: !disabled,
    onChanged: onChanged == null ? null : (enabled) => onChanged!(!enabled),
  );
}
