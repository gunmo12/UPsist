import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:upsist_mobile/main.dart';
import 'package:upsist_mobile/voice_feature_settings.dart';
import 'package:upsist_mobile/voice_practice.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() {
    FlutterSecureStorage.setMockInitialValues({
      'upsist.serverUrl': 'https://test.run.app',
      'upsist.accessToken': 'test-only',
    });
    testerHandler(const MethodChannel('flutter_tts'), (_) async => 1);
    testerHandler(
      const MethodChannel('plugin.csdcorp.com/speech_to_text'),
      (_) async => null,
    );
  });
  testWidgets('checking option blocks voice entry and persists after restart', (
    tester,
  ) async {
    await tester.pumpWidget(const MaterialApp(home: UpsistHome()));
    await tester.pumpAndSettle();
    expect(
      tester
          .widget<TextButton>(
            find.byKey(const Key('open-voice-correction')),
          )
          .onPressed,
      isNotNull,
    );
    await tester.tap(find.byTooltip('설정'));
    await tester.pumpAndSettle();
    final option = find.byKey(const Key('voice-feature-switch'));
    expect(find.text('음성 교정 사용'), findsOneWidget);
    expect(find.text('녹음·파일로 음성을 교정할 수 있어요.'), findsOneWidget);
    expect(tester.widget<SwitchListTile>(option).value, isTrue);
    await tester.tap(option);
    await tester.pumpAndSettle();
    expect(await VoiceFeatureSettings.loadDisabled(), isTrue);
    await tester.tapAt(const Offset(200, 20));
    await tester.pumpAndSettle();
    expect(
      tester
          .widget<TextButton>(
            find.byKey(const Key('open-voice-correction')),
          )
          .onPressed,
      isNull,
    );
    expect(
      tester
          .widget<IconButton>(
            find
                .ancestor(
                  of: find.byTooltip('한국어 음성으로 입력'),
                  matching: find.byType(IconButton),
                )
                .first,
          )
          .onPressed,
      isNull,
    );
    expect(
      tester.widget<TextField>(find.byType(TextField).first).enabled,
      isNot(false),
    );
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
    await tester.pumpWidget(const MaterialApp(home: UpsistHome()));
    await tester.pumpAndSettle();
    expect(
      tester
          .widget<TextButton>(
            find.byKey(const Key('open-voice-correction')),
          )
          .onPressed,
      isNull,
    );
    await tester.tap(find.byTooltip('설정'));
    await tester.pumpAndSettle();
    expect(tester.widget<SwitchListTile>(option).value, isFalse);
    await tester.tap(option);
    await tester.pumpAndSettle();
    expect(await VoiceFeatureSettings.loadDisabled(), isFalse);
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();
    expect(
      tester
          .widget<TextButton>(
            find.byKey(const Key('open-voice-correction')),
          )
          .onPressed,
      isNotNull,
    );
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
  });
  testWidgets('voice practice retains microphone permission handling', (
    tester,
  ) async {
    testerHandler(
      const MethodChannel('com.llfbandit.record/messages'),
      (call) async => call.method == 'hasPermission' ? false : null,
    );
    await tester.pumpWidget(
      const MaterialApp(
        home: VoicePracticePage(
          url: 'https://example.invalid',
          original: '안녕하세요',
          corrected: '반갑습니다',
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byType(SwitchListTile), findsNothing);
    final button = find.widgetWithText(ElevatedButton, '원문 녹음');
    await tester.ensureVisible(button);
    await tester.pumpAndSettle();
    await tester.tap(button);
    await tester.pumpAndSettle();
    expect(find.textContaining('마이크 권한을 확인'), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
  });
}

void testerHandler(
  MethodChannel channel,
  Future<dynamic> Function(MethodCall) handler,
) {
  TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
      .setMockMethodCallHandler(channel, handler);
}
