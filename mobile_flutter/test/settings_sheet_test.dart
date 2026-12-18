import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:upsist_mobile/main.dart';
import 'package:upsist_mobile/voice_feature_settings.dart';
import 'package:upsist_mobile/voice_pitch.dart';
import 'package:upsist_mobile/voice_practice.dart' show pcmToWav;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    FlutterSecureStorage.setMockInitialValues({
      'upsist.serverUrl': 'https://test.run.app',
      'upsist.accessToken': 'test-token',
    });
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('flutter_tts'),
          (_) async => 1,
        );
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('plugin.csdcorp.com/speech_to_text'),
          (_) async => null,
        );
  });

  testWidgets(
    'main screen matches design 07 layout and opens content-fitted modal settings sheet',
    (tester) async {
      await tester.pumpWidget(const MaterialApp(home: UpsistHome()));
      await tester.pumpAndSettle();

      expect(find.byType(NavigationBar), findsNothing);
      expect(find.byTooltip('교정 로그'), findsNothing);
      expect(find.text('문장 교정'), findsOneWidget);
      expect(find.text('음성 교정'), findsOneWidget);
      expect(find.byKey(const Key('open-voice-correction')), findsOneWidget);
      expect(find.byKey(const Key('clear-correction')), findsOneWidget);
      expect(find.text('0 / 1000'), findsOneWidget);
      expect(find.text('선택한 항목 없음'), findsOneWidget);

      final gearButton = find.byKey(const Key('open-settings-button'));
      expect(gearButton, findsOneWidget);
      expect(find.byTooltip('설정'), findsOneWidget);

      // Top-right placement check and touch target >= 48x48
      final gearRect = tester.getRect(gearButton);
      final cloudRect = tester.getRect(find.byTooltip('연결 상태'));
      expect(gearRect.left, greaterThan(cloudRect.left));
      expect(gearRect.width, greaterThanOrEqualTo(48));
      expect(gearRect.height, greaterThanOrEqualTo(48));

      // Primary button is brand green
      final startButton = tester.widget<ElevatedButton>(
        find.byKey(const Key('start-correction')),
      );
      expect(
        startButton.style?.backgroundColor?.resolve(<WidgetState>{}),
        const Color(0xFF176B3A),
      );

      // Semantics label '설정'
      final semanticsHandle = tester.ensureSemantics();
      expect(find.bySemanticsLabel('설정'), findsWidgets);
      semanticsHandle.dispose();

      // Dynamic char counter + keyboard dismissal when opening settings
      final messageField = find.byType(TextField).first;
      await tester.tap(messageField);
      await tester.enterText(messageField, '교수님 안녕하세요');
      await tester.pump();
      expect(find.text('9 / 1000'), findsOneWidget);
      expect(
        tester.widget<EditableText>(find.byType(EditableText).first).focusNode.hasFocus,
        isTrue,
      );

      await tester.tap(gearButton);
      await tester.pumpAndSettle();

      expect(
        tester.widget<EditableText>(find.byType(EditableText).first).focusNode.hasFocus,
        isFalse,
      );
      expect(find.byKey(const Key('settings-drag-header')), findsOneWidget);
      expect(find.byKey(const Key('settings-drag-handle')), findsOneWidget);
      expect(find.text('음성 교정 사용'), findsOneWidget);
      expect(find.text('녹음·파일로 음성을 교정할 수 있어요.'), findsOneWidget);
      expect(find.text('이 기기에 저장한 교정 기록'), findsOneWidget);
      expect(find.text('UPsist $upsistAppVersion'), findsOneWidget);

      // Content-fitted height leaves ample darkened screen above handle bar (no big empty gap)
      final headerRect = tester.getRect(find.byKey(const Key('settings-drag-header')));
      expect(headerRect.top, greaterThan(220));

      // Rounded top corners and contrasting light-gray handle bar
      final sheetMaterial = tester.widget<Material>(
        find.ancestor(
          of: find.byKey(const Key('settings-drag-header')),
          matching: find.byType(Material),
        ).first,
      );
      expect(
        sheetMaterial.borderRadius,
        const BorderRadius.vertical(top: Radius.circular(20)),
      );
      final handleContainer = tester.widget<Container>(
        find.byKey(const Key('settings-drag-handle')),
      );
      final handleDecoration = handleContainer.decoration! as BoxDecoration;
      expect(handleDecoration.color, isNot(Colors.white));
      expect(handleContainer.constraints?.maxWidth ?? 40, lessThanOrEqualTo(60));

      // Darkened modal barrier is present while sheet is open
      expect(
        tester.widgetList<ModalBarrier>(find.byType(ModalBarrier)).any(
          (b) => b.color == Colors.black54,
        ),
        isTrue,
      );

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'settings sheet closes via header drag, outer barrier tap, and Android back while blocking inner list drag conflict',
    (tester) async {
      await tester.pumpWidget(const MaterialApp(home: UpsistHome()));
      await tester.pumpAndSettle();

      // 1) Open and drag down slightly on header -> springs back and remains open
      await tester.tap(find.byTooltip('설정'));
      await tester.pumpAndSettle();
      await tester.drag(find.byKey(const Key('settings-drag-header')), const Offset(0, 24));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings-drag-header')), findsOneWidget);

      // 2) Dragging down on inner scroll body does NOT close sheet (no scroll/drag conflict)
      await tester.drag(find.byType(SingleChildScrollView).last, const Offset(0, 180));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings-drag-header')), findsOneWidget);

      // 3) Drag down on header past threshold -> closes sheet
      await tester.drag(find.byKey(const Key('settings-drag-header')), const Offset(0, 140));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings-drag-header')), findsNothing);

      // 4) Reopen and close via tapping outer darkened top area
      await tester.tap(find.byTooltip('설정'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings-drag-header')), findsOneWidget);
      await tester.tapAt(const Offset(200, 20));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings-drag-header')), findsNothing);

      // 5) Reopen and close via Android back button (pop route closes only sheet)
      await tester.tap(find.byTooltip('설정'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings-drag-header')), findsOneWidget);
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings-drag-header')), findsNothing);
      expect(find.byType(RewritePage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'collapsed context summary joins only active non-empty values and preserves draft/result across settings',
    (tester) async {
      final api = UpsistApi(
        client: MockClient((request) async {
          switch (request.url.path) {
            case '/evaluate':
              return http.Response(
                jsonEncode({
                  'score': 55,
                  'politeness': 15,
                  'clarity': 15,
                  'naturalness': 15,
                  'context_fit': 10,
                  'summary': '조금 더 정중하게 다듬을 수 있어요.',
                  'strengths': ['요청 목적이 분명해요.'],
                  'suggestions': ['완곡한 표현을 더해 보세요.'],
                }),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              );
            case '/rewrite':
              return http.Response(
                jsonEncode({
                  'corrected': '교수님, 혹시 과제 제출 기한을 하루만 연장해 주실 수 있을까요?',
                  'reason': '공손한 요청 표현으로 다듬었어요.',
                }),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              );
          }
          throw StateError('Unexpected path: ${request.url.path}');
        }),
      );

      var settingsOpen = false;
      var voiceDisabled = false;
      final notifier =
          ValueNotifier<({bool disabled, bool saving, String error})>((
            disabled: voiceDisabled,
            saving: false,
            error: '',
          ));

      await tester.pumpWidget(
        MaterialApp(
          home: StatefulBuilder(
            builder: (context, setHomeState) => RewritePage(
              active: !settingsOpen,
              voiceEnabled: !voiceDisabled,
              api: api,
              onOpenSettings: () async {
                setHomeState(() => settingsOpen = true);
                await showModalBottomSheet<void>(
                  context: context,
                  isScrollControlled: true,
                  useSafeArea: true,
                  isDismissible: true,
                  enableDrag: false,
                  backgroundColor: Colors.white,
                  builder: (_) => SafeArea(
                    child: ValueListenableBuilder(
                      valueListenable: notifier,
                      builder: (context, value, _) => VoiceFeatureOption(
                        disabled: value.disabled,
                        onChanged: (next) async {
                          if (next == null) return;
                          await VoiceFeatureSettings.saveDisabled(next);
                          voiceDisabled = next;
                          notifier.value = (
                            disabled: next,
                            saving: false,
                            error: '',
                          );
                          setHomeState(() {});
                        },
                      ),
                    ),
                  ),
                );
                if (context.mounted) {
                  setHomeState(() => settingsOpen = false);
                }
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Enter draft text
      await tester.enterText(
        find.byType(TextField).first,
        '교수님 하루만 미뤄주세요',
      );
      await tester.pumpAndSettle();
      expect(find.text('선택한 항목 없음'), findsOneWidget);

      // Enable switches, fill some fields, leave one active field empty
      await tester.tap(find.byKey(const Key('context-settings')));
      await tester.pumpAndSettle();
      for (final id in ['situation', 'recipient', 'purpose']) {
        final sw = find.byKey(ValueKey('context-$id-switch'));
        await tester.scrollUntilVisible(
          sw,
          100,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.tap(sw);
        await tester.pumpAndSettle();
      }
      // Leave situation blank, fill recipient & purpose
      await tester.enterText(
        find.byKey(const ValueKey('context-recipient-input')),
        '교수님',
      );
      await tester.enterText(
        find.byKey(const ValueKey('context-purpose-input')),
        '기한 연장 부탁',
      );
      await tester.pumpAndSettle();

      // Collapse context tile and verify summary omits empty/disabled items
      await tester.scrollUntilVisible(
        find.byKey(const Key('context-settings')),
        -100,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(find.byKey(const Key('context-settings')));
      await tester.pumpAndSettle();
      expect(find.text('교수님 · 기한 연장 부탁'), findsOneWidget);

      // Run correction to obtain rewrite result
      final startBtn = find.byKey(const Key('start-correction'));
      await tester.scrollUntilVisible(
        startBtn,
        100,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.tap(startBtn);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.text('공손한 요청 표현으로 다듬었어요.'),
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();

      // Open settings, toggle voice setting OFF (saveDisabled(true)), then close
      await tester.tap(find.byTooltip('설정'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('voice-feature-switch')));
      await tester.pumpAndSettle();
      expect(await VoiceFeatureSettings.loadDisabled(), isTrue);

      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();

      // Verify rewrite result, summary, context input, and draft text are all preserved
      await tester.scrollUntilVisible(
        find.text('공손한 요청 표현으로 다듬었어요.'),
        150,
        scrollable: find.byType(Scrollable).first,
      );
      expect(
        find.text(
          '교수님, 혹시 과제 제출 기한을 하루만 연장해 주실 수 있을까요?',
          findRichText: true,
        ),
        findsOneWidget,
      );
      await tester.scrollUntilVisible(
        find.byKey(const Key('context-summary')),
        -150,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('교수님 · 기한 연장 부탁'), findsOneWidget);
      await tester.scrollUntilVisible(
        find.byType(TextField).first,
        -150,
        scrollable: find.byType(Scrollable).first,
      );
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '교수님 하루만 미뤄주세요',
      );

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      notifier.dispose();
    },
  );

  testWidgets(
    'voice screen read-only transcript and modal edit sheet behaviors match design 07',
    (tester) async {
      final wav = pcmToWav(Uint8List(32000));
      final methods = <String>[];
      final pendingProsody = Completer<http.Response>();
      var prosodyCalls = 0;

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (call) async {
              methods.add(call.method);
              if (call.method == 'pickAudio') return wav;
              return null;
            },
          );

      final client = MockClient((request) async {
        if (request.url.path == '/voice/import') {
          return http.Response(
            jsonEncode({'wav_base64': base64Encode(wav)}),
            200,
          );
        }
        if (request.url.path == '/voice/transcribe') {
          return http.Response(
            jsonEncode({'text': '교수님 하루만 미뤄주시면 안돼요?'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        if (request.url.path == '/voice/prosody/v2/analyze') {
          prosodyCalls++;
          if (prosodyCalls == 1) {
            return http.Response(
              jsonEncode({
                'schema_version': 2,
                'status': 'kept',
                'audio_changed': false,
                'reason': '원본 억양이 자연스러워 그대로 유지했습니다.',
                'f0_method': 'pyin-10ms-v1',
                'alignment': {
                  'schema_version': 2,
                  'transcript': '교수님 하루만 미뤄주시면 안돼요?',
                  'language': 'ko',
                  'duration_seconds': 1.0,
                  'status': 'candidate',
                  'words': [
                    {
                      'id': 'w0',
                      'text': '교수님',
                      'start': 0.0,
                      'end': 0.3,
                      'confidence': 0.9,
                    },
                    {
                      'id': 'w1',
                      'text': '하루만',
                      'start': 0.3,
                      'end': 0.6,
                      'confidence': 0.9,
                    },
                    {
                      'id': 'w2',
                      'text': '미뤄주시면',
                      'start': 0.6,
                      'end': 0.8,
                      'confidence': 0.9,
                    },
                    {
                      'id': 'w3',
                      'text': '안돼요?',
                      'start': 0.8,
                      'end': 1.0,
                      'confidence': 0.9,
                    },
                  ],
                },
                'source_f0': [
                  for (var i = 0; i <= 100; i++)
                    {
                      'time': i * 0.01,
                      'f0_hz': i == 0 ? 180.0 : null,
                      'voiced': i == 0,
                      'confidence': i == 0 ? 0.9 : 0.1,
                    },
                ],
              }),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return pendingProsody.future;
        }
        throw StateError('Unexpected path: ${request.url.path}');
      });

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(url: 'https://test.run.app', client: client),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-upload-button')));
      await tester.pumpAndSettle();

      // Main voice screen shows read-only text (no TextField) + action buttons
      expect(find.byType(TextField), findsNothing);
      expect(find.text('교수님 하루만 미뤄주시면 안돼요?'), findsOneWidget);
      expect(find.text('원본 목소리'), findsOneWidget);
      expect(find.text('텍스트 수정'), findsOneWidget);

      // Start playback then open edit sheet -> active playback must stop
      await tester.tap(find.byKey(const Key('play-original-voice')));
      await tester.pumpAndSettle();
      expect(methods.contains('play'), isTrue);
      methods.clear();

      await tester.tap(find.byKey(const Key('edit-voice-transcript-button')));
      await tester.pumpAndSettle();
      expect(methods.contains('stop'), isTrue);
      expect(find.byKey(const Key('transcript-edit-drag-header')), findsOneWidget);
      expect(find.byKey(const Key('transcript-edit-drag-handle')), findsOneWidget);
      expect(find.text('18 / 1000'), findsOneWidget);

      // Typing in edit sheet does not change underlying confirmed text until applied
      await tester.enterText(
        find.byKey(const Key('voice-transcript-input')),
        '임시 수정 텍스트',
      );
      await tester.pump();
      expect(find.text('9 / 1000'), findsOneWidget);
      expect(find.text('교수님 하루만 미뤄주시면 안돼요?'), findsOneWidget);

      // Empty/1-char validation blocks apply without closing
      await tester.enterText(find.byKey(const Key('voice-transcript-input')), '   ');
      await tester.tap(find.byKey(const Key('apply-transcript-edit')));
      await tester.pumpAndSettle();
      expect(find.text('실제로 말한 내용을 2자 이상 입력해 주세요.'), findsOneWidget);
      expect(find.byKey(const Key('transcript-edit-drag-header')), findsOneWidget);

      // Cancel keeps original text unchanged
      await tester.tap(find.byKey(const Key('cancel-transcript-edit')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('transcript-edit-drag-header')), findsNothing);
      expect(find.text('교수님 하루만 미뤄주시면 안돼요?'), findsOneWidget);

      // Drag down header, tap outer barrier, Android back all preserve original text
      await tester.tap(find.byKey(const Key('edit-voice-transcript-button')));
      await tester.pumpAndSettle();
      await tester.drag(
        find.byKey(const Key('transcript-edit-drag-header')),
        const Offset(0, 140),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('transcript-edit-drag-header')), findsNothing);

      await tester.tap(find.byKey(const Key('edit-voice-transcript-button')));
      await tester.pumpAndSettle();
      await tester.tapAt(const Offset(200, 20));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('transcript-edit-drag-header')), findsNothing);

      await tester.tap(find.byKey(const Key('edit-voice-transcript-button')));
      await tester.pumpAndSettle();
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('transcript-edit-drag-header')), findsNothing);
      expect(find.text('교수님 하루만 미뤄주시면 안돼요?'), findsOneWidget);

      // Run prosody analysis
      final confirm = find.byKey(const Key('confirm-voice-transcript'));
      await tester.ensureVisible(confirm);
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      expect(prosodyCalls, 1);
      await tester.scrollUntilVisible(
        find.text('원본 억양이 자연스러워 그대로 유지했습니다.'),
        120,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('원본 억양이 자연스러워 그대로 유지했습니다.'), findsOneWidget);

      // Applying the exact same text preserves existing analysis without auto-rerunning
      final editBtn = find.byKey(const Key('edit-voice-transcript-button'));
      await tester.scrollUntilVisible(
        editBtn,
        -120,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(editBtn);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('apply-transcript-edit')));
      await tester.pumpAndSettle();
      expect(prosodyCalls, 1);
      expect(find.text('원본 억양이 자연스러워 그대로 유지했습니다.'), findsOneWidget);

      // Applying changed text invalidates existing analysis, keeps recording, does not auto-run
      await tester.tap(editBtn);
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byKey(const Key('voice-transcript-input')),
        '교수님 하루만 미뤄주세요',
      );
      await tester.tap(find.byKey(const Key('apply-transcript-edit')));
      await tester.pumpAndSettle();
      expect(prosodyCalls, 1);
      expect(find.text('교수님 하루만 미뤄주세요'), findsOneWidget);
      expect(find.text('원본 억양이 자연스러워 그대로 유지했습니다.'), findsNothing);
      expect(find.text('다시 녹음'), findsOneWidget);

      // While busy, edit button is disabled so ongoing work cannot collide
      await tester.tap(confirm);
      await tester.pump();
      expect(
        tester.widget<TextButton>(find.byKey(const Key('edit-voice-transcript-button'))).onPressed,
        isNull,
      );
      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pumpAndSettle();
      pendingProsody.complete(
        http.Response(jsonEncode({'detail': 'ignored'}), 500),
      );

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );
}
