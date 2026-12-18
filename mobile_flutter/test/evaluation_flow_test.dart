import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:record/record.dart';
import 'package:upsist_mobile/main.dart';
import 'package:upsist_mobile/correction_history.dart';
import 'package:upsist_mobile/voice_pitch.dart';
import 'package:upsist_mobile/voice_practice.dart' show pcmToWav;

class _FakeRecorder implements AudioRecorder {
  _FakeRecorder({this.grantPermission = true});

  final bool grantPermission;
  int hasPermissionCalls = 0;
  int startStreamCalls = 0;
  int stopCalls = 0;
  int cancelCalls = 0;

  @override
  Future<bool> hasPermission({bool request = true}) async {
    hasPermissionCalls++;
    return grantPermission;
  }

  @override
  Future<Stream<Uint8List>> startStream(RecordConfig config) async {
    startStreamCalls++;
    final pcm = Uint8List(32000);
    for (var i = 0; i < pcm.length; i += 2) {
      pcm[i] = 0x20;
      pcm[i + 1] = 0x05;
    }
    return Stream<Uint8List>.value(pcm);
  }

  @override
  Future<String?> stop() async {
    stopCalls++;
    return null;
  }

  @override
  Future<void> cancel() async {
    cancelCalls++;
  }

  @override
  Future<void> dispose() async {}

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

const rubric = {
  'politeness': 27,
  'clarity': 28,
  'naturalness': 18,
  'context_fit': 18,
  'score': 91,
  'summary': '배려가 담긴 명확한 부탁이에요.',
  'strengths': ['질문형으로 부드럽게 부탁했어요.'],
  'suggestions': <String>[],
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(() {
    FlutterSecureStorage.setMockInitialValues({
      'upsist.serverUrl': 'https://test.run.app',
      'upsist.accessToken': 'test-app-token',
    });
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('flutter_tts'),
          (_) async => 1,
        );
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('com.upsist.mobile/pcm'),
          (_) async => null,
        );
  });

  test('score must equal the valid rubric sum', () {
    expect(EvaluationResult.fromJson(rubric).score, 91);
    for (final bad in [
      {...rubric, 'score': 99},
      {...rubric, 'clarity': 40},
      {...rubric, 'strengths': <String>[]},
    ]) {
      expect(
        () => EvaluationResult.fromJson(bad),
        throwsA(isA<UpsistApiException>()),
      );
    }
  });

  // PCM-SERVER-01: RewritePage mic unified onto primary PCM -> /voice/transcribe
  // path (replaces legacy speech_to_text initialization and recognizerNotAvailable fallback tests).
  testWidgets(
    'voice input mic starts PCM recording directly and transcribes via /voice/transcribe without calling speech_to_text',
    (tester) async {
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );
      final apiCalls = <String>[];
      final api = UpsistApi(
        client: MockClient((request) async {
          apiCalls.add(request.url.path);
          return http.Response(
            jsonEncode({'text': '단일 경로 마이크 테스트 문장'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );
      final recorder = _FakeRecorder();
      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api, recorder: recorder)),
      );
      await tester.pumpAndSettle();
      final microphone = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        microphone,
        150,
        scrollable: find
            .descendant(
              of: find.byType(CustomScrollView),
              matching: find.byType(Scrollable),
            )
            .first,
      );
      await tester.tap(microphone);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));
      expect(speechCalls, isEmpty);
      expect(recorder.startStreamCalls, 1);
      expect(find.byType(VoicePitchPage), findsNothing);
      expect(find.byTooltip('음성 입력 완료'), findsOneWidget);
      expect(find.byKey(const Key('cancel-voice-input')), findsOneWidget);
      await tester.tap(find.byIcon(Icons.stop_rounded));
      for (var i = 0; i < 10; i++) {
        await tester.pump(const Duration(milliseconds: 50));
      }
      expect(speechCalls, isEmpty);
      expect(apiCalls, ['/voice/transcribe']);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '단일 경로 마이크 테스트 문장',
      );
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  // PCM-SERVER-01: Verifies text combine + 1000-char limit, server failure preservation,
  // and connection gate before permission/recording without speech_to_text calls.
  testWidgets(
    'voice input combines text with 1000-char cap, preserves input on server failure, and skips recording when server is unconfigured',
    (tester) async {
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      var failNext = false;
      final api = UpsistApi(
        client: MockClient((request) async {
          if (failNext) {
            return http.Response(
              jsonEncode({'detail': '전사 서버 오류'}),
              500,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response(
            jsonEncode({'text': List.filled(1005, '가').join()}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );
      final recorder = _FakeRecorder();
      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api, recorder: recorder)),
      );
      await tester.pumpAndSettle();

      Future<void> dragOuterScroll({required double dy}) async {
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        final dragStart = Offset(scrollRect.left + 8, scrollRect.center.dy);
        final textField = find.byType(TextField);
        if (textField.evaluate().isNotEmpty) {
          expect(tester.getRect(textField.first).contains(dragStart), isFalse);
        }
        await tester.dragFrom(dragStart, Offset(0, dy));
        await tester.pumpAndSettle();
      }

      Future<void> expectBottomErrorVisible(String message) async {
        final errorFinder = find.text(message);
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        for (var i = 0; i < 12; i++) {
          if (errorFinder.evaluate().isNotEmpty) {
            final rect = tester.getRect(errorFinder);
            if (rect.top >= scrollRect.top &&
                rect.bottom <= scrollRect.bottom) {
              break;
            }
          }
          await dragOuterScroll(dy: -180);
        }
        expect(errorFinder, findsOneWidget);
        final rect = tester.getRect(errorFinder);
        expect(rect.top, greaterThanOrEqualTo(scrollRect.top));
        expect(rect.bottom, lessThanOrEqualTo(scrollRect.bottom));
      }

      Future<void> scrollBackToInput(Finder target) async {
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        for (var i = 0; i < 12; i++) {
          if (target.evaluate().isNotEmpty) {
            final rect = tester.getRect(target);
            if (rect.top >= scrollRect.top &&
                rect.bottom <= scrollRect.bottom) {
              break;
            }
          }
          await dragOuterScroll(dy: 180);
        }
        expect(target, findsOneWidget);
      }

      await tester.enterText(find.byType(TextField).first, '기존 문장');
      await tester.pumpAndSettle();

      Future<void> recordAndFinish() async {
        final mic = find.byTooltip('한국어 음성으로 입력');
        await scrollBackToInput(mic);
        await tester.tap(mic);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(find.byIcon(Icons.stop_rounded));
        for (var i = 0; i < 10; i++) {
          await tester.pump(const Duration(milliseconds: 50));
        }
      }

      // 1) Existing text + over-limit transcription truncates at 1000 chars with notice.
      await recordAndFinish();
      final textAfterCap = tester
          .widget<TextField>(find.byType(TextField).first)
          .controller!
          .text;
      expect(textAfterCap.startsWith('기존 문장 가'), isTrue);
      expect(textAfterCap.characters.length, 1000);
      await expectBottomErrorVisible(
        '음성 입력은 기존 문장과 합쳐 1,000자까지 입력할 수 있어요.',
      );

      // 2) Server failure preserves existing input and surfaces error.
      final messageField = find.byType(TextField).first;
      await scrollBackToInput(messageField);
      await tester.enterText(messageField, '보존할 입력 문장');
      await tester.pumpAndSettle();
      failNext = true;
      await recordAndFinish();
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '보존할 입력 문장',
      );
      await expectBottomErrorVisible('전사 서버 오류');

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();

      // 3) Unconfigured server URL shows connection guidance without calling permission or recorder.
      final disconnectedRecorder = _FakeRecorder();
      await tester.pumpWidget(
        MaterialApp(
          home: RewritePage(
            api: api,
            recorder: disconnectedRecorder,
            settings: const ServerSettings(serverUrl: ''),
          ),
        ),
      );
      await tester.pumpAndSettle();
      final mic = find.byTooltip('한국어 음성으로 입력');
      await scrollBackToInput(mic);
      await tester.tap(mic);
      await tester.pumpAndSettle();
      expect(disconnectedRecorder.hasPermissionCalls, 0);
      expect(disconnectedRecorder.startStreamCalls, 0);
      await expectBottomErrorVisible(
        '앱 연결 정보가 준비되지 않았어요. 최신 설치 파일로 업데이트해 주세요.',
      );
      expect(speechCalls, isEmpty);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  test('WAV playback validates bounds and format before native playback', () {
    final pcm = Uint8List(32000);
    expect(wavToPcm(pcmToWav(pcm)), pcm);
    expect(() => wavToPcm(Uint8List(44)), throwsFormatException);
    final wrong = pcmToWav(pcm);
    ByteData.sublistView(wrong).setUint32(24, 44100, Endian.little);
    expect(() => wavToPcm(wrong), throwsFormatException);
  });

  test('history serializes concurrent saves and retains latest 100', () async {
    await Future.wait(
      List.generate(
        105,
        (i) => CorrectionHistory.add(
          original: '원문 $i',
          corrected: '교정 $i',
          voiceMode: i.isEven,
        ),
      ),
    );
    final entries = await CorrectionHistory.load();
    expect(entries.length, 100);
    expect(entries.first['original'], '원문 104');
    expect(entries.last['original'], '원문 5');
  });

  for (final oldMode in <String?>[null, 'text', 'voice']) {
    testWidgets(
      'unified input opens for previous mode $oldMode and keeps the draft',
      (tester) async {
        FlutterSecureStorage.setMockInitialValues({
          'upsist.serverUrl': 'https://test.run.app',
          'upsist.accessToken': 'test-app-token',
          if (oldMode != null) 'upsist.preferredMode': oldMode,
        });
        await tester.pumpWidget(const MaterialApp(home: UpsistHome()));
        await tester.pumpAndSettle();
        expect(find.text('주로 어떤 방식으로 사용할까요?'), findsNothing);
        expect(find.text('문장 교정'), findsOneWidget);
        expect(find.byType(NavigationBar), findsNothing);
        expect(find.byTooltip('설정'), findsOneWidget);
        expect(find.byType(RewritePage), findsOneWidget);
        expect(find.byTooltip('한국어 음성으로 입력'), findsOneWidget);
        expect(find.text('음성 교정'), findsOneWidget);
        expect(
          find.byKey(const Key('open-voice-correction')),
          findsOneWidget,
        );
        await tester.enterText(
          find.byType(TextField).first,
          '교수님 하루만 미뤄주시면 안돼요?',
        );
        await tester.tap(find.byTooltip('설정'));
        await tester.pumpAndSettle();
        expect(find.text('시작 화면 변경'), findsNothing);
        await CorrectionHistory.add(
          original: '로그 원문',
          corrected: '로그 교정 결과',
          voiceMode: false,
        );
        await tester.tap(find.text('교정 로그'));
        await tester.pumpAndSettle();
        expect(find.text('로그 교정 결과'), findsOneWidget);
        await tester.pageBack();
        await tester.pumpAndSettle();
        await tester.tapAt(const Offset(200, 20));
        await tester.pumpAndSettle();
        expect(
          tester
              .widget<TextField>(find.byType(TextField).first)
              .controller!
              .text,
          '교수님 하루만 미뤄주시면 안돼요?',
        );
        await tester.pumpWidget(const SizedBox());
        await tester.pumpAndSettle();
      },
    );
  }

  testWidgets(
    'evaluate first, keep original without rewriting, then refine only on explicit request',
    (tester) async {
      final calls = <String>[];
      final api = UpsistApi(
        client: MockClient((request) async {
          calls.add(request.url.path);
          final data = jsonDecode(request.body) as Map<String, dynamic>;
          switch (request.url.path) {
            case '/analyze':
              return http.Response(
                jsonEncode({
                  'recipients': ['교수님', '친구', '선배'],
                  'purposes': ['부탁', '사과', '안내'],
                  'tones': ['정중하게', '간단하게', '편하게'],
                }),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              );
            case '/evaluate':
              expect(data['recipient'], '상대방 미지정');
              expect(data['purpose'], '원래 의도 유지');
              expect(data['tone'], '자연스럽게');
              return http.Response(
                jsonEncode(rubric),
                200,
                headers: {'content-type': 'application/json'},
              );
            case '/rewrite':
              return http.Response(
                jsonEncode({
                  'corrected': '교수님, 하루 연장 부탁드립니다.',
                  'reason': '정중하게 정리했어요.',
                }),
                200,
                headers: {'content-type': 'application/json'},
              );
            case '/refine':
              expect(data['message'], '교수님 하루만 미뤄주세요');
              expect(data['current_text'], '교수님, 하루 연장 부탁드립니다.');
              expect(data['instruction'], '더 짧게 부탁해');
              return http.Response(
                jsonEncode({
                  'corrected': '교수님, 하루 연장 가능할까요?',
                  'reason': '짧게 반영했어요.',
                }),
                200,
                headers: {'content-type': 'application/json'},
              );
          }
          return http.Response('{}', 404);
        }),
      );
      await tester.pumpWidget(MaterialApp(home: RewritePage(api: api)));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('start-correction')), findsOneWidget);
      expect(find.text('문장 교정 시작하기'), findsOneWidget);
      await tester.enterText(find.byType(TextField).first, '교수님 하루만 미뤄주세요');
      await tester.pumpAndSettle();
      Future<void> tap(String text) async {
        final finder = find.text(text);
        expect(find.byType(CustomScrollView), findsOneWidget);
        expect(find.byType(Scrollable).first, findsOneWidget);
        await tester.scrollUntilVisible(
          finder,
          250,
          scrollable: find
              .descendant(
                of: find.byType(CustomScrollView),
                matching: find.byType(Scrollable),
              )
              .first,
        );
        await tester.ensureVisible(finder);
        await tester.pumpAndSettle();
        await tester.tap(finder);
        await tester.pumpAndSettle();
      }

      await tap('문장 교정 시작하기');
      expect(calls, ['/evaluate']);
      expect(find.byKey(const Key('evaluation-score')), findsNothing);
      expect(find.text('91 / 100'), findsNothing);
      expect(find.text(rubric['summary'] as String), findsNothing);
      await tap('수정하지 않고 그대로 쓸게요');
      expect(calls.contains('/rewrite'), isFalse);
      await tester.scrollUntilVisible(
        find.byKey(const Key('kept-original')),
        -200,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.byKey(const Key('kept-original')), findsOneWidget);
      await tap('수정해서 보여줘요');
      expect(calls.last, '/rewrite');
      expect(calls.contains('/analyze'), isFalse);
      await tester.scrollUntilVisible(
        find.byKey(const Key('refinement-input')),
        300,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.enterText(
        find.byKey(const Key('refinement-input')),
        '더 짧게 부탁해',
      );
      await tap('요청 반영해서 다시 수정');
      expect(calls.last, '/refine');
      expect(calls.where((v) => v == '/rewrite').length, 1);
      expect(find.byTooltip('결과 읽어주기'), findsOneWidget);
      final history = await CorrectionHistory.load();
      expect(history.length, 2);
      expect(history.first['corrected'], '교수님, 하루 연장 가능할까요?');
      expect(history.first['instruction'], '더 짧게 부탁해');
      expect(history.first['mode'], '텍스트');
      expect(history.first.containsKey('score'), isFalse);
      await tester.scrollUntilVisible(
        find.byKey(const Key('clear-correction')),
        -250,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('clear-correction')));
      await tester.pumpAndSettle();
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        isEmpty,
      );
      expect(find.byKey(const Key('refinement-input')), findsNothing);
      expect((await CorrectionHistory.load()).length, 2);
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'below threshold rewrites automatically without choices or visible evaluation',
    (tester) async {
      final calls = <String>[];
      final api = UpsistApi(
        client: MockClient((request) async {
          calls.add(request.url.path);
          expect(
            (jsonDecode(request.body) as Map<String, dynamic>)['situation'],
            '교수님께 기한 연장을 부탁하는 상황',
          );
          expect(
            (jsonDecode(request.body) as Map<String, dynamic>)['recipient'],
            '상대방 미지정',
          );
          final body = request.url.path == '/evaluate'
              ? {
                  ...rubric,
                  'score': 79,
                  'politeness': 25,
                  'clarity': 22,
                  'naturalness': 16,
                  'context_fit': 16,
                }
              : {'corrected': '하루만 연장해 주실 수 있을까요?', 'reason': '부드럽게 정리했어요.'};
          return http.Response(
            jsonEncode(body),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );
      await tester.pumpWidget(MaterialApp(home: RewritePage(api: api)));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField).first, '하루만 미뤄줘');
      await tester.ensureVisible(find.byKey(const Key('context-settings')));
      await tester.tap(find.text('상황·상대방·목적·말투'));
      await tester.pumpAndSettle();
      expect(find.byType(SwitchListTile), findsNWidgets(4));
      for (final name in ['situation', 'recipient', 'purpose', 'tone']) {
        expect(find.byKey(ValueKey('context-$name-input')), findsNothing);
      }
      await tester.ensureVisible(
        find.byKey(const ValueKey('context-situation-switch')),
      );
      await tester.tap(find.byKey(const ValueKey('context-situation-switch')));
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byKey(const ValueKey('context-situation-input')),
        '교수님께 기한 연장을 부탁하는 상황',
      );
      await tester.ensureVisible(
        find.byKey(const ValueKey('context-recipient-switch')),
      );
      await tester.tap(find.byKey(const ValueKey('context-recipient-switch')));
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byKey(const ValueKey('context-recipient-input')),
        '교수님',
      );
      await tester.ensureVisible(
        find.byKey(const ValueKey('context-recipient-switch')),
      );
      await tester.tap(find.byKey(const ValueKey('context-recipient-switch')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('context-recipient-input')),
        findsNothing,
      );
      await tester.tap(find.byKey(const ValueKey('context-recipient-switch')));
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<TextField>(
              find.byKey(const ValueKey('context-recipient-input')),
            )
            .controller!
            .text,
        '교수님',
      );
      await tester.tap(find.byKey(const ValueKey('context-recipient-switch')));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.text('상황·상대방·목적·말투'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('상황·상대방·목적·말투'));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('start-correction')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('start-correction')));
      await tester.pumpAndSettle();
      expect(calls, ['/evaluate', '/rewrite']);
      expect(find.text('수정하지 않고 그대로 쓸게요'), findsNothing);
      expect(find.text('79 / 100'), findsNothing);
      expect(find.text(rubric['summary'] as String), findsNothing);
      await tester.scrollUntilVisible(
        find.text('하루만 연장해 주실 수 있을까요?'),
        250,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('하루만 연장해 주실 수 있을까요?'), findsOneWidget);
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'voice transform requires consent and handles denied microphone permission',
    (tester) async {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.llfbandit.record/messages'),
            (call) async => call.method == 'hasPermission' ? false : null,
          );
      await tester.pumpWidget(
        const MaterialApp(
          home: VoicePitchPage(url: 'https://test.run.app'),
        ),
      );
      await tester.pumpAndSettle();
      final button = find.byKey(const Key('voice-record-button'));
      expect(find.byType(SwitchListTile), findsNothing);
      await tester.ensureVisible(button);
      await tester.tap(button);
      await tester.pumpAndSettle();
      expect(find.textContaining('마이크 권한을 확인'), findsOneWidget);
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );
}
