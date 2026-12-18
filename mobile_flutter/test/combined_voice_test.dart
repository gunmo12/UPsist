import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:upsist_mobile/voice_pitch.dart';
import 'package:upsist_mobile/voice_practice.dart' show pcmToWav;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  for (final steps in [-2, 2]) {
    testWidgets(
      'voice-only review and manual pitch $steps never rewrite spoken words',
      (tester) async {
        FlutterSecureStorage.setMockInitialValues({});
        final wav = pcmToWav(Uint8List(32000));
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(
              const MethodChannel('com.upsist.mobile/pcm'),
              (call) async => call.method == 'pickAudio' ? wav : null,
            );
        final calls = <String>[];
        var feedbackRequests = 0;
        final client = MockClient((request) async {
          calls.add(request.url.path);
          if (request.url.path == '/voice/prosody/v2/analyze') {
            final payload = jsonDecode(request.body) as Map;
            expect(payload.containsKey('tone'), isFalse);
            expect(payload.containsKey('purpose'), isFalse);
            expect(payload['transcript'], '하루만 더 미뤄줘');
          }
          if (request.url.path == '/voice/analyze' && feedbackRequests++ == 0) {
            return http.Response(
              jsonEncode({'detail': '다른 녹음을 분석 중입니다.'}),
              503,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          final body = switch (request.url.path) {
            '/voice/import' => {'wav_base64': base64Encode(wav)},
            '/voice/prosody/v2/analyze' => {
              'schema_version': 2,
              'audio_changed': false,
              'status': 'unavailable',
              'reason': '시간 정렬 모델 미준비 · 원본 유지',
              'f0_method': 'pyin-10ms-v1',
              'alignment': {
                'schema_version': 2,
                'language': 'ko',
                'transcript': '하루만 더 미뤄줘',
                'duration_seconds': 1.0,
                'status': 'unavailable',
                'words': [],
              },
              'source_f0': [
                for (var i = 0; i <= 100; i++)
                  {
                    'time': i * 0.01,
                    'f0_hz': null,
                    'voiced': false,
                    'confidence': 0.0,
                  },
              ],
            },
            '/voice/transform' => {
              'wav_base64': base64Encode(wav),
              'semitones': (jsonDecode(request.body) as Map)['semitones'],
            },
            '/voice/analyze' => {
              'duration_seconds': 2.0,
              'syllables_per_second': 3.5,
              'pause_count': 1,
              'quiet_ratio': 0.15,
            },
            '/voice/transcribe' => {'text': '하루만 미뤄줘'},
            _ => throw StateError(
              'Unexpected non-voice request: ${request.url.path}',
            ),
          };
          return http.Response(
            jsonEncode(body),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        });
        await tester.pumpWidget(
          MaterialApp(
            home: VoicePitchPage(url: 'https://test.run.app', client: client),
          ),
        );
        await tester.pumpAndSettle();
        final upload = find.text('파일 불러오기');
        await tester.ensureVisible(upload);
        await tester.pumpAndSettle();
        await tester.tap(upload);
        await tester.pumpAndSettle();
        // Upload must stop at transcription: no evaluation, rewrite or synthesis
        // until the user reviews and explicitly submits the recognized words.
        expect(calls, ['/voice/import', '/voice/transcribe']);
        expect(find.byKey(const Key('voice-transcript-display')), findsOneWidget);
        expect(find.byKey(const Key('voice-transcript-input')), findsNothing);
        await tester.tap(find.byKey(const Key('edit-voice-transcript-button')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('voice-transcript-input')), findsOneWidget);
        await tester.enterText(
          find.byKey(const Key('voice-transcript-input')),
          '하루만 더 미뤄줘',
        );
        await tester.tap(find.byKey(const Key('apply-transcript-edit')));
        await tester.pumpAndSettle();
        expect(calls, ['/voice/import', '/voice/transcribe']);
        final confirm = find.byKey(const Key('confirm-voice-transcript'));
        await tester.ensureVisible(confirm);
        await tester.pumpAndSettle();
        await tester.tap(confirm);
        await tester.pumpAndSettle();
        expect(calls, [
          '/voice/import',
          '/voice/transcribe',
          '/voice/prosody/v2/analyze',
        ]);
        expect(find.text('상황·상대방·목적·말투'), findsNothing);
        expect(find.text('교정 문장 복사'), findsNothing);
        final feedback = find.text('말 빠르기·쉼 분석하기');
        await tester.scrollUntilVisible(
          feedback,
          100,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();
        await tester.tap(feedback);
        await tester.pumpAndSettle();
        expect(find.text('다른 녹음을 분석 중입니다.'), findsOneWidget);
        expect(find.text('교정 문장 복사'), findsNothing);
        await tester.tap(feedback);
        await tester.pumpAndSettle();
        expect(find.text('말 빠르기 추정: 3.5 음절/초'), findsOneWidget);
        expect(find.text('지금은 목소리를 조정하지 못했어요.'), findsOneWidget);
        expect(find.text('시간 정렬 모델 미준비 · 원본 유지'), findsNothing);
        final manual = find.text('음정 직접 조절');
        await tester.scrollUntilVisible(
          manual,
          100,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();
        await tester.tap(manual);
        await tester.pumpAndSettle();
        tester.widget<Slider>(find.byType(Slider)).onChanged!(steps.toDouble());
        await tester.pumpAndSettle();
        final transform = find.text('선택한 음정으로 변환');
        await tester.ensureVisible(transform);
        await tester.pumpAndSettle();
        await tester.tap(transform);
        await tester.pumpAndSettle();
        expect(calls.last, '/voice/transform');
        expect(
          tester
              .widget<OutlinedButton>(
                find.widgetWithText(OutlinedButton, '음정 조절 음성 듣기'),
              )
              .onPressed,
          isNotNull,
        );
        expect(find.text('억양 교정 음성 듣기'), findsNothing);
        expect(find.text('지금은 목소리를 조정하지 못했어요.'), findsOneWidget);
        expect(find.text('시간 정렬 모델 미준비 · 원본 유지'), findsNothing);
        final callsBeforeEdit = calls.length;
        final editButton = find.byKey(const Key('edit-voice-transcript-button'));
        await tester.scrollUntilVisible(
          editButton,
          -250,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.tap(editButton);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('voice-transcript-input')),
          '',
        );
        await tester.tap(find.byKey(const Key('apply-transcript-edit')));
        await tester.pumpAndSettle();
        expect(find.text('실제로 말한 내용을 2자 이상 입력해 주세요.'), findsOneWidget);
        await tester.enterText(
          find.byKey(const Key('voice-transcript-input')),
          '하루만 더 미뤄줄래요',
        );
        await tester.tap(find.byKey(const Key('apply-transcript-edit')));
        await tester.pumpAndSettle();
        expect(calls.length, callsBeforeEdit);
        expect(find.text('교정 문장 복사'), findsNothing);
        expect(find.text('지금은 목소리를 조정하지 못했어요.'), findsNothing);
        expect(tester.widget<ElevatedButton>(confirm).onPressed, isNotNull);
        await tester.pumpWidget(const SizedBox());
        await tester.pumpAndSettle();
      },
    );
  }

  testWidgets('failed transcription allows review retry without correction', (
    tester,
  ) async {
    final wav = pcmToWav(Uint8List(32000));
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('com.upsist.mobile/pcm'),
          (call) async => call.method == 'pickAudio' ? wav : null,
        );
    final calls = <String>[];
    var transcriptions = 0;
    final client = MockClient((request) async {
      calls.add(request.url.path);
      if (request.url.path == '/voice/import') {
        return http.Response(
          jsonEncode({'wav_base64': base64Encode(wav)}),
          200,
        );
      }
      if (request.url.path == '/voice/transcribe') {
        if (transcriptions++ == 0) {
          return http.Response(
            jsonEncode({'detail': '받아쓰기 실패'}),
            503,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        return http.Response(
          jsonEncode({'text': '다시 확인할 문장'}),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }
      fail('Unconfirmed transcript sent to ${request.url.path}');
    });
    await tester.pumpWidget(
      MaterialApp(
        home: VoicePitchPage(url: 'https://test.run.app', client: client),
      ),
    );
    await tester.tap(find.text('파일 불러오기'));
    await tester.pumpAndSettle();
    final editButton = find.byKey(const Key('edit-voice-transcript-button'));
    await tester.ensureVisible(editButton);
    await tester.tap(editButton);
    await tester.pumpAndSettle();
    await tester.enterText(
      find.byKey(const Key('voice-transcript-input')),
      '직접 확인한 원문',
    );
    await tester.tap(find.byKey(const Key('apply-transcript-edit')));
    await tester.pumpAndSettle();
    expect(find.text('직접 확인한 원문'), findsOneWidget);
    expect(calls, ['/voice/import', '/voice/transcribe']);
    FocusManager.instance.primaryFocus?.unfocus();
    final retry = find.text('같은 녹음 다시 받아쓰기');
    await tester.ensureVisible(retry);
    await tester.pumpAndSettle();
    await tester.tap(retry);
    await tester.pumpAndSettle();
    expect(find.text('다시 확인할 문장'), findsOneWidget);
    expect(calls, ['/voice/import', '/voice/transcribe', '/voice/transcribe']);
    await tester.pumpWidget(const SizedBox());
  });
}
