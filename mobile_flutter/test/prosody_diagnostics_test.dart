import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter/semantics.dart';
import 'package:flutter/services.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:upsist_mobile/app_auth.dart';
import 'package:upsist_mobile/prosody_diagnostics.dart';
import 'package:upsist_mobile/voice_pitch.dart';
import 'package:upsist_mobile/voice_practice.dart' show pcmToWav;

Map<String, dynamic> diagnostic() => {
  'schema_version': 2,
  'status': 'uncertain',
  'audio_changed': false,
  'reason': '청취 검증 전 · 원본 유지',
  'f0_method': 'pyin-10ms-v1',
  'alignment': {
    'schema_version': 2,
    'transcript': '하루만 미뤄줘',
    'language': 'ko',
    'duration_seconds': 1.0,
    'status': 'candidate',
    'words': [
      {'id': 'w0', 'text': '하루만', 'start': 0.0, 'end': 0.5, 'confidence': 0.9},
      {'id': 'w1', 'text': '미뤄줘', 'start': 0.5, 'end': 1.0, 'confidence': 0.9},
    ],
  },
  'source_f0': [
    for (var i = 0; i <= 100; i++)
      {
        'time': i * 0.01,
        'f0_hz': i == 0 ? 200.0 : null,
        'voiced': i == 0,
        'confidence': i == 0 ? 0.9 : 0.1,
      },
  ],
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test(
    'v2 validates source measurements and rejects old synthesis / invalid times',
    () {
      ProsodyDiagnostics parse(Map<String, dynamic> json) =>
          ProsodyDiagnostics.fromJson(json, transcript: '하루만 미뤄줘', duration: 1);
      expect(parse(diagnostic()).frames.last.hz, isNull);
      for (final patch in [
        {'schema_version': 1},
        {'audio_changed': true},
        {'wav_base64': 'old-audio'},
        {
          'source_f0': [
            {'time': double.nan, 'voiced': false, 'confidence': 1},
          ],
        },
        {
          'source_f0': [
            {'time': 0, 'f0_hz': 0, 'voiced': true, 'confidence': 1},
          ],
        },
      ]) {
        expect(() => parse({...diagnostic(), ...patch}), throwsFormatException);
      }
      final overlap = diagnostic();
      ((overlap['alignment'] as Map)['words'] as List)[1]['start'] = 0.4;
      expect(() => parse(overlap), throwsFormatException);
      expect(
        () => ProsodyDiagnostics.fromJson(
          diagnostic(),
          transcript: '수정한 다른 원문',
          duration: 1,
        ),
        throwsFormatException,
      );
    },
  );

  for (final failure in ['server', 'old-contract', 'late-dispose']) {
    testWidgets(
      'prosody $failure preserves spoken words/original and never rewrites',
      (tester) async {
        FlutterSecureStorage.setMockInitialValues({});
        final wav = pcmToWav(Uint8List(32000));
        final pending = Completer<http.Response>();
        final calls = <String>[];
        final played = <Object?>[];
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(
              const MethodChannel('com.upsist.mobile/pcm'),
              (call) async {
                if (call.method == 'pickAudio') return wav;
                if (call.method == 'play') played.add(call.arguments);
                return null;
              },
            );
        final client = MockClient((request) async {
          calls.add(request.url.path);
          if (request.url.path == '/voice/prosody/v2/analyze') {
            if (failure == 'late-dispose') return pending.future;
            return http.Response(
              jsonEncode(
                failure == 'server'
                    ? {'detail': '시간 정렬 서버 오류'}
                    : {'wav_base64': base64Encode(wav), 'explanation': 'old'},
              ),
              failure == 'server' ? 503 : 200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          final body = switch (request.url.path) {
            '/voice/import' => {'wav_base64': base64Encode(wav)},
            '/voice/transcribe' => {'text': '하루만 미뤄줘'},
            _ => throw StateError('Unexpected fallback ${request.url.path}'),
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
        await tester.tap(find.text('파일 불러오기'));
        await tester.pumpAndSettle();
        expect(calls, ['/voice/import', '/voice/transcribe']);
        final confirm = find.byKey(const Key('confirm-voice-transcript'));
        await tester.ensureVisible(confirm);
        await tester.pumpAndSettle();
        await tester.tap(confirm);
        if (failure == 'late-dispose') {
          for (
            var i = 0;
            i < 20 && !calls.contains('/voice/prosody/v2/analyze');
            i++
          ) {
            await tester.pump(const Duration(milliseconds: 10));
          }
          expect(calls.last, '/voice/prosody/v2/analyze');
          await tester.pumpWidget(const SizedBox());
          pending.complete(
            http.Response(
              jsonEncode(diagnostic()),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
        } else {
          await tester.pumpAndSettle();
          expect(find.text('교정 문장 복사'), findsNothing);
          // Original playback button is directly in the confirmation block.
          await tester.tap(find.text('원본 목소리'));
          await tester.pumpAndSettle();
          expect(played, hasLength(1));
          expect((played.single as Map)['pcm'], wavToPcm(wav));
          await tester.scrollUntilVisible(
            find.text('지금은 목소리를 조정하지 못했어요.'),
            100,
            scrollable: find.byType(Scrollable).first,
          );
          expect(find.text('지금은 목소리를 조정하지 못했어요.'), findsOneWidget);
          expect(
            find.text('목소리를 조정하지 못했어요. 원본은 그대로예요. 잠시 후 다시 시도해 주세요.'),
            findsOneWidget,
          );
          expect(find.textContaining('시간 정렬 서버 오류'), findsNothing);
          expect(find.textContaining('함께 업데이트해 주세요'), findsNothing);
          expect(find.text('억양 교정 음성 듣기'), findsNothing);
          await tester.pumpWidget(const SizedBox());
          await tester.pumpAndSettle();
        }
        expect(calls, [
          '/voice/import',
          '/voice/transcribe',
          '/voice/prosody/v2/analyze',
        ]);
      },
    );
  }

  testWidgets(
    'applied v2 prosody displays target vs measured shifts and plays distinct auto-adjusted audio',
    (tester) async {
      FlutterSecureStorage.setMockInitialValues({});
      final origWav = pcmToWav(Uint8List.fromList(List<int>.filled(32000, 1)));
      final synthWav = pcmToWav(Uint8List.fromList(List<int>.filled(32000, 2)));
      final played = <Object?>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (call) async {
              if (call.method == 'pickAudio') return origWav;
              if (call.method == 'play') played.add(call.arguments);
              return null;
            },
          );
      final appliedJson = {
        ...diagnostic(),
        'status': 'applied',
        'audio_changed': true,
        'resynthesis_method': 'td-psola-continuous-v1',
        'wav_base64': base64Encode(synthWav),
        'reason': '조정 대상 어절(하루만)에 연속 F0 억양 곡선을 적용했습니다.',
        'target_f0': [for (var i = 0; i <= 100; i++) i == 0 ? 220.0 : null],
        'output_f0': [
          for (var i = 0; i <= 100; i++)
            {
              'time': i * 0.01,
              'f0_hz': i == 0 ? 218.0 : null,
              'voiced': i == 0,
              'confidence': i == 0 ? 0.9 : 0.1,
            },
        ],
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '하루만',
            'action': 'emphasize',
            'target_semitones': 1.6,
            'target_slope_st_per_sec': 1.2,
            'applied': true,
            'source_mean_hz': 200.0,
            'target_mean_hz': 220.0,
            'output_mean_hz': 218.0,
            'measured_semitones': 1.5,
            'reason': '핵심 요청 강조',
          },
          {
            'word_id': 'w1',
            'text': '미뤄줘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'source_mean_hz': 200.0,
            'target_mean_hz': 200.0,
            'output_mean_hz': 200.0,
            'measured_semitones': 0.0,
            'reason': '원본 유지',
          },
        ],
      };
      final client = MockClient((request) async {
        final body = switch (request.url.path) {
          '/voice/import' => {'wav_base64': base64Encode(origWav)},
          '/voice/transcribe' => {'text': '하루만 미뤄줘'},
          '/voice/prosody/v2/analyze' => appliedJson,
          _ => throw StateError('Unexpected ${request.url.path}'),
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
      await tester.tap(find.text('파일 불러오기'));
      await tester.pumpAndSettle();
      final confirm = find.byKey(const Key('confirm-voice-transcript'));
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.text('자동 억양 조정 음성 듣기'),
        100,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('목소리 조정이 완료됐어요.'), findsOneWidget);
      expect(find.text('하루만 (강조 · 목표 +1.6반음 / 조정 후 +1.5반음)'), findsOneWidget);
      expect(find.text('미뤄줘 (원본 유지)'), findsOneWidget);
      expect(find.textContaining('연속 F0'), findsNothing);
      expect(find.text('자동 억양 조정 음성 듣기'), findsOneWidget);
      await tester.tap(find.text('자동 억양 조정 음성 듣기'));
      await tester.pumpAndSettle();
      expect(played, hasLength(1));
      expect((played.single as Map)['pcm'], wavToPcm(synthWav));
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'partial v2 prosody validates uncertain word bounds and displays partial status accurately',
    (tester) async {
      final origWav = pcmToWav(Uint8List.fromList(List<int>.filled(32000, 1)));
      final synthWav = pcmToWav(Uint8List.fromList(List<int>.filled(32000, 4)));

      final validPartial = {
        'schema_version': 2,
        'status': 'partial',
        'audio_changed': true,
        'resynthesis_method': 'td-psola-continuous-v1',
        'wav_base64': base64Encode(synthWav),
        'reason': '일부 영문 발음을 확인하지 못해 해당 구간은 원본을 유지했어요. 확인된 구간(하루만)만 억양을 조정했습니다.',
        'f0_method': 'pyin-10ms-v1',
        'alignment': {
          'schema_version': 2,
          'transcript': '하루만 Xylophone',
          'language': 'ko',
          'duration_seconds': 1.0,
          'status': 'partial',
          'words': [
            {
              'id': 'w0',
              'text': '하루만',
              'status': 'aligned',
              'start': 0.0,
              'end': 0.4,
              'confidence': 0.9,
            },
            {
              'id': 'w1',
              'text': 'Xylophone',
              'status': 'uncertain',
              'start': null,
              'end': null,
              'confidence': 0.0,
            },
          ],
        },
        'source_f0': [
          for (var i = 0; i <= 100; i++)
            {
              'time': i * 0.01,
              'f0_hz': i == 0 ? 200.0 : null,
              'voiced': i == 0,
              'confidence': i == 0 ? 0.9 : 0.1,
            },
        ],
        'target_f0': [for (var i = 0; i <= 100; i++) i == 0 ? 220.0 : null],
        'output_f0': [
          for (var i = 0; i <= 100; i++)
            {
              'time': i * 0.01,
              'f0_hz': i == 0 ? 218.0 : null,
              'voiced': i == 0,
              'confidence': i == 0 ? 0.9 : 0.1,
            },
        ],
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '하루만',
            'action': 'emphasize',
            'target_semitones': 1.6,
            'target_slope_st_per_sec': 1.2,
            'applied': true,
            'source_mean_hz': 200.0,
            'target_mean_hz': 220.0,
            'output_mean_hz': 218.0,
            'measured_semitones': 1.5,
            'reason': '핵심 요청 강조',
          },
          {
            'word_id': 'w1',
            'text': 'Xylophone',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': '발음 미확인 원본 유지',
          },
        ],
      };

      final parsed = ProsodyDiagnostics.fromJson(
        validPartial,
        transcript: '하루만 Xylophone',
        duration: 1.0,
      );
      expect(parsed.status, 'partial');
      expect(parsed.audioChanged, isTrue);
      expect(parsed.words[1].alignmentStatus, 'uncertain');
      expect(parsed.words[1].start, isNull);

      // Invalid contracts: uncertain word applied=true or partial status with audio_changed=false
      final invalidAppliedUncertain = jsonDecode(jsonEncode(validPartial)) as Map<String, dynamic>;
      ((invalidAppliedUncertain['word_plans'] as List)[1] as Map)['applied'] = true;
      expect(
        () => ProsodyDiagnostics.fromJson(
          invalidAppliedUncertain,
          transcript: '하루만 Xylophone',
          duration: 1.0,
        ),
        throwsFormatException,
      );

      final invalidNoAudio = jsonDecode(jsonEncode(validPartial)) as Map<String, dynamic>;
      invalidNoAudio['audio_changed'] = false;
      expect(
        () => ProsodyDiagnostics.fromJson(
          invalidNoAudio,
          transcript: '하루만 Xylophone',
          duration: 1.0,
        ),
        throwsFormatException,
      );

      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (call) async => call.method == 'pickAudio' ? origWav : null,
          );
      final client = MockClient((request) async {
        final body = switch (request.url.path) {
          '/voice/import' => {'wav_base64': base64Encode(origWav)},
          '/voice/transcribe' => {'text': '하루만 Xylophone'},
          '/voice/prosody/v2/analyze' => validPartial,
          _ => throw StateError('Unexpected ${request.url.path}'),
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
      await tester.tap(find.text('파일 불러오기'));
      await tester.pumpAndSettle();
      final confirm = find.byKey(const Key('confirm-voice-transcript'));
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();

      await tester.scrollUntilVisible(
        find.text('Xylophone (위치 미확인 · 원본 유지)'),
        100,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('조정할 수 있는 부분을 다듬었어요.'), findsOneWidget);
      expect(find.text('Xylophone (위치 미확인 · 원본 유지)'), findsOneWidget);
      expect(find.textContaining('영문 발음을 확인하지 못해'), findsNothing);
      await tester.scrollUntilVisible(
        find.text('자동 억양 조정 음성 듣기'),
        100,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('자동 억양 조정 음성 듣기'), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'cancel-voice-request unblocks busy state and ignores late server response',
    (tester) async {
      FlutterSecureStorage.setMockInitialValues({});
      final origWav = pcmToWav(Uint8List(32000));
      final synthWav = pcmToWav(Uint8List.fromList(List<int>.filled(32000, 3)));
      final pendingProsody = Completer<http.Response>();
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (call) async => call.method == 'pickAudio' ? origWav : null,
          );
      final client = MockClient((request) async {
        if (request.url.path == '/voice/prosody/v2/analyze') {
          return pendingProsody.future;
        }
        final body = switch (request.url.path) {
          '/voice/import' => {'wav_base64': base64Encode(origWav)},
          '/voice/transcribe' => {'text': '하루만 미뤄줘'},
          _ => throw StateError('Unexpected ${request.url.path}'),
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
      await tester.tap(find.text('파일 불러오기'));
      await tester.pumpAndSettle();
      final confirm = find.byKey(const Key('confirm-voice-transcript'));
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pump();
      expect(find.byKey(const Key('cancel-voice-request')), findsOneWidget);
      await tester.ensureVisible(find.byKey(const Key('cancel-voice-request')));
      await tester.pump();
      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('cancel-voice-request')), findsNothing);
      await tester.scrollUntilVisible(
        find.text('요청을 취소했어요.'),
        -50,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('요청을 취소했어요.'), findsOneWidget);
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      expect(tester.widget<ElevatedButton>(confirm).onPressed, isNotNull);

      pendingProsody.complete(
        http.Response(
          jsonEncode({
            ...diagnostic(),
            'status': 'applied',
            'audio_changed': true,
            'wav_base64': base64Encode(synthWav),
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('목소리 조정이 완료됐어요.'), findsNothing);
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets('renders per-word diagnostics without labeling score as accuracy', (
    tester,
  ) async {
    final json = {
      ...diagnostic(),
      'diagnostics': {
        'total_word_count': 2,
        'aligned_word_count': 2,
        'denominator_word_count': 2,
        'passed_word_count': 1,
        'required_word_count': 2,
        'excluded_short_word_count': 0,
        'source_duration_seconds': 1.0,
        'output_duration_seconds': 1.0,
        'pauses_shortened': 0,
        'total_pause_removed_ms': 0,
        'tempo_adjusted_words': 0,
        'decision_code': 'insufficient_reliable_words',
        'decision_summary': '유효 F0 프레임 부족 어절이 포함되었습니다.',
        'words': [
          {
            'word_id': 'w0',
            'text': '하루만',
            'alignment_status': 'aligned',
            'alignment_confidence': 0.88,
            'start': 0.0,
            'end': 0.02,
            'duration_ms': 20,
            'total_f0_frames': 3,
            'voiced_frames': 2,
            'valid_f0_frames': 2,
            'excluded_low_energy': 1,
            'excluded_unvoiced': 0,
            'excluded_low_confidence': 0,
            'excluded_jump': 0,
            'pitch_analyzable': false,
            'pitch_adjustable': false,
            'tempo_adjustable': false,
            'planned_action': 'keep',
            'outcome': 'kept_uncertain',
            'reason_code': 'f0_insufficient_frames',
            'reason_detail': '유효 F0 프레임이 5개 미만이라 원본 유지',
            'tempo_rate': 1.0,
            'tempo_applied': false,
          },
          {
            'word_id': 'w1',
            'text': '미뤄줘',
            'alignment_status': 'aligned',
            'alignment_confidence': 0.92,
            'start': 0.5,
            'end': 1.0,
            'duration_ms': 500,
            'total_f0_frames': 51,
            'voiced_frames': 45,
            'valid_f0_frames': 42,
            'excluded_low_energy': 2,
            'excluded_unvoiced': 4,
            'excluded_low_confidence': 3,
            'excluded_jump': 0,
            'pitch_analyzable': true,
            'pitch_adjustable': true,
            'tempo_adjustable': true,
            'planned_action': 'keep',
            'outcome': 'kept_natural',
            'reason_code': 'prosody_kept_natural',
            'reason_detail': '자연스러워 원본 유지',
            'tempo_rate': 1.0,
            'tempo_applied': false,
          },
        ],
      },
    };
    final parsed = ProsodyDiagnostics.fromJson(
      json,
      transcript: '하루만 미뤄줘',
      duration: 1.0,
    );
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(
            child: ProsodyDiagnosticsView(analysis: parsed),
          ),
        ),
      ),
    );
    await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
    await tester.pumpAndSettle();
    expect(find.text('낱말별 조정 결과'), findsOneWidget);
    expect(find.text('전체 2개 낱말 모두 원래 목소리를 유지했어요.'), findsOneWidget);
    expect(find.text('목소리의 높낮이를 충분히 확인하기 어려웠어요.'), findsOneWidget);
    expect(find.text('지금의 억양을 그대로 유지했어요.'), findsOneWidget);
    expect(find.textContaining('정렬 음향 점수'), findsNothing);
    expect(find.textContaining('F0'), findsNothing);
    expect(find.textContaining('f0_insufficient_frames'), findsNothing);
    expect(find.textContaining('88%'), findsNothing);
  });

  testWidgets(
    'supports pause/tempo toggles, variable output_duration_seconds time_map, and segment playback',
    (tester) async {
      FlutterSecureStorage.setMockInitialValues({});
      final origWav = pcmToWav(Uint8List(64000)); // 2.0s
      final synthWav = pcmToWav(Uint8List(48000)); // 1.5s shortened!
      final sentPayloads = <Map<String, dynamic>>[];
      final playedSegments = <Uint8List>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (call) async {
              if (call.method == 'pickAudio') return origWav;
              if (call.method == 'playSegment') {
                playedSegments.add((call.arguments as Map)['pcm'] as Uint8List);
              }
              return null;
            },
          );

      final responseJson = {
        'schema_version': 2,
        'status': 'applied',
        'audio_changed': true,
        'resynthesis_method': 'pause-trim-v1',
        'f0_method': 'pyin-10ms-v1',
        'output_duration_seconds': 1.5,
        'wav_base64': base64Encode(synthWav),
        'reason': '긴 쉼 1곳(총 500ms)을 줄였습니다.',
        'time_map': [
          {
            'source_start': 0.0,
            'source_end': 0.5,
            'output_start': 0.0,
            'output_end': 0.5,
            'kind': 'preserved',
            'rate': 1.0,
          },
          {
            'source_start': 0.5,
            'source_end': 1.2,
            'output_start': 0.5,
            'output_end': 0.7,
            'kind': 'pause_shortened',
            'rate': 3.5,
          },
          {
            'source_start': 1.2,
            'source_end': 2.0,
            'output_start': 0.7,
            'output_end': 1.5,
            'kind': 'preserved',
            'rate': 1.0,
          },
        ],
        'alignment': {
          'schema_version': 2,
          'transcript': '하루만 미뤄줘',
          'language': 'ko',
          'duration_seconds': 2.0,
          'status': 'candidate',
          'words': [
            {
              'id': 'w0',
              'text': '하루만',
              'start': 0.1,
              'end': 0.45,
              'confidence': 0.9,
            },
            {
              'id': 'w1',
              'text': '미뤄줘',
              'start': 1.3,
              'end': 1.9,
              'confidence': 0.9,
            },
          ],
        },
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '하루만',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'output_start': 0.1,
            'output_end': 0.45,
            'reason': '유지',
          },
          {
            'word_id': 'w1',
            'text': '미뤄줘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'output_start': 0.8,
            'output_end': 1.4,
            'reason': '유지',
          },
        ],
        'source_f0': [
          for (var i = 0; i <= 200; i++)
            {
              'time': i * 0.01,
              'f0_hz': i == 15 ? 200.0 : null,
              'voiced': i == 15,
              'confidence': 0.9,
            },
        ],
        'target_f0': [for (var i = 0; i <= 200; i++) i == 15 ? 200.0 : null],
        'output_f0': [
          for (var i = 0; i <= 150; i++)
            {
              'time': i * 0.01,
              'f0_hz': i == 15 ? 200.0 : null,
              'voiced': i == 15,
              'confidence': 0.9,
            },
        ],
      };

      final client = MockClient((request) async {
        if (request.url.path == '/voice/prosody/v2/analyze') {
          sentPayloads.add(jsonDecode(request.body) as Map<String, dynamic>);
          return http.Response(
            jsonEncode(responseJson),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        final body = switch (request.url.path) {
          '/voice/import' => {'wav_base64': base64Encode(origWav)},
          '/voice/transcribe' => {'text': '하루만 미뤄줘'},
          _ => throw StateError('Unexpected ${request.url.path}'),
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
      await tester.tap(find.text('파일 불러오기'));
      await tester.pumpAndSettle();

      // Toggle tempo off while keeping pause shortening on
      await tester.ensureVisible(find.byKey(const Key('toggle-adjust-tempo')));
      await tester.tap(find.byKey(const Key('toggle-adjust-tempo')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('confirm-voice-transcript')));
      await tester.pumpAndSettle();

      expect(sentPayloads.single['shorten_pauses'], isTrue);
      expect(sentPayloads.single['adjust_tempo'], isFalse);

      await tester.scrollUntilVisible(
        find.text('교정된 음성 듣기 (2.0초 → 1.5초)'),
        100,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.text('교정된 음성 듣기 (2.0초 → 1.5초)'), findsOneWidget);

      await tester.ensureVisible(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();
      final wordChip = find.text('미뤄줘  1.30–1.90초 → 조정 후 0.80–1.40초');
      await tester.scrollUntilVisible(
        wordChip,
        100,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.ensureVisible(wordChip);
      await tester.pumpAndSettle();
      await tester.tap(wordChip);
      await tester.pumpAndSettle();
      expect(playedSegments, hasLength(1));
      expect(playedSegments.single.length, greaterThanOrEqualTo(1600));

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'displays unmeasured F0 and score as 산출 불가 while keeping real measured zero distinct',
    (tester) async {
      final unmeasuredJson = {
        ...diagnostic(),
        'status': 'failed',
        'audio_changed': false,
        'reason': '시간 정렬 모델 실행 중 오류가 발생해 원본을 유지합니다.',
        'alignment': {
          'schema_version': 2,
          'transcript': '하루만 미뤄줘',
          'language': 'ko',
          'duration_seconds': 1.0,
          'status': 'failed',
          'error_code': 'model_execution_error',
          'words': <Object>[],
        },
        'diagnostics': {
          'total_word_count': 2,
          'aligned_word_count': 0,
          'denominator_word_count': 2,
          'passed_word_count': 0,
          'required_word_count': 2,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 1.0,
          'output_duration_seconds': 1.0,
          'pauses_shortened': 0,
          'total_pause_removed_ms': 0,
          'tempo_adjusted_words': 0,
          'decision_code': 'alignment_model_error',
          'decision_summary': '정렬 모델 실행 오류',
          'words': [
            {
              'word_id': 'w0',
              'text': '하루만',
              'alignment_status': 'uncertain',
              'alignment_confidence': null,
              'f0_measured': false,
              'total_f0_frames': null,
              'voiced_frames': null,
              'valid_f0_frames': null,
              'excluded_low_energy': null,
              'excluded_unvoiced': null,
              'excluded_low_confidence': null,
              'excluded_jump': null,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'alignment_model_error',
              'reason_detail': '시간 정렬 모델 실행 오류',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
            {
              'word_id': 'w1',
              'text': '미뤄줘',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.85,
              'start': 0.5,
              'end': 0.9,
              'duration_ms': 400,
              'f0_measured': true,
              'total_f0_frames': 41,
              'voiced_frames': 0,
              'valid_f0_frames': 0,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 41,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'f0_insufficient_frames',
              'reason_detail': '무성음만 측정됨',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
          ],
        },
      };

      final parsed = ProsodyDiagnostics.fromJson(
        unmeasuredJson,
        transcript: '하루만 미뤄줘',
        duration: 1.0,
      );
      expect(parsed.sentenceDiagnosis!.words[0].f0Measured, isFalse);
      expect(parsed.sentenceDiagnosis!.words[0].totalF0Frames, isNull);
      expect(parsed.sentenceDiagnosis!.words[0].alignmentConfidence, isNull);
      expect(parsed.sentenceDiagnosis!.words[1].f0Measured, isTrue);
      expect(parsed.sentenceDiagnosis!.words[1].voicedFrames, 0);

      // Reject inconsistent contract (f0_measured=false with non-null count, or vice versa)
      final badUnmeasured = jsonDecode(jsonEncode(unmeasuredJson)) as Map<String, dynamic>;
      ((badUnmeasured['diagnostics'] as Map)['words'] as List)[0]['total_f0_frames'] = 0;
      expect(
        () => ProsodyDiagnostics.fromJson(badUnmeasured, transcript: '하루만 미뤄줘', duration: 1.0),
        throwsFormatException,
      );

      final badMeasured = jsonDecode(jsonEncode(unmeasuredJson)) as Map<String, dynamic>;
      ((badMeasured['diagnostics'] as Map)['words'] as List)[1]['voiced_frames'] = null;
      expect(
        () => ProsodyDiagnostics.fromJson(badMeasured, transcript: '하루만 미뤄줘', duration: 1.0),
        throwsFormatException,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(analysis: parsed),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.text('지금은 목소리를 조정하지 못했어요.'), findsOneWidget);
      expect(find.text('하루만 · 위치 미확인 · 구간 미확인'), findsOneWidget);
      expect(find.text('미뤄줘 · 위치 확인 · 0.50–0.90초 (400ms)'), findsOneWidget);
      expect(
        find.text('지금은 이 낱말의 위치를 확인하지 못해 원래 목소리로 남겨뒀어요.'),
        findsOneWidget,
      );
      expect(find.text('목소리의 높낮이를 충분히 확인하기 어려웠어요.'), findsOneWidget);
      expect(find.textContaining('정렬 음향 점수'), findsNothing);
      expect(find.textContaining('F0'), findsNothing);
      expect(find.textContaining('alignment_model_error'), findsNothing);
    },
  );

  testWidgets(
    'displays separated stage counts, raw boundaries, local similarity, and legacy fallback',
    (tester) async {
      final separatedJson = {
        ...diagnostic(),
        'alignment': {
          'schema_version': 2,
          'transcript': '하루만 미뤄줘',
          'language': 'ko',
          'duration_seconds': 1.0,
          'status': 'uncertain',
          'error_code': 'alignment_uncertain',
          'words': <Object>[],
        },
        'diagnostics': {
          'total_word_count': 2,
          'aligned_word_count': 1,
          'f0_analyzable_word_count': 1,
          'pitch_adjustable_word_count': 1,
          'applied_word_count': 0,
          'reverted_word_count': 0,
          'denominator_word_count': 2,
          'passed_word_count': 1,
          'required_word_count': 1,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 1.0,
          'output_duration_seconds': 1.0,
          'pauses_shortened': 0,
          'total_pause_removed_ms': 0,
          'tempo_adjusted_words': 0,
          'alignment_global_similarity': 0.78,
          'alignment_phonetic_similarity': 0.92,
          'alignment_gate_code': 'alignment_coverage_low',
          'decision_code': 'alignment_uncertain',
          'decision_summary': '확인 어절 부족으로 원본 유지',
          'words': [
            {
              'word_id': 'w0',
              'text': '하루만',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.94,
              'local_similarity': 0.91,
              'start': 0.10,
              'end': 0.35,
              'duration_ms': 250,
              'raw_start': 0.12,
              'raw_end': 0.14,
              'raw_duration_ms': 20,
              'boundary_note': 'recovered_vowel_onset',
              'total_f0_frames': 26,
              'voiced_frames': 20,
              'valid_f0_frames': 18,
              'excluded_low_energy': 2,
              'excluded_unvoiced': 6,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': true,
              'pitch_adjustable': true,
              'tempo_adjustable': true,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'sentence_alignment_uncertain',
              'reason_detail': '이 어절의 발음 위치는 확인됐으나 문장 전체 정렬 기준 미달로 원본을 유지했습니다.',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
            {
              'word_id': 'w1',
              'text': '미뤄줘',
              'alignment_status': 'uncertain',
              'alignment_confidence': null,
              'local_similarity': null,
              'f0_measured': false,
              'total_f0_frames': null,
              'voiced_frames': null,
              'valid_f0_frames': null,
              'excluded_low_energy': null,
              'excluded_unvoiced': null,
              'excluded_low_confidence': null,
              'excluded_jump': null,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'align_low_confidence',
              'reason_detail': '정렬 음향 점수 부족',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
          ],
        },
      };

      final parsed = ProsodyDiagnostics.fromJson(
        separatedJson,
        transcript: '하루만 미뤄줘',
        duration: 1.0,
      );
      expect(parsed.sentenceDiagnosis!.f0AnalyzableWordCount, 1);
      expect(parsed.sentenceDiagnosis!.pitchAdjustableWordCount, 1);
      expect(parsed.sentenceDiagnosis!.appliedWordCount, 0);
      expect(parsed.sentenceDiagnosis!.alignmentGlobalSimilarity, 0.78);
      expect(parsed.sentenceDiagnosis!.words[0].rawDurationMs, 20);
      expect(parsed.sentenceDiagnosis!.words[0].localSimilarity, 0.91);
      expect(parsed.sentenceDiagnosis!.words[1].localSimilarity, isNull);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(analysis: parsed),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.text('일부 낱말을 정확히 확인하기 어려웠어요.'), findsOneWidget);
      expect(find.text('전체 2개 낱말 모두 원래 목소리를 유지했어요.'), findsOneWidget);
      expect(find.textContaining('위치 미확인 1개'), findsOneWidget);
      expect(find.textContaining('전체 원본 유사도'), findsNothing);
      expect(find.textContaining('국소 원본 유사도'), findsNothing);
      expect(find.textContaining('보정 전'), findsNothing);
      expect(find.textContaining('recovered_vowel_onset'), findsNothing);
    },
  );

  testWidgets(
    'validates real-server wire payloads for tempo-applied, reverted rollback, raw/phonetic split, and null-vs-0',
    (tester) async {
      final origWav = pcmToWav(Uint8List(64000)); // 2.0s
      final wirePartialTempo = {
        'schema_version': 2,
        'status': 'partial',
        'audio_changed': true,
        'resynthesis_method': 'td-psola-tsm-v1',
        'f0_method': 'pyin-10ms-v1',
        'output_duration_seconds': 2.05,
        'wav_base64': base64Encode(pcmToWav(Uint8List(65600))),
        'reason': '일부 구간의 발음 위치를 확인하지 못해 원본을 유지했고, 말 빠르기를 다듬었습니다.',
        'time_map': [
          {
            'source_start': 0.0,
            'source_end': 0.5,
            'output_start': 0.0,
            'output_end': 0.55,
            'kind': 'tempo_adjusted',
            'rate': 0.9091,
          },
          {
            'source_start': 0.5,
            'source_end': 2.0,
            'output_start': 0.55,
            'output_end': 2.05,
            'kind': 'protected_uncertain',
            'rate': 1.0,
          },
        ],
        'alignment': {
          'schema_version': 2,
          'transcript': '개발자입니다 미확인',
          'language': 'ko',
          'duration_seconds': 2.0,
          'status': 'partial',
          'global_similarity': 0.81,
          'words': [
            {
              'id': 'w0',
              'text': '개발자입니다',
              'status': 'aligned',
              'start': 0.05,
              'end': 0.45,
              'confidence': 0.93,
              'local_similarity': 0.89,
              'phonetic_local_similarity': 1.0,
            },
            {
              'id': 'w1',
              'text': '미확인',
              'status': 'uncertain',
              'confidence': 0.0,
            },
          ],
        },
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '개발자입니다',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'output_start': 0.05,
            'output_end': 0.50,
            'reason': '말 빠르기만 적용',
          },
          {
            'word_id': 'w1',
            'text': '미확인',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': '원본 유지',
          },
        ],
        'source_f0': [
          for (var i = 0; i <= 200; i++)
            {
              'time': i * 0.01,
              'f0_hz': i == 10 ? 200.0 : null,
              'voiced': i == 10,
              'confidence': 0.9,
            },
        ],
        'target_f0': [for (var i = 0; i <= 200; i++) i == 10 ? 200.0 : null],
        'output_f0': [
          for (var i = 0; i <= 205; i++)
            {
              'time': i * 0.01,
              'f0_hz': i == 10 ? 200.0 : null,
              'voiced': i == 10,
              'confidence': 0.9,
            },
        ],
        'diagnostics': {
          'total_word_count': 2,
          'aligned_word_count': 1,
          'f0_analyzable_word_count': 0,
          'pitch_adjustable_word_count': 0,
          'applied_word_count': 1,
          'reverted_word_count': 1,
          'denominator_word_count': 1,
          'passed_word_count': 0,
          'required_word_count': 1,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 2.0,
          'output_duration_seconds': 2.05,
          'pauses_shortened': 0,
          'total_pause_removed_ms': 0,
          'tempo_adjusted_words': 1,
          'alignment_global_similarity': 0.81,
          'alignment_phonetic_similarity': 0.94,
          'decision_code': 'partial_applied',
          'decision_summary': '말 빠르기만 적용',
          'words': [
            {
              'word_id': 'w0',
              'text': '개발자입니다',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.93,
              'local_similarity': 0.89,
              'phonetic_local_similarity': 1.0,
              'start': 0.05,
              'end': 0.45,
              'duration_ms': 400,
              'f0_measured': true,
              'total_f0_frames': 41,
              'voiced_frames': 0,
              'valid_f0_frames': 0,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 41,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': true,
              'planned_action': 'keep',
              'outcome': 'adjusted',
              'reason_code': 'tempo_adjusted',
              'reason_detail': '말 빠르기 조절(0.91x)을 적용했습니다.',
              'tempo_rate': 0.91,
              'tempo_applied': true,
            },
            {
              'word_id': 'w1',
              'text': '미확인',
              'alignment_status': 'uncertain',
              'alignment_confidence': null,
              'f0_measured': false,
              'total_f0_frames': null,
              'voiced_frames': null,
              'valid_f0_frames': null,
              'excluded_low_energy': null,
              'excluded_unvoiced': null,
              'excluded_low_confidence': null,
              'excluded_jump': null,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'rise_end',
              'outcome': 'reverted_verification_failed',
              'reason_code': 'synth_verify_contour_mismatch',
              'reason_detail': '검증 실패로 원본 복귀',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
          ],
        },
      };

      final parsed = ProsodyDiagnostics.fromJson(
        wirePartialTempo,
        transcript: '개발자입니다 미확인',
        duration: origWav.length > 44 ? (origWav.length - 44) / 32000 : 2.0,
      );
      expect(parsed.sentenceDiagnosis!.appliedWordCount, 1);
      expect(parsed.sentenceDiagnosis!.revertedWordCount, 1);
      expect(parsed.sentenceDiagnosis!.words[0].phoneticLocalSimilarity, 1.0);
      expect(parsed.sentenceDiagnosis!.words[0].voicedFrames, 0);
      expect(parsed.sentenceDiagnosis!.words[1].totalF0Frames, isNull);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(analysis: parsed),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.text('조정할 수 있는 부분을 다듬었어요.'), findsOneWidget);
      expect(find.text('전체 2개 중 1개 낱말을 조정했어요.'), findsOneWidget);
      expect(
        find.textContaining('말 빠르기 1개 조절 · 억양 원래대로 유지 1개 · 위치 미확인 1개'),
        findsOneWidget,
      );
      expect(find.text('억양은 그대로 두고 말 빠르기만 조절했어요.'), findsOneWidget);
      expect(find.text('억양은 원래 목소리로 유지했어요.'), findsOneWidget);
      expect(find.textContaining('전체 원본 유사도'), findsNothing);
      expect(find.textContaining('국소 원본 유사도'), findsNothing);
      expect(find.textContaining('F0'), findsNothing);
      expect(parsed.sentenceDiagnosis!.rawBoundaryGuardedWordCount, 0);
      expect(parsed.sentenceDiagnosis!.rawBoundaryGuardNote, isNull);
      expect(find.textContaining('원시 경계 보류'), findsNothing);
    },
  );

  testWidgets(
    'parses alignment_and_f0_insufficient, alignment_coverage_low with phonetic global sim, split time_map, and raw-boundary notices',
    (tester) async {
      final combinedFailJson = {
        'schema_version': 2,
        'status': 'uncertain',
        'audio_changed': false,
        'f0_method': 'pyin-10ms-v1',
        'reason': '어절별 발음 위치 검증 미달 · 전체 유효 F0 부족(4/101프레임)',
        'alignment': {
          'schema_version': 2,
          'transcript': '제 직업은 개발자입니다',
          'language': 'ko',
          'duration_seconds': 1.0,
          'status': 'uncertain',
          'error_code': 'alignment_uncertain',
          'words': [],
        },
        'source_f0': [
          for (var i = 0; i <= 100; i++)
            {
              'time': i * 0.01,
              'f0_hz': i < 4 ? 180.0 : null,
              'voiced': i < 4,
              'confidence': i < 4 ? 0.9 : 0.1,
            },
        ],
        'diagnostics': {
          'total_word_count': 3,
          'aligned_word_count': 1,
          'f0_analyzable_word_count': 0,
          'pitch_adjustable_word_count': 0,
          'applied_word_count': 0,
          'reverted_word_count': 0,
          'denominator_word_count': 3,
          'passed_word_count': 1,
          'required_word_count': 2,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 1.0,
          'output_duration_seconds': 1.0,
          'pauses_shortened': 0,
          'total_pause_removed_ms': 0,
          'tempo_adjusted_words': 0,
          'alignment_global_similarity': 0.625,
          'alignment_phonetic_similarity': 1.0,
          'alignment_gate_code': 'alignment_coverage_low',
          'decision_code': 'alignment_and_f0_insufficient',
          'decision_summary': '어절별 발음 위치 검증 미달 · 전체 유효 F0 부족',
          'words': [],
        },
      };
      final combinedParsed = ProsodyDiagnostics.fromJson(
        combinedFailJson,
        transcript: '제 직업은 개발자입니다',
        duration: 1.0,
      );
      expect(combinedParsed.status, 'uncertain');
      expect(combinedParsed.sentenceDiagnosis, isNotNull);
      expect(
        combinedParsed.sentenceDiagnosis!.decisionCode,
        'alignment_and_f0_insufficient',
      );
      expect(
        combinedParsed.sentenceDiagnosis!.alignmentGateCode,
        'alignment_coverage_low',
      );
      expect(combinedParsed.sentenceDiagnosis!.alignmentGlobalSimilarity, 0.625);
      expect(combinedParsed.sentenceDiagnosis!.alignmentPhoneticSimilarity, 1.0);
      expect(combinedParsed.sentenceDiagnosis!.denominatorWordCount, 3);
      expect(combinedParsed.sentenceDiagnosis!.passedWordCount, 1);
      expect(combinedParsed.sentenceDiagnosis!.requiredWordCount, 2);

      // Split time_map with verbatim margins + scaled core + protected_uncertain
      final synthWav = pcmToWav(Uint8List(60800)); // 1.9s
      final splitTimeMapJson = {
        'schema_version': 2,
        'status': 'partial',
        'audio_changed': true,
        'resynthesis_method': 'td-psola-tsm-v1',
        'f0_method': 'pyin-10ms-v1',
        'output_duration_seconds': 1.9,
        'wav_base64': base64Encode(synthWav),
        'reason': '부분 말 빠르기 조절',
        'time_map': [
          {
            'source_start': 0.0,
            'source_end': 0.475,
            'output_start': 0.0,
            'output_end': 0.475,
            'kind': 'preserved',
            'rate': 1.0,
          },
          {
            'source_start': 0.475,
            'source_end': 1.01,
            'output_start': 0.475,
            'output_end': 0.91,
            'kind': 'tempo_adjusted',
            'rate': 1.23,
          },
          {
            'source_start': 1.01,
            'source_end': 1.05,
            'output_start': 0.91,
            'output_end': 0.95,
            'kind': 'preserved',
            'rate': 1.0,
          },
          {
            'source_start': 1.05,
            'source_end': 2.0,
            'output_start': 0.95,
            'output_end': 1.9,
            'kind': 'protected_uncertain',
            'rate': 1.0,
          },
        ],
        'alignment': {
          'schema_version': 2,
          'transcript': '개발자입니다 미확인',
          'language': 'ko',
          'duration_seconds': 2.0,
          'status': 'partial',
          'words': [
            {
              'id': 'w0',
              'text': '개발자입니다',
              'status': 'aligned',
              'start': 0.45,
              'end': 1.15,
              'confidence': 0.94,
            },
            {
              'id': 'w1',
              'text': '미확인',
              'status': 'uncertain',
              'start': null,
              'end': null,
              'confidence': 0.0,
            },
          ],
        },
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '개발자입니다',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'output_start': 0.45,
            'output_end': 1.05,
            'reason': '말 빠르기 조절',
          },
          {
            'word_id': 'w1',
            'text': '미확인',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': '원본 유지',
          },
        ],
        'source_f0': [
          for (var i = 0; i <= 200; i++)
            {
              'time': i / 100.0,
              'f0_hz': i == 50 ? 180.0 : null,
              'voiced': i == 50,
              'confidence': 0.9,
            },
        ],
        'target_f0': [for (var i = 0; i <= 200; i++) i == 50 ? 180.0 : null],
        'output_f0': [
          for (var i = 0; i <= 190; i++)
            {
              'time': i / 100.0,
              'f0_hz': i == 50 ? 180.0 : null,
              'voiced': i == 50,
              'confidence': 0.9,
            },
        ],
      };
      final splitParsed = ProsodyDiagnostics.fromJson(
        splitTimeMapJson,
        transcript: '개발자입니다 미확인',
        duration: 2.0,
      );
      expect(splitParsed.timeMap.length, 4);
      expect(splitParsed.mapSourceToOutput(1.01), closeTo(0.91, 1e-6));
      expect(splitParsed.mapSourceToOutput(1.05), closeTo(0.95, 1e-6));

      // Raw-boundary fail-closed guard code is parsed without rejecting legacy partial wire responses
      final missingRawJson = {
        'schema_version': 2,
        'status': 'uncertain',
        'audio_changed': false,
        'f0_method': 'pyin-10ms-v1',
        'reason': '원시 경계 누락으로 원본을 유지했어요.',
        'alignment': {
          'schema_version': 2,
          'transcript': '제 미확인',
          'language': 'ko',
          'duration_seconds': 1.0,
          'status': 'partial',
          'words': [
            {
              'id': 'w0',
              'text': '제',
              'status': 'aligned',
              'start': 0.1,
              'end': 0.2,
              'confidence': 0.92,
            },
            {
              'id': 'w1',
              'text': '미확인',
              'status': 'uncertain',
              'start': null,
              'end': null,
              'confidence': 0.0,
            },
          ],
        },
        'source_f0': [
          for (var i = 0; i <= 100; i++)
            {
              'time': i / 100.0,
              'f0_hz': i >= 10 && i <= 25 ? 180.0 : null,
              'voiced': i >= 10 && i <= 25,
              'confidence': i >= 10 && i <= 25 ? 0.9 : 0.1,
            },
        ],
        'diagnostics': {
          'total_word_count': 2,
          'aligned_word_count': 1,
          'f0_analyzable_word_count': 1,
          'pitch_adjustable_word_count': 0,
          'applied_word_count': 0,
          'reverted_word_count': 0,
          'denominator_word_count': 1,
          'passed_word_count': 0,
          'required_word_count': 1,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 1.0,
          'output_duration_seconds': 1.0,
          'pauses_shortened': 0,
          'total_pause_removed_ms': 0,
          'tempo_adjusted_words': 0,
          'decision_code': 'raw_boundary_missing_guard',
          'decision_summary': '인접 미확인 어절 보호를 위한 원시 경계 정보가 없거나 유효하지 않아 원본을 유지했어요.',
          'words': [
            {
              'word_id': 'w0',
              'text': '제',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.92,
              'start': 0.1,
              'end': 0.2,
              'duration_ms': 100,
              'f0_measured': true,
              'total_f0_frames': 11,
              'voiced_frames': 11,
              'valid_f0_frames': 3,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 8,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': true,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'raw_boundary_missing_guard',
              'reason_detail': '원시 경계 정보가 없어 원본을 유지합니다.',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
            {
              'word_id': 'w1',
              'text': '미확인',
              'alignment_status': 'uncertain',
              'alignment_confidence': null,
              'f0_measured': false,
              'total_f0_frames': null,
              'voiced_frames': null,
              'valid_f0_frames': null,
              'excluded_low_energy': null,
              'excluded_unvoiced': null,
              'excluded_low_confidence': null,
              'excluded_jump': null,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'align_uncertain',
              'reason_detail': '위치 미확인',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
          ],
        },
      };
      final missingRawParsed = ProsodyDiagnostics.fromJson(
        missingRawJson,
        transcript: '제 미확인',
        duration: 1.0,
      );
      expect(
        missingRawParsed.sentenceDiagnosis!.decisionCode,
        'raw_boundary_missing_guard',
      );
      expect(
        missingRawParsed.sentenceDiagnosis!.words[0].reasonCode,
        'raw_boundary_missing_guard',
      );
      expect(missingRawParsed.sentenceDiagnosis!.excludedShortWordCount, 0);
      expect(missingRawParsed.sentenceDiagnosis!.rawBoundaryGuardedWordCount, 1);
      expect(missingRawParsed.sentenceDiagnosis!.rawBoundaryGuardNote, isNull);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(
                key: const ValueKey('missing-raw-only'),
                analysis: missingRawParsed,
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.textContaining('주변 보호 유지 1개'), findsOneWidget);
      expect(
        find.text('정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요.'),
        findsWidgets,
      );
      expect(find.textContaining('최신 워커로 갱신해 주세요'), findsNothing);
      expect(find.textContaining('raw_start'), findsNothing);

      // Partial applied + explicit raw_boundary_guard_note coexisting with valid word adjustment
      final synthPartial = pcmToWav(Uint8List(32000)); // 1.0s
      final mixedCoexistJson = {
        'schema_version': 2,
        'status': 'partial',
        'audio_changed': true,
        'resynthesis_method': 'td-psola-continuous-v1',
        'f0_method': 'pyin-10ms-v1',
        'wav_base64': base64Encode(synthPartial),
        'reason':
            '일부 구간의 발음 위치를 확인하지 못해 해당 구간은 원본을 유지했어요. 확인된 구간(하루만)만 억양을 조정했습니다. 미확인 어절 인접 1어절은 원시 경계(raw_start/raw_end) 누락·무효로 안전 보류(원본 유지)했습니다. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요.',
        'alignment': {
          'schema_version': 2,
          'transcript': '하루만 오늘 설명을 미확인',
          'language': 'ko',
          'duration_seconds': 1.0,
          'status': 'partial',
          'words': [
            {
              'id': 'w0',
              'text': '하루만',
              'status': 'aligned',
              'start': 0.05,
              'end': 0.25,
              'confidence': 0.95,
            },
            {
              'id': 'w1',
              'text': '오늘',
              'status': 'aligned',
              'start': 0.28,
              'end': 0.48,
              'confidence': 0.95,
            },
            {
              'id': 'w2',
              'text': '설명을',
              'status': 'aligned',
              'start': 0.52,
              'end': 0.72,
              'confidence': 0.95,
            },
            {
              'id': 'w3',
              'text': '미확인',
              'status': 'uncertain',
              'start': null,
              'end': null,
              'confidence': 0.0,
            },
          ],
        },
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '하루만',
            'action': 'emphasize',
            'target_semitones': 1.5,
            'target_slope_st_per_sec': 1.2,
            'applied': true,
            'source_mean_hz': 175.0,
            'target_mean_hz': 190.0,
            'output_mean_hz': 189.0,
            'measured_semitones': 1.33,
            'reason': '강조',
          },
          {
            'word_id': 'w1',
            'text': '오늘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': '유지',
          },
          {
            'word_id': 'w2',
            'text': '설명을',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': '원시 경계 누락으로 원본 유지',
          },
          {
            'word_id': 'w3',
            'text': '미확인',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': '미확인',
          },
        ],
        'source_f0': [
          for (var i = 0; i <= 100; i++)
            {
              'time': i / 100.0,
              'f0_hz': i >= 5 && i <= 25 ? 175.0 : null,
              'voiced': i >= 5 && i <= 25,
              'confidence': i >= 5 && i <= 25 ? 0.9 : 0.1,
            },
        ],
        'target_f0': [for (var i = 0; i <= 100; i++) i >= 5 && i <= 25 ? 190.0 : null],
        'output_f0': [
          for (var i = 0; i <= 100; i++)
            {
              'time': i / 100.0,
              'f0_hz': i >= 5 && i <= 25 ? 189.0 : null,
              'voiced': i >= 5 && i <= 25,
              'confidence': i >= 5 && i <= 25 ? 0.9 : 0.1,
            },
        ],
        'diagnostics': {
          'total_word_count': 4,
          'aligned_word_count': 3,
          'f0_analyzable_word_count': 2,
          'pitch_adjustable_word_count': 2,
          'applied_word_count': 1,
          'reverted_word_count': 0,
          'denominator_word_count': 3,
          'passed_word_count': 2,
          'required_word_count': 2,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 1.0,
          'output_duration_seconds': 1.0,
          'pauses_shortened': 0,
          'total_pause_removed_ms': 0,
          'tempo_adjusted_words': 0,
          'raw_boundary_guarded_word_count': 1,
          'raw_boundary_guard_note':
              '미확인 어절 인접 1어절은 원시 경계(raw_start/raw_end) 누락·무효로 안전 보류(원본 유지)했습니다. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요.',
          'decision_code': 'partial_applied',
          'decision_summary':
              '확인된 구간만 억양을 조정했습니다. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요.',
          'words': [
            {
              'word_id': 'w0',
              'text': '하루만',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.95,
              'start': 0.05,
              'end': 0.25,
              'duration_ms': 200,
              'f0_measured': true,
              'total_f0_frames': 21,
              'voiced_frames': 21,
              'valid_f0_frames': 21,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 0,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': true,
              'pitch_adjustable': true,
              'tempo_adjustable': false,
              'planned_action': 'emphasize',
              'outcome': 'adjusted',
              'reason_code': 'prosody_emphasize',
              'reason_detail': '강조',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
            {
              'word_id': 'w1',
              'text': '오늘',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.95,
              'start': 0.28,
              'end': 0.48,
              'duration_ms': 200,
              'f0_measured': true,
              'total_f0_frames': 21,
              'voiced_frames': 21,
              'valid_f0_frames': 21,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 0,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': true,
              'pitch_adjustable': true,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_natural',
              'reason_code': 'prosody_kept_natural',
              'reason_detail': '원본 유지',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
            {
              'word_id': 'w2',
              'text': '설명을',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.95,
              'start': 0.52,
              'end': 0.72,
              'duration_ms': 200,
              'f0_measured': true,
              'total_f0_frames': 21,
              'voiced_frames': 0,
              'valid_f0_frames': 0,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 21,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'raw_boundary_missing_guard',
              'reason_detail': '원시 경계 정보가 없어 원본 유지',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
            {
              'word_id': 'w3',
              'text': '미확인',
              'alignment_status': 'uncertain',
              'alignment_confidence': null,
              'f0_measured': false,
              'total_f0_frames': null,
              'voiced_frames': null,
              'valid_f0_frames': null,
              'excluded_low_energy': null,
              'excluded_unvoiced': null,
              'excluded_low_confidence': null,
              'excluded_jump': null,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'align_uncertain',
              'reason_detail': '위치 미확인',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
          ],
        },
      };
      final mixedCoexistParsed = ProsodyDiagnostics.fromJson(
        mixedCoexistJson,
        transcript: '하루만 오늘 설명을 미확인',
        duration: 1.0,
      );
      expect(mixedCoexistParsed.sentenceDiagnosis!.decisionCode, 'partial_applied');
      expect(mixedCoexistParsed.sentenceDiagnosis!.rawBoundaryGuardedWordCount, 1);
      expect(
        mixedCoexistParsed.sentenceDiagnosis!.rawBoundaryGuardNote,
        contains('최신 워커로 갱신'),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(
                key: const ValueKey('mixed-coexist'),
                analysis: mixedCoexistParsed,
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.text('조정할 수 있는 부분을 다듬었어요.'), findsOneWidget);
      expect(find.text('전체 4개 중 1개 낱말을 조정했어요.'), findsOneWidget);
      expect(find.textContaining('주변 보호 유지 1개'), findsOneWidget);
      expect(find.textContaining('[partial_applied]'), findsNothing);
      expect(find.textContaining('최신 워커로 갱신'), findsNothing);

      // Compact long-sentence summary with pause/tempo/rollback + baseline holdback & kept_natural
      final compactLongJson = Map<String, dynamic>.from(mixedCoexistJson);
      compactLongJson['diagnostics'] = {
        ...Map<String, dynamic>.from(mixedCoexistJson['diagnostics'] as Map),
        'pauses_shortened': 1,
        'total_pause_removed_ms': 420,
        'tempo_adjusted_words': 1,
        'reverted_word_count': 1,
        'decision_summary':
            '일부 미확인 구간 원본 유지. 억양 1어절(아주긴억양조정대상…) 조정. 쉼 1곳(420ms) 단축. 속도 1어절 조정. 검증 원복 1어절. 미확인 어절 인접 1어절은 원시 경계(raw_start/raw_end) 누락·무효로 안전 보류(원본 유지)했습니다. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요.',
      };
      final compactLongParsed = ProsodyDiagnostics.fromJson(
        compactLongJson,
        transcript: '하루만 오늘 설명을 미확인',
        duration: 1.0,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(
                key: const ValueKey('compact-long-coexist'),
                analysis: compactLongParsed,
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.textContaining('420ms'), findsWidgets);
      expect(find.textContaining('말 빠르기 1개 조절'), findsOneWidget);
      expect(find.textContaining('억양 원래대로 유지 1개'), findsOneWidget);
      expect(find.textContaining('주변 보호 유지 1개'), findsOneWidget);
      expect(find.textContaining('최신 워커로 갱신'), findsNothing);

      final holdbackGuardJson = {
        ...Map<String, dynamic>.from(missingRawJson),
        'reason':
            '어절별 유효 F0 기준은 통과(2/3어절)했으나 실측 18프레임 / 필요 25프레임 부족으로 보류. 미확인 어절 인접 1어절은 원시 경계(raw_start/raw_end) 누락·무효로 안전 보류(원본 유지)했습니다. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요.',
        'diagnostics': {
          ...Map<String, dynamic>.from(missingRawJson['diagnostics'] as Map),
          'passed_word_count': 2,
          'denominator_word_count': 3,
          'required_word_count': 2,
          'raw_boundary_guarded_word_count': 1,
          'raw_boundary_guard_note':
              '미확인 어절 인접 1어절은 원시 경계(raw_start/raw_end) 누락·무효로 안전 보류(원본 유지)했습니다. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요.',
          'decision_code': 'partial_baseline_f0_insufficient',
          'decision_summary':
              '실측 18프레임 / 필요 25프레임 부족으로 보류. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요.',
        },
      };
      final holdbackParsed = ProsodyDiagnostics.fromJson(
        holdbackGuardJson,
        transcript: '제 미확인',
        duration: 1.0,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(
                key: const ValueKey('holdback-guard'),
                analysis: holdbackParsed,
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.textContaining('주변 보호 유지 1개'), findsOneWidget);
      expect(
        find.text('정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요.'),
        findsWidgets,
      );
      expect(
        find.textContaining('[partial_baseline_f0_insufficient]'),
        findsNothing,
      );
      expect(find.textContaining('실측 18프레임'), findsNothing);
      expect(find.textContaining('최신 워커로 갱신'), findsNothing);
    },
  );

  testWidgets(
    'pitch rollback vs tempo applied disambiguation in fallback parser and widget UI',
    (tester) async {
      final n = (1.0 * 100).round() + 1;
      final frames = [
        for (int i = 0; i < n; i++)
          {
            'time': i / 100.0,
            'f0_hz': 170.0,
            'voiced': true,
            'confidence': 0.9,
          },
      ];
      Map<String, dynamic> wordDiag({
        required String id,
        required String text,
        required double start,
        required double end,
        required String outcome,
        required String reasonCode,
        required String reasonDetail,
        double tempoRate = 1.0,
        bool tempoApplied = false,
      }) => {
        'word_id': id,
        'text': text,
        'alignment_status': 'aligned',
        'alignment_confidence': 0.95,
        'start': start,
        'end': end,
        'duration_ms': ((end - start) * 1000).round(),
        'output_start': start,
        'output_end': end,
        'output_duration_ms': ((end - start) * 1000).round(),
        'f0_measured': true,
        'total_f0_frames': 10,
        'voiced_frames': 10,
        'valid_f0_frames': 10,
        'excluded_low_energy': 0,
        'excluded_unvoiced': 0,
        'excluded_low_confidence': 0,
        'excluded_jump': 0,
        'pitch_analyzable': true,
        'pitch_adjustable': true,
        'tempo_adjustable': true,
        'planned_action': 'emphasize',
        'outcome': outcome,
        'reason_code': reasonCode,
        'reason_detail': reasonDetail,
        'tempo_rate': tempoRate,
        'tempo_applied': tempoApplied,
      };

      // Omit applied_word_count to verify fallback counts tempoApplied on reverted_verification_failed
      final mixedRollbackJson = {
        'schema_version': 2,
        'status': 'applied',
        'audio_changed': true,
        'f0_method': 'pyin-10ms-v1',
        'resynthesis_method': 'td-psola-tsm-v1',
        'output_duration_seconds': 1.0,
        'reason':
            '억양 검증 기준 미달 어절(오늘)은 억양만 원본으로 복귀하고 말 빠르기만 다듬었습니다.',
        'alignment': {
          'schema_version': 2,
          'transcript': '강조 오늘',
          'language': 'ko',
          'duration_seconds': 1.0,
          'status': 'candidate',
          'method': 'ctc-viterbi-candidate-v1',
          'model_revision': 'a' * 40,
          'words': [
            {
              'id': 'w0',
              'text': '강조',
              'status': 'aligned',
              'start': 0.1,
              'end': 0.4,
              'confidence': 0.95,
            },
            {
              'id': 'w1',
              'text': '오늘',
              'status': 'aligned',
              'start': 0.5,
              'end': 0.9,
              'confidence': 0.95,
            },
          ],
          'reason': '전체 후보',
        },
        'source_f0': frames,
        'target_f0': [for (int i = 0; i < n; i++) 170.0],
        'output_f0': frames,
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '강조',
            'action': 'emphasize',
            'target_semitones': 1.5,
            'target_slope_st_per_sec': 0.0,
            'applied': true,
            'source_mean_hz': 170.0,
            'target_mean_hz': 185.0,
            'output_mean_hz': 185.0,
            'measured_semitones': 1.46,
            'output_start': 0.1,
            'output_end': 0.4,
            'reason': '강조',
          },
          {
            'word_id': 'w1',
            'text': '오늘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'source_mean_hz': 170.0,
            'target_mean_hz': 170.0,
            'output_mean_hz': 170.0,
            'measured_semitones': 0.0,
            'output_start': 0.5,
            'output_end': 0.9,
            'reason': '출력 음정 검증 기준 미달로 억양은 원본으로 복귀하고 말 빠르기 조절(1.20x)만 적용했습니다.',
          },
        ],
        'wav_base64': base64Encode(pcmToWav(Uint8List(32000))),
        'diagnostics': {
          'total_word_count': 2,
          'aligned_word_count': 2,
          'f0_analyzable_word_count': 2,
          'pitch_adjustable_word_count': 2,
          'denominator_word_count': 2,
          'passed_word_count': 2,
          'required_word_count': 1,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 1.0,
          'output_duration_seconds': 1.0,
          'tempo_adjusted_words': 1,
          'decision_code': 'applied',
          'decision_summary': '검증 원복 1어절(중 1어절 속도 적용).',
          'words': [
            wordDiag(
              id: 'w0',
              text: '강조',
              start: 0.1,
              end: 0.4,
              outcome: 'adjusted',
              reasonCode: 'prosody_emphasize',
              reasonDetail: '강조 적용',
              tempoApplied: true,
              tempoRate: 1.15,
            ),
            wordDiag(
              id: 'w1',
              text: '오늘',
              start: 0.5,
              end: 0.9,
              outcome: 'reverted_verification_failed',
              reasonCode: 'synth_verify_output_frames',
              reasonDetail: '출력 유성 음정이 충분히 확인되지 않아 억양만 원본으로 복귀했고 말 빠르기 조절(1.20x)을 적용했습니다.',
              tempoApplied: true,
              tempoRate: 1.20,
            ),
          ],
        },
      };

      final parsed = ProsodyDiagnostics.fromJson(
        mixedRollbackJson,
        transcript: '강조 오늘',
        duration: 1.0,
      );
      expect(parsed.sentenceDiagnosis!.appliedWordCount, 2);
      expect(parsed.sentenceDiagnosis!.revertedWordCount, 1);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(
                key: const ValueKey('reverted-plus-tempo'),
                analysis: parsed,
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.text('전체 2개 중 2개 낱말을 조정했어요.'), findsOneWidget);
      expect(
        find.textContaining('억양 원래대로 유지 1개(그중 말 빠르기 조절 1개)'),
        findsOneWidget,
      );
      expect(find.text('억양(강조) · 말 빠르기 1.15배 조절'), findsOneWidget);
      expect(find.text('억양 원래대로 유지 · 말 빠르기 1.20배 조절'), findsOneWidget);
      expect(
        find.text('억양은 원래 목소리로 유지했고, 말 빠르기만 조절했어요.'),
        findsOneWidget,
      );
      expect(find.textContaining('검증 실패'), findsNothing);

      // Pitch-reverted only (tempo_applied: false) keeps original label without '중 속도 적용'
      final revertedOnlyJson = {
        ...mixedRollbackJson,
        'diagnostics': {
          ...Map<String, dynamic>.from(mixedRollbackJson['diagnostics'] as Map),
          'applied_word_count': 1,
          'reverted_word_count': 1,
          'tempo_adjusted_words': 0,
          'words': [
            wordDiag(
              id: 'w0',
              text: '강조',
              start: 0.1,
              end: 0.4,
              outcome: 'adjusted',
              reasonCode: 'prosody_emphasize',
              reasonDetail: '강조 적용',
            ),
            wordDiag(
              id: 'w1',
              text: '오늘',
              start: 0.5,
              end: 0.9,
              outcome: 'reverted_verification_failed',
              reasonCode: 'synth_verify_output_frames',
              reasonDetail: '원본 음성을 유지했습니다.',
              tempoApplied: false,
            ),
          ],
        },
      };
      final parsedRevertedOnly = ProsodyDiagnostics.fromJson(
        revertedOnlyJson,
        transcript: '강조 오늘',
        duration: 1.0,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(
                key: const ValueKey('reverted-only'),
                analysis: parsedRevertedOnly,
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.text('전체 2개 중 1개 낱말을 조정했어요.'), findsOneWidget);
      expect(find.textContaining('억양 원래대로 유지 1개'), findsOneWidget);
      expect(find.textContaining('그중 말 빠르기 조절'), findsNothing);
      expect(find.text('억양은 원래 목소리로 유지했어요.'), findsOneWidget);
      expect(find.textContaining('검증 실패'), findsNothing);
    },
  );

  testWidgets(
    'VoicePitchPage renders mixed sentence API response with ID-disambiguated chips matching diagnostics',
    (tester) async {
      FlutterSecureStorage.setMockInitialValues({});
      final origWav = pcmToWav(Uint8List(64000)); // 2.0s
      final synthWav = pcmToWav(Uint8List(61440)); // 1.92s
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (call) async {
              if (call.method == 'pickAudio') return origWav;
              return null;
            },
          );

      Map<String, dynamic> wordDiag({
        required String id,
        required String text,
        required double start,
        required double end,
        required double outStart,
        required double outEnd,
        required String plannedAction,
        required String outcome,
        required String reasonCode,
        required String reasonDetail,
        double tempoRate = 1.0,
        bool tempoApplied = false,
      }) => {
        'word_id': id,
        'text': text,
        'alignment_status': 'aligned',
        'alignment_confidence': 0.95,
        'start': start,
        'end': end,
        'duration_ms': ((end - start) * 1000).round(),
        'output_start': outStart,
        'output_end': outEnd,
        'output_duration_ms': ((outEnd - outStart) * 1000).round(),
        'f0_measured': true,
        'total_f0_frames': 10,
        'voiced_frames': 10,
        'valid_f0_frames': 10,
        'excluded_low_energy': 0,
        'excluded_unvoiced': 0,
        'excluded_low_confidence': 0,
        'excluded_jump': 0,
        'pitch_analyzable': true,
        'pitch_adjustable': true,
        'tempo_adjustable': true,
        'planned_action': plannedAction,
        'outcome': outcome,
        'reason_code': reasonCode,
        'reason_detail': reasonDetail,
        'tempo_rate': tempoRate,
        'tempo_applied': tempoApplied,
      };

      final mixedApiJson = {
        'schema_version': 2,
        'status': 'applied',
        'audio_changed': true,
        'f0_method': 'pyin-10ms-v1',
        'resynthesis_method': 'td-psola-tsm-v1',
        'output_duration_seconds': 1.92,
        'wav_base64': base64Encode(synthWav),
        'reason':
            '조정 대상 어절(설명)에 연속 F0 억양 곡선을 적용하고 출력 음정을 확인했습니다. 말 빠르기(오늘)를 음높이 유지 상태로 다듬었습니다. 억양 검증 기준 미달 어절(오늘)은 억양만 원본으로 복귀하고 말 빠르기만 다듬었습니다. 억양·속도 미조정 어절과 무성음은 원본을 보존했습니다. 억양 검증 기준 미달 어절(마무리)은 원본을 유지했습니다.',
        'alignment': {
          'schema_version': 2,
          'transcript': '설명 오늘 오늘 마무리 이야기',
          'language': 'ko',
          'duration_seconds': 2.0,
          'status': 'candidate',
          'method': 'ctc-viterbi-candidate-v1',
          'model_revision': 'a' * 40,
          'words': [
            {
              'id': 'w0',
              'text': '설명',
              'status': 'aligned',
              'start': 0.02,
              'end': 0.18,
              'confidence': 0.95,
            },
            {
              'id': 'w1',
              'text': '오늘',
              'status': 'aligned',
              'start': 0.20,
              'end': 0.38,
              'confidence': 0.95,
            },
            {
              'id': 'w2',
              'text': '오늘',
              'status': 'aligned',
              'start': 0.40,
              'end': 0.58,
              'confidence': 0.95,
            },
            {
              'id': 'w3',
              'text': '마무리',
              'status': 'aligned',
              'start': 0.60,
              'end': 0.76,
              'confidence': 0.95,
            },
            {
              'id': 'w4',
              'text': '이야기',
              'status': 'aligned',
              'start': 0.78,
              'end': 0.94,
              'confidence': 0.95,
            },
          ],
          'reason': '전체 후보',
        },
        'source_f0': [
          for (var i = 0; i <= 200; i++)
            {
              'time': i / 100.0,
              'f0_hz': (i >= 10 && i <= 190) ? 175.0 : null,
              'voiced': i >= 10 && i <= 190,
              'confidence': 0.9,
            },
        ],
        'target_f0': [
          for (var i = 0; i <= 200; i++)
            (i >= 10 && i <= 190) ? 185.0 : null,
        ],
        'output_f0': [
          for (var i = 0; i <= 192; i++)
            {
              'time': i / 100.0,
              'f0_hz': (i >= 10 && i <= 182) ? 185.0 : null,
              'voiced': i >= 10 && i <= 182,
              'confidence': 0.9,
            },
        ],
        'time_map': [
          {
            'source_start': 0.0,
            'source_end': 0.20,
            'output_start': 0.0,
            'output_end': 0.20,
            'kind': 'preserved',
            'rate': 1.0,
          },
          {
            'source_start': 0.20,
            'source_end': 0.38,
            'output_start': 0.20,
            'output_end': 0.34,
            'kind': 'tempo_adjusted',
            'rate': 1.28,
          },
          {
            'source_start': 0.38,
            'source_end': 0.40,
            'output_start': 0.34,
            'output_end': 0.36,
            'kind': 'preserved',
            'rate': 1.0,
          },
          {
            'source_start': 0.40,
            'source_end': 0.58,
            'output_start': 0.36,
            'output_end': 0.50,
            'kind': 'tempo_adjusted',
            'rate': 1.28,
          },
          {
            'source_start': 0.58,
            'source_end': 2.0,
            'output_start': 0.50,
            'output_end': 1.92,
            'kind': 'preserved',
            'rate': 1.0,
          },
        ],
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '설명',
            'action': 'emphasize',
            'target_semitones': 1.5,
            'target_slope_st_per_sec': 0.0,
            'applied': true,
            'source_mean_hz': 175.0,
            'target_mean_hz': 190.8,
            'output_mean_hz': 189.7,
            'measured_semitones': 1.4,
            'output_start': 0.02,
            'output_end': 0.18,
            'reason': '강조',
          },
          {
            'word_id': 'w1',
            'text': '오늘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'source_mean_hz': 175.0,
            'target_mean_hz': 175.0,
            'output_mean_hz': 175.0,
            'measured_semitones': 0.0,
            'output_start': 0.20,
            'output_end': 0.34,
            'reason': '억양은 원본을 유지하고 말 빠르기 조절(1.28x)만 적용했습니다.',
          },
          {
            'word_id': 'w2',
            'text': '오늘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'source_mean_hz': 175.0,
            'target_mean_hz': 175.0,
            'output_mean_hz': 175.0,
            'measured_semitones': 0.0,
            'output_start': 0.36,
            'output_end': 0.50,
            'reason': '출력 음정 검증 기준 미달로 억양은 원본으로 복귀하고 말 빠르기 조절(1.28x)만 적용했습니다.',
          },
          {
            'word_id': 'w3',
            'text': '마무리',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'source_mean_hz': 175.0,
            'target_mean_hz': 175.0,
            'output_mean_hz': 175.0,
            'measured_semitones': 0.0,
            'output_start': 0.52,
            'output_end': 0.68,
            'reason': '출력 음정 검증 기준 미달로 해당 어절만 원본을 유지했습니다.',
          },
          {
            'word_id': 'w4',
            'text': '이야기',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'source_mean_hz': 175.0,
            'target_mean_hz': 175.0,
            'output_mean_hz': 175.0,
            'measured_semitones': 0.0,
            'output_start': 0.70,
            'output_end': 0.86,
            'reason': '유지',
          },
        ],
        'diagnostics': {
          'total_word_count': 5,
          'aligned_word_count': 5,
          'f0_analyzable_word_count': 5,
          'pitch_adjustable_word_count': 5,
          'applied_word_count': 3,
          'reverted_word_count': 2,
          'denominator_word_count': 5,
          'passed_word_count': 5,
          'required_word_count': 3,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 2.0,
          'output_duration_seconds': 1.92,
          'tempo_adjusted_words': 2,
          'decision_code': 'applied',
          'decision_summary': '비대상·무성음 대신 억양·속도 미조정 어절 보존',
          'words': [
            wordDiag(
              id: 'w0',
              text: '설명',
              start: 0.02,
              end: 0.18,
              outStart: 0.02,
              outEnd: 0.18,
              plannedAction: 'emphasize',
              outcome: 'adjusted',
              reasonCode: 'prosody_emphasize',
              reasonDetail: '강조',
            ),
            wordDiag(
              id: 'w1',
              text: '오늘',
              start: 0.20,
              end: 0.38,
              outStart: 0.20,
              outEnd: 0.34,
              plannedAction: 'keep',
              outcome: 'adjusted',
              reasonCode: 'tempo_adjusted',
              reasonDetail: '말 빠르기 조절(1.28x)을 적용했습니다.',
              tempoApplied: true,
              tempoRate: 1.28,
            ),
            wordDiag(
              id: 'w2',
              text: '오늘',
              start: 0.40,
              end: 0.58,
              outStart: 0.36,
              outEnd: 0.50,
              plannedAction: 'emphasize',
              outcome: 'reverted_verification_failed',
              reasonCode: 'synth_verify_output_frames',
              reasonDetail:
                  '출력 유성 음정이 충분히 확인되지 않아 억양만 원본으로 복귀했고 말 빠르기 조절(1.28x)을 적용했습니다.',
              tempoApplied: true,
              tempoRate: 1.28,
            ),
            wordDiag(
              id: 'w3',
              text: '마무리',
              start: 0.60,
              end: 0.76,
              outStart: 0.52,
              outEnd: 0.68,
              plannedAction: 'fall_end',
              outcome: 'reverted_verification_failed',
              reasonCode: 'synth_verify_output_frames',
              reasonDetail: '원본 음성을 유지했습니다.',
              tempoApplied: false,
            ),
            wordDiag(
              id: 'w4',
              text: '이야기',
              start: 0.78,
              end: 0.94,
              outStart: 0.70,
              outEnd: 0.86,
              plannedAction: 'keep',
              outcome: 'kept_natural',
              reasonCode: 'prosody_kept_natural',
              reasonDetail: '유지',
              tempoApplied: false,
            ),
          ],
        },
      };

      final client = MockClient((request) async {
        final body = switch (request.url.path) {
          '/voice/import' => {'wav_base64': base64Encode(origWav)},
          '/voice/transcribe' => {'text': '설명 오늘 오늘 마무리 이야기'},
          '/voice/prosody/v2/analyze' => mixedApiJson,
          _ => throw StateError('Unexpected ${request.url.path}'),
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
      await tester.tap(find.text('파일 불러오기'));
      await tester.pumpAndSettle();
      final confirm = find.byKey(const Key('confirm-voice-transcript'));
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();

      final diagScroll = find.byType(Scrollable).first;
      await tester.scrollUntilVisible(
        find.text('목소리 조정이 완료됐어요.'),
        100,
        scrollable: diagScroll,
      );

      expect(
        find.text('설명 (강조 · 목표 +1.5반음 / 조정 후 +1.4반음)'),
        findsOneWidget,
      );
      expect(find.text('오늘 (말 빠르기 1.28배 조절)'), findsOneWidget);
      expect(find.text('오늘 (억양 원래대로 유지 · 말 빠르기 1.28배)'), findsOneWidget);
      expect(find.text('마무리 (억양 원래대로 유지)'), findsOneWidget);
      expect(find.text('이야기 (원본 유지)'), findsOneWidget);
      expect(find.text('오늘 (원본 유지)'), findsNothing);
      expect(find.text('마무리 (원본 유지)'), findsNothing);

      await tester.ensureVisible(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
      await tester.pumpAndSettle();

      expect(find.text('전체 5개 중 3개 낱말을 조정했어요.'), findsOneWidget);
      expect(
        find.textContaining('억양 원래대로 유지 2개(그중 말 빠르기 조절 1개)'),
        findsOneWidget,
      );
      expect(find.text('말 빠르기 1.28배 조절'), findsOneWidget);
      expect(find.text('억양 원래대로 유지 · 말 빠르기 1.28배 조절'), findsOneWidget);
      expect(find.textContaining('tempo_adjusted'), findsNothing);
      expect(find.textContaining('synth_verify_output_frames'), findsNothing);

      // Partial-alignment tempo-only (no pitch applied) still shows tempo chips + uncertain chip
      final partialTempoOnlyJson = {
        'schema_version': 2,
        'status': 'partial',
        'audio_changed': true,
        'f0_method': 'pyin-10ms-v1',
        'resynthesis_method': 'td-psola-tsm-v1',
        'output_duration_seconds': 1.92,
        'wav_base64': base64Encode(synthWav),
        'reason':
            '일부 구간의 발음 위치를 확인하지 못해 해당 구간은 원본을 유지했어요. 말 빠르기(오늘)를 음높이 유지 상태로 다듬었습니다.',
        'alignment': {
          'schema_version': 2,
          'transcript': '오늘 미확인',
          'language': 'ko',
          'duration_seconds': 2.0,
          'status': 'partial',
          'method': 'ctc-viterbi-candidate-v1',
          'model_revision': 'a' * 40,
          'words': [
            {
              'id': 'w0',
              'text': '오늘',
              'status': 'aligned',
              'start': 0.05,
              'end': 0.35,
              'confidence': 0.95,
            },
            {
              'id': 'w1',
              'text': '미확인',
              'status': 'uncertain',
              'confidence': 0.0,
            },
          ],
          'reason': '부분 정렬',
        },
        'source_f0': mixedApiJson['source_f0'],
        'target_f0': [
          for (var i = 0; i <= 200; i++)
            (i >= 10 && i <= 190) ? 175.0 : null,
        ],
        'output_f0': mixedApiJson['output_f0'],
        'time_map': [
          {
            'source_start': 0.0,
            'source_end': 0.40,
            'output_start': 0.0,
            'output_end': 0.32,
            'kind': 'tempo_adjusted',
            'rate': 1.25,
          },
          {
            'source_start': 0.40,
            'source_end': 2.0,
            'output_start': 0.32,
            'output_end': 1.92,
            'kind': 'protected_uncertain',
            'rate': 1.0,
          },
        ],
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '오늘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'source_mean_hz': 175.0,
            'target_mean_hz': 175.0,
            'output_mean_hz': 175.0,
            'measured_semitones': 0.0,
            'output_start': 0.05,
            'output_end': 0.29,
            'reason': '억양은 원본을 유지하고 말 빠르기 조절(1.25x)만 적용했습니다.',
          },
          {
            'word_id': 'w1',
            'text': '미확인',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': '미확인',
          },
        ],
        'diagnostics': {
          'total_word_count': 2,
          'aligned_word_count': 1,
          'f0_analyzable_word_count': 1,
          'pitch_adjustable_word_count': 1,
          'applied_word_count': 1,
          'reverted_word_count': 0,
          'denominator_word_count': 1,
          'passed_word_count': 1,
          'required_word_count': 1,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 2.0,
          'output_duration_seconds': 1.92,
          'tempo_adjusted_words': 1,
          'decision_code': 'partial_applied',
          'decision_summary': '부분 정렬 속도만 적용',
          'words': [
            wordDiag(
              id: 'w0',
              text: '오늘',
              start: 0.05,
              end: 0.35,
              outStart: 0.05,
              outEnd: 0.29,
              plannedAction: 'keep',
              outcome: 'adjusted',
              reasonCode: 'tempo_adjusted',
              reasonDetail: '말 빠르기 조절(1.25x)을 적용했습니다.',
              tempoApplied: true,
              tempoRate: 1.25,
            ),
            {
              'word_id': 'w1',
              'text': '미확인',
              'alignment_status': 'uncertain',
              'f0_measured': false,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'align_uncertain',
              'reason_detail': '위치 미확인',
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
          ],
        },
      };
      final parsedPartialTempoOnly = ProsodyDiagnostics.fromJson(
        partialTempoOnlyJson,
        transcript: '오늘 미확인',
        duration: 2.0,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: ProsodyDiagnosticsView(
                key: const ValueKey('partial-tempo-only-chips'),
                analysis: parsedPartialTempoOnly,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('낱말별 말 빠르기 조정 결과'), findsOneWidget);
      expect(find.text('오늘 (말 빠르기 1.25배 조절)'), findsOneWidget);
      expect(find.text('미확인 (위치 미확인 · 원본 유지)'), findsOneWidget);
    },
  );

  testWidgets(
    'hides all raw backend sentinels from visible text and semantics across statuses and unknown codes',
    (tester) async {
      List<String> collectSemanticsTexts(Finder rootFinder) {
        final root = tester.getSemantics(rootFinder);
        final texts = <String>[];
        void visit(SemanticsNode node) {
          if (node.label.isNotEmpty) texts.add(node.label);
          if (node.value.isNotEmpty) texts.add(node.value);
          if (node.hint.isNotEmpty) texts.add(node.hint);
          if (node.tooltip.isNotEmpty) texts.add(node.tooltip);
          node.visitChildren((child) {
            visit(child);
            return true;
          });
        }
        visit(root);
        return texts;
      }

      const sentinels = [
        'RAW_ANALYSIS_REASON_SENTINEL_001',
        'RAW_DECISION_SUMMARY_SENTINEL_002',
        'RAW_DECISION_CODE_SENTINEL_003',
        'RAW_GUARD_NOTE_SENTINEL_004',
        'RAW_BOUNDARY_NOTE_SENTINEL_005',
        'RAW_REASON_DETAIL_SENTINEL_006',
        'UNKNOWN_FUTURE_CODE_SENTINEL_007',
        'RAW_PLAN_REASON_SENTINEL_008',
      ];

      final synthWav = pcmToWav(Uint8List(61440)); // 1.92s
      final sentinelPartialJson = {
        'schema_version': 2,
        'status': 'partial',
        'audio_changed': true,
        'f0_method': 'pyin-10ms-v1',
        'resynthesis_method': 'td-psola-tsm-v1',
        'output_duration_seconds': 1.92,
        'wav_base64': base64Encode(synthWav),
        'reason': sentinels[0],
        'alignment': {
          'schema_version': 2,
          'transcript': '하나 오늘 미확인',
          'language': 'ko',
          'duration_seconds': 2.0,
          'status': 'partial',
          'words': [
            {
              'id': 'w0',
              'text': '하나',
              'status': 'aligned',
              'start': 0.05,
              'end': 0.30,
              'confidence': 0.95,
            },
            {
              'id': 'w1',
              'text': '오늘',
              'status': 'aligned',
              'start': 0.35,
              'end': 0.75,
              'confidence': 0.95,
            },
            {
              'id': 'w2',
              'text': '미확인',
              'status': 'uncertain',
              'start': null,
              'end': null,
              'confidence': 0.0,
            },
          ],
        },
        'source_f0': [
          for (var i = 0; i <= 200; i++)
            {
              'time': i / 100.0,
              'f0_hz': (i >= 5 && i <= 75) ? 180.0 : null,
              'voiced': i >= 5 && i <= 75,
              'confidence': (i >= 5 && i <= 75) ? 0.9 : 0.1,
            },
        ],
        'target_f0': [
          for (var i = 0; i <= 200; i++) (i >= 5 && i <= 75) ? 180.0 : null,
        ],
        'output_f0': [
          for (var i = 0; i <= 192; i++)
            {
              'time': i / 100.0,
              'f0_hz': (i >= 5 && i <= 67) ? 180.0 : null,
              'voiced': i >= 5 && i <= 67,
              'confidence': (i >= 5 && i <= 67) ? 0.9 : 0.1,
            },
        ],
        'time_map': [
          {
            'source_start': 0.0,
            'source_end': 0.35,
            'output_start': 0.0,
            'output_end': 0.35,
            'kind': 'preserved',
            'rate': 1.0,
          },
          {
            'source_start': 0.35,
            'source_end': 0.75,
            'output_start': 0.35,
            'output_end': 0.67,
            'kind': 'tempo_adjusted',
            'rate': 1.25,
          },
          {
            'source_start': 0.75,
            'source_end': 2.0,
            'output_start': 0.67,
            'output_end': 1.92,
            'kind': 'protected_uncertain',
            'rate': 1.0,
          },
        ],
        'word_plans': [
          {
            'word_id': 'w0',
            'text': '하나',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'output_start': 0.05,
            'output_end': 0.30,
            'reason': sentinels[7],
          },
          {
            'word_id': 'w1',
            'text': '오늘',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'output_start': 0.35,
            'output_end': 0.67,
            'reason': sentinels[7],
          },
          {
            'word_id': 'w2',
            'text': '미확인',
            'action': 'keep',
            'target_semitones': 0.0,
            'target_slope_st_per_sec': 0.0,
            'applied': false,
            'reason': sentinels[7],
          },
        ],
        'diagnostics': {
          'total_word_count': 3,
          'aligned_word_count': 2,
          'f0_analyzable_word_count': 2,
          'pitch_adjustable_word_count': 1,
          'applied_word_count': 1,
          'reverted_word_count': 1,
          'denominator_word_count': 2,
          'passed_word_count': 2,
          'required_word_count': 1,
          'excluded_short_word_count': 0,
          'source_duration_seconds': 2.0,
          'output_duration_seconds': 1.92,
          'pauses_shortened': 0,
          'total_pause_removed_ms': 0,
          'tempo_adjusted_words': 1,
          'raw_boundary_guarded_word_count': 1,
          'raw_boundary_guard_note': sentinels[3],
          'decision_code': sentinels[2],
          'decision_summary': sentinels[1],
          'words': [
            {
              'word_id': 'w0',
              'text': '하나',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.95,
              'start': 0.05,
              'end': 0.30,
              'duration_ms': 250,
              'boundary_note': sentinels[4],
              'f0_measured': true,
              'total_f0_frames': 26,
              'voiced_frames': 25,
              'valid_f0_frames': 24,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 1,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': true,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': sentinels[6],
              'reason_detail': sentinels[5],
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
            {
              'word_id': 'w1',
              'text': '오늘',
              'alignment_status': 'aligned',
              'alignment_confidence': 0.95,
              'start': 0.35,
              'end': 0.75,
              'duration_ms': 400,
              'f0_measured': true,
              'total_f0_frames': 41,
              'voiced_frames': 40,
              'valid_f0_frames': 38,
              'excluded_low_energy': 0,
              'excluded_unvoiced': 1,
              'excluded_low_confidence': 0,
              'excluded_jump': 0,
              'pitch_analyzable': true,
              'pitch_adjustable': true,
              'tempo_adjustable': true,
              'planned_action': 'emphasize',
              'outcome': 'reverted_verification_failed',
              'reason_code': 'synth_verify_output_frames',
              'reason_detail': sentinels[5],
              'tempo_rate': 1.25,
              'tempo_applied': true,
            },
            {
              'word_id': 'w2',
              'text': '미확인',
              'alignment_status': 'uncertain',
              'alignment_confidence': null,
              'f0_measured': false,
              'total_f0_frames': null,
              'voiced_frames': null,
              'valid_f0_frames': null,
              'excluded_low_energy': null,
              'excluded_unvoiced': null,
              'excluded_low_confidence': null,
              'excluded_jump': null,
              'pitch_analyzable': false,
              'pitch_adjustable': false,
              'tempo_adjustable': false,
              'planned_action': 'keep',
              'outcome': 'kept_uncertain',
              'reason_code': 'align_uncertain',
              'reason_detail': sentinels[5],
              'tempo_rate': 1.0,
              'tempo_applied': false,
            },
          ],
        },
      };

      final parsedPartial = ProsodyDiagnostics.fromJson(
        sentinelPartialJson,
        transcript: '하나 오늘 미확인',
        duration: 2.0,
      );
      // Model preserves all raw fields for contract/debugging integrity.
      expect(parsedPartial.reason, sentinels[0]);
      expect(parsedPartial.sentenceDiagnosis!.decisionSummary, sentinels[1]);
      expect(parsedPartial.sentenceDiagnosis!.decisionCode, sentinels[2]);
      expect(parsedPartial.sentenceDiagnosis!.rawBoundaryGuardNote, sentinels[3]);
      expect(parsedPartial.sentenceDiagnosis!.words[0].boundaryNote, sentinels[4]);
      expect(parsedPartial.sentenceDiagnosis!.words[0].reasonDetail, sentinels[5]);
      expect(parsedPartial.sentenceDiagnosis!.words[0].reasonCode, sentinels[6]);

      final semanticsHandle = tester.ensureSemantics();
      try {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: ProsodyDiagnosticsView(
                  key: const ValueKey('sentinel-partial'),
                  analysis: parsedPartial,
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
        await tester.pumpAndSettle();

        expect(find.text('조정할 수 있는 부분을 다듬었어요.'), findsOneWidget);
        expect(find.text('전체 3개 중 1개 낱말을 조정했어요.'), findsOneWidget);
        expect(find.text('이 낱말은 원래 목소리로 남겨뒀어요.'), findsOneWidget);
        expect(
          find.text('억양은 원래 목소리로 유지했고, 말 빠르기만 조절했어요.'),
          findsOneWidget,
        );
        expect(
          find.text('정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요.'),
          findsWidgets,
        );

        final partialSemantics = collectSemanticsTexts(
          find.byType(ProsodyDiagnosticsView),
        );
        expect(
          partialSemantics.any((t) => t.contains('목소리 높낮이 그래프, 60에서 500 헤르츠')),
          isTrue,
        );
        expect(partialSemantics.any((t) => t.contains('F0')), isFalse);
        for (final s in sentinels) {
          expect(find.textContaining(s), findsNothing);
          expect(partialSemantics.any((t) => t.contains(s)), isFalse);
        }

        // Kept / unavailable / failed without diagnostics and with empty words render safely.
        for (final entry in const [
          ('kept', 'unavailable', '원본 목소리를 유지했어요.'),
          ('unavailable', 'unavailable', '지금은 목소리를 조정하지 못했어요.'),
          ('failed', 'failed', '지금은 목소리를 조정하지 못했어요.'),
        ]) {
          final minimalJson = {
            'schema_version': 2,
            'status': entry.$1,
            'audio_changed': false,
            'reason': sentinels[0],
            'f0_method': 'pyin-10ms-v1',
            'alignment': {
              'schema_version': 2,
              'transcript': '하루만 미뤄줘',
              'language': 'ko',
              'duration_seconds': 1.0,
              'status': entry.$2,
              'words': <Object>[],
            },
            'source_f0': diagnostic()['source_f0'],
          };
          final parsedMinimal = ProsodyDiagnostics.fromJson(
            minimalJson,
            transcript: '하루만 미뤄줘',
            duration: 1.0,
          );
          expect(parsedMinimal.sentenceDiagnosis, isNull);
          expect(parsedMinimal.words, isEmpty);

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ProsodyDiagnosticsView(
                    key: ValueKey('minimal-${entry.$1}'),
                    analysis: parsedMinimal,
                  ),
                ),
              ),
            ),
          );
          await tester.tap(find.text('목소리 높낮이·낱말별 상세 보기'));
          await tester.pumpAndSettle();

          expect(find.text(entry.$3), findsOneWidget);
          if (entry.$1 == 'kept') {
            expect(
              find.text(
                '이번에는 원본 목소리를 유지했어요. 원본을 듣거나 아래에서 음정을 직접 조절할 수 있어요.',
              ),
              findsOneWidget,
            );
            expect(find.textContaining('자연스러워'), findsNothing);
          }
          expect(
            find.text('낱말 위치를 확인하지 못해 원본 목소리를 그대로 유지했어요.'),
            findsOneWidget,
          );
          expect(find.textContaining(sentinels[0]), findsNothing);
          final minSemantics = collectSemanticsTexts(
            find.byType(ProsodyDiagnosticsView),
          );
          expect(minSemantics.any((t) => t.contains(sentinels[0])), isFalse);
        }

        // Kept with unknown decision_code must NOT claim naturalness, whereas kept_natural does.
        for (final keptCase in const [
          (
            'UNKNOWN_KEPT_DECISION_SENTINEL',
            '이번에는 원본 목소리를 유지했어요. 원본을 듣거나 아래에서 음정을 직접 조절할 수 있어요.',
            false,
          ),
          (
            'kept_natural',
            '지금의 억양이 자연스러워 원래 목소리를 그대로 유지했어요. 필요하면 아래에서 음정을 직접 조절할 수 있어요.',
            true,
          ),
        ]) {
          final keptDiagJson = {
            'schema_version': 2,
            'status': 'kept',
            'audio_changed': false,
            'reason': sentinels[0],
            'f0_method': 'pyin-10ms-v1',
            'alignment': diagnostic()['alignment'],
            'source_f0': diagnostic()['source_f0'],
            'diagnostics': {
              'total_word_count': 2,
              'aligned_word_count': 2,
              'denominator_word_count': 2,
              'passed_word_count': 2,
              'required_word_count': 1,
              'excluded_short_word_count': 0,
              'source_duration_seconds': 1.0,
              'output_duration_seconds': 1.0,
              'decision_code': keptCase.$1,
              'decision_summary': sentinels[1],
              'words': <Object>[],
            },
          };
          final parsedKept = ProsodyDiagnostics.fromJson(
            keptDiagJson,
            transcript: '하루만 미뤄줘',
            duration: 1.0,
          );
          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ProsodyDiagnosticsView(
                    key: ValueKey('kept-${keptCase.$1}'),
                    analysis: parsedKept,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(find.text('원본 목소리를 유지했어요.'), findsOneWidget);
          expect(find.text(keptCase.$2), findsOneWidget);
          expect(find.textContaining(keptCase.$1), findsNothing);
          if (!keptCase.$3) {
            expect(find.textContaining('자연스러워'), findsNothing);
          }
        }

        // Backend global_f0_insufficient maps to pitch-insufficient copy without leaking code.
        final globalF0Json = {
          ...diagnostic(),
          'status': 'uncertain',
          'reason': sentinels[0],
          'diagnostics': {
            'total_word_count': 2,
            'aligned_word_count': 2,
            'denominator_word_count': 2,
            'passed_word_count': 0,
            'required_word_count': 1,
            'excluded_short_word_count': 0,
            'source_duration_seconds': 1.0,
            'output_duration_seconds': 1.0,
            'decision_code': 'global_f0_insufficient',
            'decision_summary': sentinels[1],
            'words': <Object>[],
          },
        };
        final parsedGlobalF0 = ProsodyDiagnostics.fromJson(
          globalF0Json,
          transcript: '하루만 미뤄줘',
          duration: 1.0,
        );
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: ProsodyDiagnosticsView(
                  key: const ValueKey('uncertain-global-f0'),
                  analysis: parsedGlobalF0,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('일부 낱말을 정확히 확인하기 어려웠어요.'), findsOneWidget);
        expect(
          find.text(
            '목소리의 높낮이를 충분히 확인하기 어려워 원본을 그대로 유지했어요. 또렷하게 다시 녹음하거나 아래에서 음정을 직접 조절할 수 있어요.',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('global_f0_insufficient'), findsNothing);

        // Partial without uncertain words or guard uses neutral partial summary (does not assume position uncertain).
        final neutralPartial = ProsodyDiagnostics(
          sentinels[0],
          1.0,
          const [
            (
              wordId: 'w0',
              text: '하루만',
              alignmentStatus: 'aligned',
              start: 0.0,
              end: 0.5,
              outputStart: null,
              outputEnd: null,
              action: 'emphasize',
              applied: true,
              targetSemitones: 1.2,
              measuredSemitones: 1.1,
              sourceMeanHz: 180.0,
              targetMeanHz: 193.0,
              outputMeanHz: 192.0,
              planReason: null,
            ),
          ],
          const [(time: 0.0, hz: 180.0, targetHz: 193.0, outputHz: 192.0)],
          status: 'partial',
          audioChanged: true,
        );
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: ProsodyDiagnosticsView(
                  key: const ValueKey('neutral-partial'),
                  analysis: neutralPartial,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('조정할 수 있는 부분을 다듬었어요.'), findsOneWidget);
        expect(
          find.text('조정할 수 있는 부분만 다듬고 나머지는 원래 목소리로 남겨뒀어요.'),
          findsOneWidget,
        );
        expect(find.textContaining('위치를 확인하기 어려운'), findsNothing);
      } finally {
        semanticsHandle.dispose();
      }
    },
  );

  testWidgets(
    'masks raw server details, 404 deploy hints, parser errors, and timeouts on adjustment flows while preserving auth errors and original audio',
    (tester) async {
      FlutterSecureStorage.setMockInitialValues({});
      final origWav = pcmToWav(Uint8List(32000));
      final played = <Object?>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (call) async {
              if (call.method == 'pickAudio') return origWav;
              if (call.method == 'play') played.add(call.arguments);
              return null;
            },
          );

      var prosodyMode = '404';
      var transformMode = 'detail';
      final client = MockClient((request) async {
        if (request.url.path == '/voice/import') {
          return http.Response(
            jsonEncode({'wav_base64': base64Encode(origWav)}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        if (request.url.path == '/voice/transcribe') {
          return http.Response(
            jsonEncode({'text': '하루만 미뤄줘'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        if (request.url.path == '/voice/prosody/v2/analyze') {
          if (prosodyMode == '404') {
            return http.Response('Not Found', 404);
          }
          if (prosodyMode == 'timeout') {
            throw TimeoutException('prosody_timeout_raw');
          }
          if (prosodyMode == 'auth') {
            throw const AppAuthenticationException();
          }
          return http.Response(
            jsonEncode({'detail': 'RAW_PROSODY_DETAIL_SECRET'}),
            500,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        if (request.url.path == '/voice/transform') {
          if (transformMode == 'detail') {
            return http.Response(
              jsonEncode({'detail': 'RAW_TRANSFORM_DETAIL_SECRET'}),
              503,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          if (transformMode == '404') {
            return http.Response('Not Found', 404);
          }
          if (transformMode == 'bad-format') {
            return http.Response(
              jsonEncode({'wav_base64': 'invalid', 'semitones': 99}),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          if (transformMode == 'timeout') {
            throw TimeoutException('transform_timeout_raw');
          }
        }
        throw StateError('Unexpected ${request.url.path}');
      });

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(url: 'https://test.run.app', client: client),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.text('파일 불러오기'));
      await tester.pumpAndSettle();

      final scroll = find.byType(Scrollable).first;
      final confirm = find.byKey(const Key('confirm-voice-transcript'));

      // 1) _correctVoice HTTP 404: hides API/Colab deploy wording.
      prosodyMode = '404';
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.text('지금은 목소리를 조정하지 못했어요.'),
        100,
        scrollable: scroll,
      );
      expect(
        find.text('목소리를 조정하지 못했어요. 원본은 그대로예요. 잠시 후 다시 시도해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('API와 코랩'), findsNothing);

      // 2) _correctVoice TimeoutException: delay message + original still playable + retry enabled.
      prosodyMode = 'timeout';
      await tester.scrollUntilVisible(confirm, -150, scrollable: scroll);
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.text('요청 시간이 길어져 목소리를 조정하지 못했어요. 원본은 그대로예요. 잠시 후 다시 시도해 주세요.'),
        100,
        scrollable: scroll,
      );
      expect(find.textContaining('prosody_timeout_raw'), findsNothing);
      await tester.scrollUntilVisible(
        find.text('원본 목소리'),
        -150,
        scrollable: scroll,
      );
      await tester.ensureVisible(find.text('원본 목소리'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('원본 목소리'));
      await tester.pumpAndSettle();
      expect(played, hasLength(1));
      expect((played.single as Map)['pcm'], wavToPcm(origWav));

      // 3) _correctVoice AppAuthenticationException: preserves existing safe auth guidance.
      prosodyMode = 'auth';
      await tester.scrollUntilVisible(confirm, 100, scrollable: scroll);
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.text('자동 인증에 연결하지 못했어요. 인터넷을 확인하고 다시 시도해 주세요.'),
        100,
        scrollable: scroll,
      );

      // 4) _transform errors: server detail, 404 deploy hint, parser format error, timeout.
      final manualHeader = find.text('음정 직접 조절');
      final transformBtn = find.text('선택한 음정으로 변환');
      Future<void> ensureManualPitchExpanded() async {
        await tester.scrollUntilVisible(
          manualHeader,
          150,
          scrollable: scroll,
        );
        await tester.ensureVisible(manualHeader);
        await tester.pumpAndSettle();
        if (transformBtn.evaluate().isEmpty) {
          await tester.tap(manualHeader);
          await tester.pumpAndSettle();
        }
      }

      for (final mode in const ['detail', '404', 'bad-format', 'timeout']) {
        transformMode = mode;
        await ensureManualPitchExpanded();
        await tester.scrollUntilVisible(transformBtn, 150, scrollable: scroll);
        await tester.ensureVisible(transformBtn);
        await tester.pumpAndSettle();
        expect(transformBtn, findsOneWidget);
        await tester.tap(transformBtn);
        await tester.pumpAndSettle();

        final expectedMsg = mode == 'timeout'
            ? '요청 시간이 길어져 목소리를 조정하지 못했어요. 원본은 그대로예요. 잠시 후 다시 시도해 주세요.'
            : '목소리를 조정하지 못했어요. 원본은 그대로예요. 잠시 후 다시 시도해 주세요.';
        await tester.scrollUntilVisible(
          find.text(expectedMsg),
          -200,
          scrollable: scroll,
        );
        expect(find.text(expectedMsg), findsOneWidget);
        expect(find.textContaining('RAW_TRANSFORM_DETAIL_SECRET'), findsNothing);
        expect(find.textContaining('API 서버에 음정 변환'), findsNothing);
        expect(find.textContaining('음성 응답 형식 오류'), findsNothing);
        expect(find.textContaining('transform_timeout_raw'), findsNothing);
      }

      // Transformed playback stays disabled because all transform attempts failed.
      await ensureManualPitchExpanded();
      final playbackBtn = find.text('음정 조절 음성 듣기');
      await tester.scrollUntilVisible(
        playbackBtn,
        150,
        scrollable: scroll,
      );
      await tester.ensureVisible(playbackBtn);
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<OutlinedButton>(
              find.widgetWithText(OutlinedButton, '음정 조절 음성 듣기'),
            )
            .onPressed,
        isNull,
      );

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
    },
  );
}
