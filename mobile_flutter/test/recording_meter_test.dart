import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:record/record.dart';
import 'package:upsist_mobile/main.dart' show RewritePage, UpsistApi;
import 'package:upsist_mobile/recording_meter.dart';
import 'package:upsist_mobile/voice_pitch.dart';
import 'package:upsist_mobile/voice_practice.dart' show VoicePracticePage;

Uint8List _decodeUploadedWav(http.Request request) {
  final payload = jsonDecode(request.body) as Map<String, dynamic>;
  return base64Decode(payload['wav_base64'] as String);
}

void _expectValidWav16kMonoPcm16(
  Uint8List wav, {
  int? expectedPcmLength,
}) {
  expect(wav.length, greaterThanOrEqualTo(44));
  expect(ascii.decode(wav.sublist(0, 4)), 'RIFF');
  expect(ascii.decode(wav.sublist(8, 12)), 'WAVE');
  expect(ascii.decode(wav.sublist(12, 16)), 'fmt ');
  expect(ascii.decode(wav.sublist(36, 40)), 'data');
  final header = ByteData.sublistView(wav, 0, 44);
  expect(header.getUint16(20, Endian.little), 1);
  expect(header.getUint16(22, Endian.little), 1);
  expect(header.getUint32(24, Endian.little), 16000);
  expect(header.getUint32(28, Endian.little), 32000);
  expect(header.getUint16(32, Endian.little), 2);
  expect(header.getUint16(34, Endian.little), 16);
  expect(header.getUint32(4, Endian.little), wav.length - 8);
  expect(header.getUint32(40, Endian.little), wav.length - 44);
  if (expectedPcmLength != null) {
    expect(wav.length, 44 + expectedPcmLength);
  }
}

Uint8List _pcmSineFrame(int amplitude, {int frames = 1}) {
  final samples = RecordingLevelTracker.samplesPerFrame * frames;
  final out = Uint8List(samples * 2);
  final view = ByteData.sublistView(out);
  for (var i = 0; i < samples; i++) {
    final val = (math.sin(2 * math.pi * 220 * i / 16000) * amplitude)
        .round()
        .clamp(-32768, 32767);
    view.setInt16(i * 2, val, Endian.little);
  }
  return out;
}

class _StreamingFakeRecorder implements AudioRecorder {
  StreamController<Uint8List>? controller;
  StreamController<RecordState> stateController =
      StreamController<RecordState>.broadcast();
  RecordConfig? lastConfig;
  bool grantPermission = true;
  Object? startError;
  int startCount = 0;
  int cancelCount = 0;
  int stopCount = 0;
  int disposeCount = 0;
  int activeStateListeners = 0;
  int activePcmListeners = 0;

  @override
  Future<bool> hasPermission({bool request = true}) async => grantPermission;

  @override
  Stream<RecordState> onStateChanged() {
    late StreamController<RecordState> proxy;
    StreamSubscription<RecordState>? inner;
    proxy = StreamController<RecordState>(
      onListen: () {
        activeStateListeners++;
        inner = stateController.stream.listen(
          proxy.add,
          onError: proxy.addError,
          onDone: proxy.close,
        );
      },
      onCancel: () async {
        activeStateListeners--;
        await inner?.cancel();
      },
    );
    return proxy.stream;
  }

  @override
  Future<Stream<Uint8List>> startStream(RecordConfig config) async {
    startCount++;
    lastConfig = config;
    if (startError != null) throw startError!;
    await _closeStream();
    final nextController = StreamController<Uint8List>.broadcast(
      onListen: () => activePcmListeners++,
      onCancel: () => activePcmListeners--,
    );
    controller = nextController;
    if (!stateController.isClosed) {
      stateController.add(RecordState.record);
    }
    return nextController.stream;
  }

  Future<void> _closeStream() async {
    final c = controller;
    controller = null;
    if (c != null && !c.isClosed) {
      await c.close();
    }
  }

  @override
  Future<String?> stop() async {
    stopCount++;
    await _closeStream();
    if (!stateController.isClosed) {
      stateController.add(RecordState.stop);
    }
    return null;
  }

  @override
  Future<void> cancel() async {
    cancelCount++;
    await _closeStream();
    if (!stateController.isClosed) {
      stateController.add(RecordState.stop);
    }
  }

  @override
  Future<void> dispose() async {
    disposeCount++;
    await _closeStream();
    if (!stateController.isClosed) {
      await stateController.close();
    }
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('RecordingLevelTracker distinguishes momentary spikes from sustained states', () {
    final tracker = RecordingLevelTracker();
    expect(tracker.current, RecordingLevelTracker.initialState);

    // Single brief clipping frame should not immediately trigger clipping warning
    final afterOneClip = tracker.addPcmChunk(_pcmSineFrame(32700, frames: 1));
    expect(afterOneClip, isNotNull);
    expect(afterOneClip!.status, isNot(RecordingLevelStatus.clipping));

    // Sustained clipping (>= 5 frames) triggers clipping
    RecordingLevelState? state;
    for (var i = 0; i < 6; i++) {
      state = tracker.addPcmChunk(_pcmSineFrame(32700, frames: 1));
    }
    expect(state!.status, RecordingLevelStatus.clipping);

    // Sustained normal level clears clipping hysteresis and reports normal
    for (var i = 0; i < 12; i++) {
      state = tracker.addPcmChunk(_pcmSineFrame(4000, frames: 1));
    }
    expect(state!.status, RecordingLevelStatus.normal);
    expect(state.level, greaterThan(0.1));

    // Sustained silence (>= 15 frames) reports noInput
    for (var i = 0; i < 16; i++) {
      state = tracker.addPcmChunk(
        Uint8List(RecordingLevelTracker.bytesPerFrame),
      );
    }
    expect(state!.status, RecordingLevelStatus.noInput);

    // Sustained quiet speech (rms ~ 0.0038 -> amplitude ~ 175) reports tooQuiet
    tracker.reset();
    for (var i = 0; i < 19; i++) {
      state = tracker.addPcmChunk(_pcmSineFrame(175, frames: 1));
    }
    expect(state!.status, RecordingLevelStatus.tooQuiet);

    // Odd-byte chunk splitting preserves framing and resets cleanly
    tracker.reset();
    final frameBytes = _pcmSineFrame(5000, frames: 1);
    final half = tracker.addPcmChunk(frameBytes.sublist(0, 1501));
    expect(half, isNull);
    final complete = tracker.addPcmChunk(frameBytes.sublist(1501));
    expect(complete, isNotNull);
    expect(complete!.level, greaterThan(0.05));

    tracker.reset();
    expect(tracker.current, RecordingLevelTracker.initialState);
  });

  testWidgets('VoicePitchPage shows live level meter and cleans up on cancel/finish/dispose', (
    tester,
  ) async {
    addTearDown(SharedRecorderGate.resetForTesting);
    SharedRecorderGate.resetForTesting();
    FlutterSecureStorage.setMockInitialValues({});
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('com.upsist.mobile/pcm'),
          (_) async => null,
        );

    final recorder = _StreamingFakeRecorder();
    final client = MockClient((request) async {
      if (request.url.path == '/voice/transcribe') {
        return http.Response(
          jsonEncode({'text': '교수님 안녕하세요'}),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }
      throw StateError('Unexpected path: ${request.url.path}');
    });

    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    await tester.pumpWidget(
      MaterialApp(
        home: VoicePitchPage(
          url: 'https://test.run.app',
          client: client,
          recorder: recorder,
        ),
      ),
    );
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('voice-record-button')));
    await tester.pump();
    await tester.pump();
    expect(recorder.startCount, 1);
    expect(find.byKey(const Key('recording-level-bar')), findsOneWidget);
    expect(find.text('입력 음량 확인 중'), findsOneWidget);
    expect(find.textContaining('dB'), findsNothing);

    // Emit sustained silence -> noInput
    recorder.controller!.add(
      Uint8List(RecordingLevelTracker.bytesPerFrame * 16),
    );
    await tester.pump();
    await tester.pump();
    expect(
      find.text('마이크 입력이 감지되지 않아요. 마이크 연결과 권한을 확인해 주세요.'),
      findsOneWidget,
    );

    // Emit normal speech -> clears warning cleanly
    recorder.controller!.add(_pcmSineFrame(4500, frames: 8));
    await tester.pump();
    await tester.pump();
    expect(find.text('입력 음량이 감지되고 있어요.'), findsOneWidget);

    // Emit sustained clipping -> clipping warning
    recorder.controller!.add(_pcmSineFrame(32700, frames: 6));
    await tester.pump();
    await tester.pump();
    expect(
      find.text('입력이 너무 커요. 마이크와 거리를 조금 두어 주세요.'),
      findsOneWidget,
    );

    // Cancel recording resets state cleanly
    await tester.ensureVisible(find.text('녹음 취소'));
    await tester.tap(find.text('녹음 취소'));
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 20)));
    await tester.pumpAndSettle();
    expect(recorder.cancelCount, 1);
    expect(find.text('녹음을 취소했어요.'), findsOneWidget);
    expect(find.byType(LinearProgressIndicator), findsNothing);
    expect(find.byKey(const Key('recording-level-bar')), findsNothing);

    // Restarting starts fresh in checking state and transcribes cleanly on finish
    await tester.tap(find.byKey(const Key('voice-record-button')));
    await tester.pump();
    await tester.pump();
    expect(find.text('입력 음량 확인 중'), findsOneWidget);
    recorder.controller!.add(_pcmSineFrame(4500, frames: 12));
    await tester.pump();
    await tester.pump();
    expect(find.text('입력 음량이 감지되고 있어요.'), findsOneWidget);

    await tester.ensureVisible(find.text('녹음 완료'));
    await tester.tap(find.text('녹음 완료'));
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 20)),
    );
    await tester.pumpAndSettle();
    expect(recorder.stopCount, 1);
    expect(find.text('교수님 안녕하세요'), findsOneWidget);

    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
    expect(recorder.disposeCount, 1);
    expect(recorder.activePcmListeners, 0);
    expect(recorder.activeStateListeners, 0);
    expect(SharedRecorderGate.isBusy, isFalse);
    expect(SharedRecorderGate.isQuarantined, isFalse);
  });

  test('RecordingLevelTracker tracks bytes, maxRms, noData, paused, and short/quiet non-zero audio', () {
    final tracker = RecordingLevelTracker();
    expect(tracker.receivedBytes, 0);
    expect(tracker.hasNonZeroSample, isFalse);

    final noData = tracker.markNoDataTimeout();
    expect(noData.status, RecordingLevelStatus.noData);
    expect(noData.level, 0.0);

    final paused = tracker.markPaused();
    expect(paused.status, RecordingLevelStatus.paused);

    // Short valid speech (2 frames) surrounded by silence preserves hasNonZeroSample & maxRms
    tracker.reset();
    tracker.addPcmChunk(Uint8List(RecordingLevelTracker.bytesPerFrame * 6));
    tracker.addPcmChunk(_pcmSineFrame(3200, frames: 2));
    tracker.addPcmChunk(Uint8List(RecordingLevelTracker.bytesPerFrame * 6));
    expect(tracker.receivedBytes, RecordingLevelTracker.bytesPerFrame * 14);
    expect(tracker.hasNonZeroSample, isTrue);
    expect(tracker.maxRms, greaterThan(0.05));

    // Low-volume speech stays tooQuiet without artificial amplification and remains non-zero
    tracker.reset();
    RecordingLevelState? quietState;
    for (var i = 0; i < 19; i++) {
      quietState = tracker.addPcmChunk(_pcmSineFrame(175, frames: 1));
    }
    expect(quietState!.status, RecordingLevelStatus.tooQuiet);
    expect(tracker.hasNonZeroSample, isTrue);
    expect(tracker.maxRms, lessThan(0.008));

    tracker.reset();
    expect(tracker.receivedBytes, 0);
    expect(tracker.maxRms, 0.0);
    expect(tracker.hasNonZeroSample, isFalse);
  });

  testWidgets(
    'VoicePitchPage distinguishes no-data, all-zero, quiet, short-speech, pause, stream/start errors, and restart races',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );

      var transcribeCalls = 0;
      final recorder = _StreamingFakeRecorder();
      final client = MockClient((request) async {
        if (request.url.path == '/voice/transcribe') {
          transcribeCalls++;
          return http.Response(
            jsonEncode({'text': '안녕하세요'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        throw StateError('Unexpected path: ${request.url.path}');
      });

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: client,
            recorder: recorder,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1) Start with explicit AndroidAudioSource.mic and manageBluetooth=true (BT headset preserved)
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(recorder.lastConfig, isNotNull);
      expect(
        recorder.lastConfig!.androidConfig.audioSource,
        AndroidAudioSource.mic,
      );
      expect(recorder.lastConfig!.androidConfig.manageBluetooth, isTrue);

      // No chunks for 1.5s -> noData timeout guidance + safe diagnostic
      await tester.pump(const Duration(milliseconds: 1600));
      expect(
        find.text('마이크에서 오디오 데이터가 들어오지 않아요. 입력 장치·권한을 확인해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 stream_no_data'), findsOneWidget);
      expect(find.textContaining('dB'), findsNothing);

      // Finish with 0 bytes -> pcm_empty error, no server upload
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 0);
      expect(
        find.text('마이크에서 오디오 데이터가 수신되지 않았어요. 입력 장치와 권한을 확인해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 pcm_empty'), findsOneWidget);

      // 2) All-zero PCM (>= 1s) -> blocks empty-zero upload with all_zero_pcm
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      recorder.controller!.add(
        Uint8List(RecordingLevelTracker.bytesPerFrame * 16),
      );
      await tester.pump();
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 0);
      expect(
        find.text('녹음된 데이터가 모두 무음(0)이에요. 마이크 입력 장치와 음소거 상태를 확인해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 all_zero_pcm'), findsOneWidget);

      // 3) Low-volume non-zero speech (>= 1s) -> shows tooQuiet, still uploads to /voice/transcribe
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      for (var i = 0; i < 19; i++) {
        recorder.controller!.add(_pcmSineFrame(175, frames: 1));
      }
      await tester.pump();
      await tester.pump();
      expect(
        find.text('목소리가 계속 작게 들어가고 있어요. 마이크에 조금 더 가까이 말해 주세요.'),
        findsOneWidget,
      );
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 1);
      expect(find.text('안녕하세요'), findsOneWidget);

      // 4) Valid short utterance (200ms speech + 1s silence) -> still uploads
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      recorder.controller!.add(_pcmSineFrame(3500, frames: 2));
      recorder.controller!.add(
        Uint8List(RecordingLevelTracker.bytesPerFrame * 10),
      );
      await tester.pump();
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 2);

      // 5) Audio focus pause event -> shows paused state and recorder_paused_empty on finish
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      recorder.stateController.add(RecordState.pause);
      await tester.pump();
      await tester.pump();
      expect(
        find.text('오디오 포커스 전환으로 녹음이 일시 정지됐어요. 다시 녹음해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 recorder_paused'), findsOneWidget);
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 2);
      expect(find.textContaining('코드 recorder_paused_empty'), findsOneWidget);

      // 6) Stream platform error -> surfaces safe error code without leaking secret,
      //    cancels once, closes stream, cleans subscriptions, keeps gate healthy,
      //    and allows subsequent recording to succeed cleanly.
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      final errorStreamCtrl = recorder.controller!;
      final cancelCountBeforeError = recorder.cancelCount;
      errorStreamCtrl.addError(
        PlatformException(code: 'audio_dead', message: 'secret detail'),
      );
      await tester.pump();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(
        find.text('녹음 스트림 오류가 발생했어요. 마이크 연결을 확인한 뒤 다시 녹음해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 audio_dead'), findsOneWidget);
      expect(find.textContaining('secret detail'), findsNothing);
      expect(recorder.cancelCount, cancelCountBeforeError + 1);
      expect(errorStreamCtrl.isClosed, isTrue);
      expect(recorder.activePcmListeners, 0);
      expect(recorder.activeStateListeners, 0);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      expect(SharedRecorderGate.isBusy, isFalse);

      // Subsequent recording after stream error recovers and transcribes normally.
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      recorder.controller!.add(_pcmSineFrame(4500, frames: 12));
      await tester.pump();
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 3);
      expect(find.text('안녕하세요'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      expect(recorder.activePcmListeners, 0);
      expect(recorder.activeStateListeners, 0);

      // 7) Start platform error vs permission denial
      recorder.startError = PlatformException(code: 'init_failed');
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(
        find.text('녹음을 시작하지 못했어요. 마이크 연결과 권한을 확인해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 init_failed'), findsOneWidget);

      recorder.startError = null;
      recorder.grantPermission = false;
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('마이크 권한을 확인하고 허용해 주세요.'), findsOneWidget);
      expect(find.textContaining('코드 permission_denied'), findsOneWidget);

      // 8) Cancel -> restart -> dispose race safety (stale events must not leak or throw)
      recorder.grantPermission = true;
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      final firstController = recorder.controller!;
      await tester.ensureVisible(find.text('녹음 취소'));
      await tester.tap(find.text('녹음 취소'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      // Emit normal speech on new take so noData timer does not fire
      recorder.controller!.add(_pcmSineFrame(4500, frames: 12));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 1600));
      expect(find.text('입력 음량이 감지되고 있어요.'), findsOneWidget);
      expect(firstController.isClosed, isTrue);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(recorder.disposeCount, 1);
      expect(recorder.activePcmListeners, 0);
      expect(recorder.activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
    },
  );

  testWidgets(
    'VoicePitchPage preserves pause interruption history, blocks partial upload, handles pre-start pause, and serializes delayed start/stop cancel-restart',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );

      final opLog = <String>[];
      Completer<void>? startGate;
      Completer<void>? stopGate;
      final stateController = StreamController<RecordState>.broadcast(sync: true);
      final pcmControllers = <StreamController<Uint8List>>[];
      var activeStateListeners = 0;

      final recorder = _DelayedFakeRecorder(
        opLog: opLog,
        stateController: stateController,
        onStateListenChanged: (delta) => activeStateListeners += delta,
        getStartGate: () => startGate,
        getStopGate: () => stopGate,
        onNewPcmController: pcmControllers.add,
      );

      var transcribeCalls = 0;
      final client = MockClient((request) async {
        if (request.url.path == '/voice/transcribe') {
          transcribeCalls++;
          return http.Response(
            jsonEncode({'text': '정상 녹음입니다'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        throw StateError('Unexpected path: ${request.url.path}');
      });

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: client,
            recorder: recorder,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1) >= 1s PCM received -> system pause -> resume -> finish MUST NOT auto-upload partial recording
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      pcmControllers.last.add(_pcmSineFrame(4200, frames: 12)); // 1.2s speech
      await tester.pump();
      stateController.add(RecordState.pause);
      await tester.pump();
      expect(find.textContaining('코드 recorder_paused'), findsOneWidget);
      // System resumes later; pause history must remain sticky
      stateController.add(RecordState.record);
      await tester.pump();
      pcmControllers.last.add(_pcmSineFrame(4200, frames: 4));
      await tester.pump();
      expect(find.textContaining('코드 recorder_interrupted'), findsOneWidget);

      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 0);
      expect(
        find.text('녹음 중 오디오 포커스 전환으로 일부 구간이 누락됐을 수 있어요. 처음부터 다시 녹음해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 recorder_interrupted'), findsOneWidget);

      // 2) Pause arriving BEFORE startStream completes must not be overwritten with record
      startGate = Completer<void>();
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      stateController.add(RecordState.pause);
      startGate.complete();
      startGate = null;
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(
        find.text('오디오 포커스 전환으로 녹음이 일시 정지됐어요. 다시 녹음해 주세요.'),
        findsOneWidget,
      );
      expect(find.textContaining('코드 recorder_paused'), findsOneWidget);
      await tester.ensureVisible(find.text('녹음 취소'));
      await tester.tap(find.text('녹음 취소'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();

      // 3) Cancel request while startStream is delayed, then immediately restart:
      //    previous start must serialize with cancel before new start, and must NOT cancel new session's stateSub!
      opLog.clear();
      startGate = Completer<void>();
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(find.byKey(const Key('cancel-voice-request')), findsOneWidget);
      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pump();

      // Immediately start a new recording while old startStream is still pending
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      // Release old startGate -> old start finishes, then queued cancel runs, then new start runs
      final oldGate = startGate;
      startGate = null;
      oldGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 30)),
      );
      await tester.pump();
      await tester.pump();

      expect(opLog, ['start:begin', 'start:end', 'cancel', 'start:begin', 'start:end']);
      expect(activeStateListeners, 1);

      // 4) Cancel request while stop() is delayed, then restart:
      //    previous PCM/state subscriptions must be cleaned up and new session works cleanly
      opLog.clear();
      pcmControllers.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      stopGate = Completer<void>();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pump();

      // Immediately restart while previous stop is still pending
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      final oldStopGate = stopGate;
      stopGate = null;
      oldStopGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 30)),
      );
      await tester.pump();
      await tester.pump();

      expect(opLog, ['stop:begin', 'stop:end', 'start:begin', 'start:end']);
      expect(activeStateListeners, 1);
      // New session records cleanly and transcribes
      pcmControllers.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 1);
      expect(find.text('정상 녹음입니다'), findsOneWidget);
      expect(activeStateListeners, 0);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      await stateController.close();
    },
  );

  testWidgets(
    'VoicePitchPage bounds hanging start/stop, blocks new starts across re-entry until old cleanup settles, ignores prior pause before ownership, and unblocks dispose',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );

      final singleOps = <String>[];
      Completer<void>? singleStartGate;
      Completer<void>? singleStopGate;
      Completer<void>? singleCancelGate;
      Completer<void>? singleDisposeGate;
      final singleStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final singlePcmCtrls = <StreamController<Uint8List>>[];
      final singleRecorder = _DelayedFakeRecorder(
        opLog: singleOps,
        stateController: singleStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => singleStartGate,
        getStopGate: () => singleStopGate,
        getCancelGate: () => singleCancelGate,
        getDisposeGate: () => singleDisposeGate,
        onNewPcmController: singlePcmCtrls.add,
      );

      var transcribeCalls = 0;
      final client = MockClient((request) async {
        if (request.url.path == '/voice/transcribe') {
          transcribeCalls++;
          return http.Response(
            jsonEncode({'text': '복구된 녹음'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        throw StateError('Unexpected path: ${request.url.path}');
      });

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('single-hung'),
            url: 'https://test.run.app',
            client: client,
            recorder: singleRecorder,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1) Hanging startStream times out after 4s and surfaces start_timeout without blocking UI
      singleStartGate = Completer<void>();
      singleCancelGate = Completer<void>();
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(singleOps, ['start:begin']);
      await tester.pump(const Duration(seconds: 5));
      await tester.pump();
      expect(find.byType(LinearProgressIndicator), findsNothing);
      await tester.pumpAndSettle();
      expect(
        find.text(
          '녹음 시작 응답이 지연됐어요. 이전 녹음 장치 정리가 끝날 때까지 기다리거나, 계속되면 앱을 다시 실행해 주세요.',
        ),
        findsOneWidget,
      );
      expect(find.textContaining('코드 start_timeout'), findsOneWidget);
      expect(SharedRecorderGate.isBlocked, isTrue);

      // Attempting restart while old startStream is still pending MUST block without calling startStream
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      expect(find.textContaining('코드 recorder_cleanup_pending'), findsOneWidget);
      expect(singleOps, ['start:begin']);

      // Late completion of startStream starts cancel(); while cancel() is still pending,
      // new startStream MUST STILL be blocked!
      final lateStartGate = singleStartGate;
      singleStartGate = null;
      lateStartGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(singleOps, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isBlocked, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(find.textContaining('코드 recorder_cleanup_pending'), findsOneWidget);
      expect(singleOps, ['start:begin', 'start:end', 'cancel:begin']);

      // Once late cancel() actually finishes, cleanup settles and recording is allowed again
      final lateCancelGate = singleCancelGate;
      singleCancelGate = null;
      lateCancelGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(singleOps, ['start:begin', 'start:end', 'cancel:begin', 'cancel:end']);
      expect(SharedRecorderGate.isBlocked, isFalse);

      // 2) Cancel during delayed stop + stale pause from old session BEFORE new session acquires ownership
      singleOps.clear();
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      singlePcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      singleStopGate = Completer<void>();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pump();

      // Start new session while old stop is still pending, then emit stale pause from old session!
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      singleStateCtrl.add(RecordState.pause);
      await tester.pump();

      final releaseStop = singleStopGate;
      singleStopGate = null;
      releaseStop.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 30)),
      );
      await tester.pump();
      await tester.pump();

      // New session must NOT have recorded the stale pause from before it owned the recorder!
      expect(find.textContaining('코드 recorder_paused'), findsNothing);
      singlePcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 1);
      expect(find.text('복구된 녹음'), findsOneWidget);

      // 3) Hanging stop() times out cleanly, screen dispose is unblocked, and
      // re-entering VoicePitchPage with a NEW AudioRecorder STILL blocks until old stop + dispose settle!
      singleOps.clear();
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      singlePcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      singleStopGate = Completer<void>();
      singleDisposeGate = Completer<void>();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.pump();
      await tester.pump();
      await tester.pump(const Duration(seconds: 5));
      await tester.pump();
      await tester.pumpAndSettle();
      expect(find.textContaining('코드 stop_timeout'), findsOneWidget);
      expect(SharedRecorderGate.isBlocked, isTrue);

      // Screen exits cleanly even while old stop() is still hanging
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();

      // Re-enter VoicePitchPage with a brand-new AudioRecorder instance
      final freshOps = <String>[];
      final freshStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final freshPcmCtrls = <StreamController<Uint8List>>[];
      final freshRecorder = _DelayedFakeRecorder(
        opLog: freshOps,
        stateController: freshStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: freshPcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('reentered-after-hung'),
            url: 'https://test.run.app',
            client: client,
            recorder: freshRecorder,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Re-entered page MUST block startStream while old stop() is still pending
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      expect(find.textContaining('코드 recorder_cleanup_pending'), findsOneWidget);
      expect(freshOps, isEmpty);

      // Old stop() finishes late -> deferred dispose() begins, STILL in-flight -> MUST STILL block!
      final lateStop = singleStopGate;
      singleStopGate = null;
      lateStop.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(singleOps.last, 'dispose:begin');
      expect(SharedRecorderGate.isBlocked, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(find.textContaining('코드 recorder_cleanup_pending'), findsOneWidget);
      expect(freshOps, isEmpty);

      // Once old deferred dispose() actually finishes, re-entered page can record normally!
      final lateDispose = singleDisposeGate;
      singleDisposeGate = null;
      lateDispose.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(singleOps.last, 'dispose:end');
      expect(SharedRecorderGate.isBlocked, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(freshOps, ['start:begin', 'start:end']);
      freshPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 2);
      expect(find.text('복구된 녹음'), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(SharedRecorderGate.isBlocked, isFalse);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      await singleStateCtrl.close();
      await freshStateCtrl.close();
    },
  );

  // PCM-SERVER-01: speech_to_text removed from RewritePage; verify zero speech channel calls and PCM TOCTOU protection.
  testWidgets(
    'Delayed start + cancel-request + timeout runs cancel exactly once without early gate release, and blocks RewritePage PCM and practice TOCTOU',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );

      // 1) Delayed start + cancel-request BEFORE timeout + timeout + late completion:
      //    cancel must run EXACTLY ONCE and gate must stay blocked until that cancel finishes!
      final ops = <String>[];
      Completer<void>? startGate = Completer<void>();
      Completer<void>? cancelGate = Completer<void>();
      final stateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final recorder = _DelayedFakeRecorder(
        opLog: ops,
        stateController: stateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => startGate,
        getStopGate: () => null,
        getCancelGate: () => cancelGate,
        onNewPcmController: (_) {},
      );
      final client = MockClient((_) async => http.Response('{}', 200));

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('cancel-before-timeout'),
            url: 'https://test.run.app',
            client: client,
            recorder: recorder,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(ops, ['start:begin']);
      expect(find.byKey(const Key('cancel-voice-request')), findsOneWidget);

      // Cancel request BEFORE 4s timeout -> schedules single queued cancel
      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pump();

      // Advance past 4s timeout -> timeout reuses existing queued cancel (no duplicate!)
      await tester.pump(const Duration(seconds: 5));
      await tester.pump();
      expect(SharedRecorderGate.isBlocked, isTrue);

      // Late start completion -> enters the single queued cancel; gate MUST stay blocked while cancel runs
      final releaseStart = startGate;
      startGate = null;
      releaseStart.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(ops, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isBlocked, isTrue);

      // Complete cancel -> gate releases cleanly with ZERO duplicate cancel calls
      final releaseCancel = cancelGate;
      cancelGate = null;
      releaseCancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(ops, ['start:begin', 'start:end', 'cancel:begin', 'cancel:end']);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await stateCtrl.close();

      // 2) RewritePage single PCM path blocked while cleanup is pending,
      //    AND TOCTOU during hasPermission never invokes speech_to_text or startStream!
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      final rewriteOps = <String>[];
      Completer<void>? rewritePermGate;
      final rewriteStateCtrl =
          StreamController<RecordState>.broadcast(sync: true);
      final rewriteRecorder = _DelayedFakeRecorder(
        opLog: rewriteOps,
        stateController: rewriteStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getPermissionGate: () => rewritePermGate,
        onNewPcmController: (_) {},
      );
      final api = UpsistApi(client: client);

      await tester.pumpWidget(
        MaterialApp(
          home: RewritePage(api: api, recorder: rewriteRecorder),
        ),
      );
      await tester.pumpAndSettle();

      final micButton = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        micButton,
        150,
        scrollable: find.byType(Scrollable).first,
      );

      // 2a) Gate already blocked -> blocked before hasPermission/startStream
      SharedRecorderGate.markCleanupPending();
      await tester.tap(micButton);
      await tester.pumpAndSettle();
      expect(speechCalls, isEmpty);
      expect(rewriteOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      SharedRecorderGate.markCleanupSettled();

      // 2b) TOCTOU: recorder awaits hasPermission -> gate locks mid-await -> startStream MUST NOT run
      rewritePermGate = Completer<void>();
      await tester.tap(micButton);
      await tester.pump();
      await tester.pump();
      expect(find.text(SharedRecorderGate.blockedMessage), findsNothing);
      SharedRecorderGate.markCleanupPending();
      final releaseRewritePerm = rewritePermGate;
      rewritePermGate = null;
      releaseRewritePerm.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(speechCalls, isEmpty);
      expect(rewriteOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      SharedRecorderGate.markCleanupSettled();

      // 2c) Retry after TOCTOU rejection clears _startingRecording and records cleanly
      expect(SharedRecorderGate.isBusy, isFalse);
      await tester.ensureVisible(micButton);
      await tester.tap(micButton);
      await tester.pump();
      await tester.pump();
      expect(rewriteOps, ['start:begin', 'start:end']);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.byIcon(Icons.stop_rounded), findsOneWidget);
      expect(find.text(SharedRecorderGate.blockedMessage), findsNothing);
      await tester.ensureVisible(find.byKey(const Key('cancel-voice-input')));
      await tester.tap(find.byKey(const Key('cancel-voice-input')));
      await tester.pumpAndSettle();
      expect(rewriteOps, ['start:begin', 'start:end', 'cancel']);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(speechCalls, isEmpty);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rewriteStateCtrl.close();

      // 3) VoicePracticePage TOCTOU: gate locks while awaiting hasPermission -> startStream MUST NOT run
      final practiceOps = <String>[];
      Completer<void>? practicePermGate = Completer<void>();
      final practiceStateCtrl =
          StreamController<RecordState>.broadcast(sync: true);
      final practiceRecorder = _DelayedFakeRecorder(
        opLog: practiceOps,
        stateController: practiceStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getPermissionGate: () => practicePermGate,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: practiceRecorder,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      SharedRecorderGate.markCleanupPending();
      final releasePracticePerm = practicePermGate;
      practicePermGate = null;
      releasePracticePerm.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(practiceOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      SharedRecorderGate.markCleanupSettled();
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await practiceStateCtrl.close();
    },
  );

  // PCM-SERVER-01: Replaces delayed speech.cancel case with explicit PCM cancel-button lease test
  // and verifies zero speech_to_text calls plus stale _finishRecording safety.
  testWidgets(
    'RewritePage binds leases per resource/session across dispose races, cancel button, and stale transcribe finally',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );

      // 1) Delayed recorder.dispose on RewritePage.dispose() holds lease until dispose settles
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      final rec1Ops = <String>[];
      final rec1PcmCtrls = <StreamController<Uint8List>>[];
      final rec1StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? rec1DisposeGate = Completer<void>();
      final rec1 = _DelayedFakeRecorder(
        opLog: rec1Ops,
        stateController: rec1StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getDisposeGate: () => rec1DisposeGate,
        onNewPcmController: rec1PcmCtrls.add,
      );
      var api1Calls = 0;
      final api1 = UpsistApi(
        client: MockClient((_) async {
          api1Calls++;
          return http.Response(
            jsonEncode({'text': '테스트 문장'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api1, recorder: rec1)),
      );
      await tester.pumpAndSettle();

      final mic1 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic1,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic1);
      await tester.pump();
      await tester.pump();
      expect(rec1Ops, ['start:begin', 'start:end']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Dispose RewritePage while recorder.dispose is pending -> lease stays held
      await tester.pumpWidget(const SizedBox());
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec1Ops.last, 'dispose:begin');
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(SharedRecorderGate.tryAcquire(), isNull);

      // Complete recorder.dispose -> lease finally releases and reuse is allowed
      final releaseRec1Dispose = rec1DisposeGate;
      rec1DisposeGate = null;
      releaseRec1Dispose.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec1Ops.last, 'dispose:end');
      expect(SharedRecorderGate.isBusy, isFalse);
      await rec1StateCtrl.close();

      // 2) Cancel button during active PCM recording holds lease across delayed recorder.cancel,
      //    preserves existing text, and never uploads to /voice/transcribe.
      api1Calls = 0;
      final rec2Ops = <String>[];
      final rec2PcmCtrls = <StreamController<Uint8List>>[];
      final rec2StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? rec2CancelGate = Completer<void>();
      final rec2 = _DelayedFakeRecorder(
        opLog: rec2Ops,
        stateController: rec2StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => rec2CancelGate,
        onNewPcmController: rec2PcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api1, recorder: rec2)),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField).first, '기존 작성 문장');
      await tester.pumpAndSettle();

      final mic2 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic2,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic2);
      await tester.pump();
      await tester.pump();
      rec2PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isTrue);

      final cancelBtn2 = find.byKey(const Key('cancel-voice-input'));
      expect(cancelBtn2, findsOneWidget);
      await tester.ensureVisible(cancelBtn2);
      await tester.tap(cancelBtn2);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec2Ops, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(SharedRecorderGate.tryAcquire(), isNull);

      final releaseRec2Cancel = rec2CancelGate;
      rec2CancelGate = null;
      releaseRec2Cancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(rec2Ops, ['start:begin', 'start:end', 'cancel:begin', 'cancel:end']);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(api1Calls, 0);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 작성 문장',
      );
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rec2StateCtrl.close();

      // 3) Stale _finishRecording finally MUST NOT release a newer session's lease or overwrite text!
      Completer<void>? transcribeGate1 = Completer<void>();
      var transcribeCount = 0;
      final api3 = UpsistApi(
        client: MockClient((request) async {
          transcribeCount++;
          if (transcribeCount == 1 && transcribeGate1 != null) {
            await transcribeGate1.future;
          }
          return http.Response(
            jsonEncode({'text': '응답 $transcribeCount'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );
      final rec3Ops = <String>[];
      final rec3PcmCtrls = <StreamController<Uint8List>>[];
      final rec3StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final rec3 = _DelayedFakeRecorder(
        opLog: rec3Ops,
        stateController: rec3StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: rec3PcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api3, recorder: rec3)),
      );
      await tester.pumpAndSettle();

      final mic3 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic3,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic3);
      await tester.pump();
      await tester.pump();
      rec3PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      // Stop session 1 -> recorder.stop() finishes and awaits delayed server /voice/transcribe
      await tester.tap(find.byIcon(Icons.stop_rounded));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(transcribeCount, 1);

      // Pause/resume resets _transcribing so user starts session 2 while session 1's server call is still pending
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
      await tester.pump();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pump();

      await tester.tap(mic3);
      await tester.pump();
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isTrue);

      // Old session 1 server response completes -> stale response/finally MUST NOT mutate text or release session 2's lease!
      final releaseTranscribe1 = transcribeGate1;
      transcribeGate1 = null;
      releaseTranscribe1.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(SharedRecorderGate.tryAcquire(), isNull);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        isEmpty,
      );

      // Finish session 2 cleanly -> lease releases and session 2 text applies
      rec3PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.tap(find.byIcon(Icons.stop_rounded));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCount, 2);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '응답 2',
      );
      expect(speechCalls, isEmpty);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rec3StateCtrl.close();

      // 4) Fallback stop pending -> deactivate/dispose -> stop completes while dispose is still pending:
      //    no duplicate cancel during stop, other screen (VoicePitchPage) stays blocked until all native cleanup settles!
      final rec4Ops = <String>[];
      final rec4PcmCtrls = <StreamController<Uint8List>>[];
      final rec4StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? rec4StopGate = Completer<void>();
      Completer<void>? rec4DisposeGate = Completer<void>();
      final rec4 = _DelayedFakeRecorder(
        opLog: rec4Ops,
        stateController: rec4StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => rec4StopGate,
        getDisposeGate: () => rec4DisposeGate,
        onNewPcmController: rec4PcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api1, recorder: rec4)),
      );
      await tester.pumpAndSettle();

      final mic4 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic4,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic4);
      await tester.pump();
      await tester.pump();
      rec4PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      // Begin stop (pending on rec4StopGate)
      await tester.tap(find.byIcon(Icons.stop_rounded));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec4Ops, ['start:begin', 'start:end', 'stop:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Deactivate while stop is pending -> MUST NOT issue duplicate cancel, and MUST stay blocked!
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
      await tester.pump();
      expect(rec4Ops, ['start:begin', 'start:end', 'stop:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Navigate away to VoicePitchPage (disposes RewritePage while stop is pending; dispose queues behind stop)
      final pitchOps = <String>[];
      final pitchPcmCtrls = <StreamController<Uint8List>>[];
      final pitchStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitchRec = _DelayedFakeRecorder(
        opLog: pitchOps,
        stateController: pitchStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitchPcmCtrls.add,
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('other-screen-during-stop-dispose'),
            url: 'https://test.run.app',
            client: MockClient(
              (_) async => http.Response(
                jsonEncode({'text': '정리 후 녹음'}),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              ),
            ),
            recorder: pitchRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // While stop is still pending, VoicePitchPage MUST be blocked
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      // Complete stop -> dispose is STILL pending -> VoicePitchPage MUST STILL be blocked!
      final releaseRec4Stop = rec4StopGate;
      rec4StopGate = null;
      releaseRec4Stop.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec4Ops, contains('stop:end'));
      expect(rec4Ops, contains('dispose:begin'));
      expect(rec4Ops, isNot(contains('cancel')));
      expect(SharedRecorderGate.isBlocked, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      // Complete dispose -> all native cleanup settled -> VoicePitchPage now starts cleanly!
      final releaseRec4Dispose = rec4DisposeGate;
      rec4DisposeGate = null;
      releaseRec4Dispose.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitchOps, ['start:begin', 'start:end']);
      pitchPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('정리 후 녹음'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rec4StateCtrl.close();
      await pitchStateCtrl.close();
    },
  );

  testWidgets(
    'VoicePracticePage keeps other screens blocked across delayed stop->dispose and cancel->dispose until dispose settles',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );

      final pitchClient = MockClient(
        (_) async => http.Response(
          jsonEncode({'text': '연습 정리 후 녹음'}),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      );

      // 1) Delayed stop -> dispose: stop completes while dispose is still pending -> VoicePitchPage stays blocked!
      final stopOps = <String>[];
      final stopPcmCtrls = <StreamController<Uint8List>>[];
      final stopStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? stopGate = Completer<void>();
      Completer<void>? stopDisposeGate = Completer<void>();
      final stopRec = _DelayedFakeRecorder(
        opLog: stopOps,
        stateController: stopStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => stopGate,
        getDisposeGate: () => stopDisposeGate,
        onNewPcmController: stopPcmCtrls.add,
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePracticePage(
            key: const ValueKey('practice-stop-dispose'),
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: stopRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      expect(stopOps, ['start:begin', 'start:end']);
      stopPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      await tester.tap(find.text('녹음 완료 및 분석'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(stopOps, ['start:begin', 'start:end', 'stop:begin']);

      // Navigate to VoicePitchPage (disposes VoicePracticePage while stop is pending)
      final pitch1Ops = <String>[];
      final pitch1PcmCtrls = <StreamController<Uint8List>>[];
      final pitch1StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitch1Rec = _DelayedFakeRecorder(
        opLog: pitch1Ops,
        stateController: pitch1StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitch1PcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-after-practice-stop'),
            url: 'https://test.run.app',
            client: pitchClient,
            recorder: pitch1Rec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Complete stop -> dispose is STILL pending -> VoicePitchPage MUST STILL be blocked!
      final releaseStop = stopGate;
      stopGate = null;
      releaseStop.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(stopOps, contains('stop:end'));
      expect(stopOps, contains('dispose:begin'));
      expect(SharedRecorderGate.isBlocked, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitch1Ops, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      // Complete dispose -> VoicePitchPage now starts and transcribes cleanly
      final releaseStopDispose = stopDisposeGate;
      stopDisposeGate = null;
      releaseStopDispose.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitch1Ops, ['start:begin', 'start:end']);
      pitch1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('연습 정리 후 녹음'), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await stopStateCtrl.close();
      await pitch1StateCtrl.close();

      // 2) Delayed cancel -> dispose: cancel completes while dispose is still pending -> VoicePitchPage stays blocked!
      final cancelOps = <String>[];
      final cancelStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? cancelGate = Completer<void>();
      Completer<void>? cancelDisposeGate = Completer<void>();
      final cancelRec = _DelayedFakeRecorder(
        opLog: cancelOps,
        stateController: cancelStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => cancelGate,
        getDisposeGate: () => cancelDisposeGate,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePracticePage(
            key: const ValueKey('practice-cancel-dispose'),
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: cancelRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      expect(cancelOps, ['start:begin', 'start:end']);

      await tester.tap(find.text('취소하고 녹음 버리기'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(cancelOps, ['start:begin', 'start:end', 'cancel:begin']);

      final pitch2Ops = <String>[];
      final pitch2PcmCtrls = <StreamController<Uint8List>>[];
      final pitch2StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitch2Rec = _DelayedFakeRecorder(
        opLog: pitch2Ops,
        stateController: pitch2StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitch2PcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-after-practice-cancel'),
            url: 'https://test.run.app',
            client: pitchClient,
            recorder: pitch2Rec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Complete cancel -> dispose is STILL pending -> VoicePitchPage MUST STILL be blocked!
      final releaseCancel = cancelGate;
      cancelGate = null;
      releaseCancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(cancelOps, contains('cancel:end'));
      expect(cancelOps, contains('dispose:begin'));
      expect(SharedRecorderGate.isBlocked, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitch2Ops, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      // Complete dispose -> VoicePitchPage now starts and transcribes cleanly
      final releaseCancelDispose = cancelDisposeGate;
      cancelDisposeGate = null;
      releaseCancelDispose.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitch2Ops, ['start:begin', 'start:end']);
      pitch2PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('연습 정리 후 녹음'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await cancelStateCtrl.close();
      await pitch2StateCtrl.close();
    },
  );

  testWidgets(
    'RewritePage clear-correction releases recorder lease only after native cancel/stop settles and allows subsequent recording',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      final api = UpsistApi(
        client: MockClient(
          (_) async => http.Response(
            jsonEncode({'text': '초기화 후 새 녹음'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          ),
        ),
      );

      // 1) Reset during active PCM recording: lease stays held until cancel completes, then allows new recording
      final rec1Ops = <String>[];
      final rec1PcmCtrls = <StreamController<Uint8List>>[];
      final rec1StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? rec1CancelGate = Completer<void>();
      final rec1 = _DelayedFakeRecorder(
        opLog: rec1Ops,
        stateController: rec1StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => rec1CancelGate,
        onNewPcmController: rec1PcmCtrls.add,
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api, recorder: rec1)),
      );
      await tester.pumpAndSettle();

      final mic1 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic1,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic1);
      await tester.pump();
      await tester.pump();
      expect(rec1Ops, ['start:begin', 'start:end']);
      expect(SharedRecorderGate.isBusy, isTrue);

      final clearBtn1 = find.byKey(const Key('clear-correction'));
      await tester.ensureVisible(clearBtn1);
      await tester.tap(clearBtn1);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec1Ops, ['start:begin', 'start:end', 'cancel:begin']);
      // Lease MUST NOT be released before native cancel finishes!
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(SharedRecorderGate.tryAcquire(), isNull);

      // Complete cancel -> lease releases cleanly -> new fallback recording succeeds
      final releaseRec1Cancel = rec1CancelGate;
      rec1CancelGate = null;
      releaseRec1Cancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec1Ops, ['start:begin', 'start:end', 'cancel:begin', 'cancel:end']);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(speechCalls, isEmpty);

      await tester.scrollUntilVisible(
        mic1,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic1);
      await tester.pump();
      await tester.pump();
      expect(rec1Ops.last, 'start:end');
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.tap(find.byIcon(Icons.stop_rounded));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rec1StateCtrl.close();

      // 2) Reset while fallback stop is pending: NO duplicate cancel, lease stays held until stop completes,
      //    then VoicePitchPage (other screen) can record cleanly!
      final rec2Ops = <String>[];
      final rec2PcmCtrls = <StreamController<Uint8List>>[];
      final rec2StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? rec2StopGate = Completer<void>();
      final rec2 = _DelayedFakeRecorder(
        opLog: rec2Ops,
        stateController: rec2StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => rec2StopGate,
        onNewPcmController: rec2PcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api, recorder: rec2)),
      );
      await tester.pumpAndSettle();

      final mic2 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic2,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic2);
      await tester.pump();
      await tester.pump();
      rec2PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      await tester.tap(find.byIcon(Icons.stop_rounded));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec2Ops, ['start:begin', 'start:end', 'stop:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      final clearBtn2 = find.byKey(const Key('clear-correction'));
      await tester.ensureVisible(clearBtn2);
      await tester.tap(clearBtn2);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      // MUST NOT schedule duplicate cancel while stop is pending, and lease MUST remain held
      expect(rec2Ops, ['start:begin', 'start:end', 'stop:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Complete stop -> lease releases cleanly -> VoicePitchPage starts cleanly
      final releaseRec2Stop = rec2StopGate;
      rec2StopGate = null;
      releaseRec2Stop.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec2Ops, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(SharedRecorderGate.isBusy, isFalse);

      final pitchOps = <String>[];
      final pitchPcmCtrls = <StreamController<Uint8List>>[];
      final pitchStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitchRec = _DelayedFakeRecorder(
        opLog: pitchOps,
        stateController: pitchStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitchPcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-after-clear-stop'),
            url: 'https://test.run.app',
            client: MockClient(
              (_) async => http.Response(
                jsonEncode({'text': '초기화 정리 후 타 화면 녹음'}),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              ),
            ),
            recorder: pitchRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitchOps, ['start:begin', 'start:end']);
      pitchPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('초기화 정리 후 타 화면 녹음'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rec2StateCtrl.close();
      await pitchStateCtrl.close();

      // 3) Reset while fallback startStream is pending -> late start completes -> cancel runs EXACTLY ONCE,
      //    other screen (VoicePitchPage) stays blocked until cancel finishes, then starts cleanly!
      final rec3Ops = <String>[];
      final rec3PcmCtrls = <StreamController<Uint8List>>[];
      final rec3StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? rec3StartGate = Completer<void>();
      Completer<void>? rec3CancelGate = Completer<void>();
      final rec3 = _DelayedFakeRecorder(
        opLog: rec3Ops,
        stateController: rec3StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => rec3StartGate,
        getStopGate: () => null,
        getCancelGate: () => rec3CancelGate,
        onNewPcmController: rec3PcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api, recorder: rec3)),
      );
      await tester.pumpAndSettle();

      final mic3 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic3,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic3);
      await tester.pump();
      await tester.pump();
      expect(rec3Ops, ['start:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Tap clear while startStream is still pending -> defers single cancel until start settles
      final clearBtn3 = find.byKey(const Key('clear-correction'));
      await tester.ensureVisible(clearBtn3);
      await tester.tap(clearBtn3);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec3Ops, ['start:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Late start completion -> runs cancel EXACTLY ONCE (pending on rec3CancelGate)
      final releaseRec3Start = rec3StartGate;
      rec3StartGate = null;
      releaseRec3Start.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec3Ops, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // While cancel is still pending, another screen (VoicePitchPage) MUST be blocked!
      final pitch3Ops = <String>[];
      final pitch3PcmCtrls = <StreamController<Uint8List>>[];
      final pitch3StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitch3Rec = _DelayedFakeRecorder(
        opLog: pitch3Ops,
        stateController: pitch3StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitch3PcmCtrls.add,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-after-clear-pending-start'),
            url: 'https://test.run.app',
            client: MockClient(
              (_) async => http.Response(
                jsonEncode({'text': '지연 시작 정리 후 녹음'}),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              ),
            ),
            recorder: pitch3Rec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitch3Ops, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      // Complete cancel -> exactly 1 cancel total (plus dispose from widget swap), gate clears, VoicePitchPage records cleanly
      final releaseRec3Cancel = rec3CancelGate;
      rec3CancelGate = null;
      releaseRec3Cancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec3Ops.where((e) => e.startsWith('cancel:begin')).length, 1);
      expect(rec3Ops, containsAllInOrder(['start:begin', 'start:end', 'cancel:begin', 'cancel:end']));
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitch3Ops, ['start:begin', 'start:end']);
      pitch3PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('지연 시작 정리 후 녹음'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rec3StateCtrl.close();
      await pitch3StateCtrl.close();

      // 4) Reset while fallback startStream is pending -> startStream FAILS with error ->
      //    cancel runs EXACTLY ONCE (no duplicate from catch), VoicePitchPage stays blocked until cancel settles!
      final rec4Ops = <String>[];
      final rec4StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? rec4StartGate = Completer<void>();
      Completer<void>? rec4CancelGate = Completer<void>();
      final rec4 = _DelayedFakeRecorder(
        opLog: rec4Ops,
        stateController: rec4StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => rec4StartGate,
        getStopGate: () => null,
        getCancelGate: () => rec4CancelGate,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api, recorder: rec4)),
      );
      await tester.pumpAndSettle();

      final mic4 = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        mic4,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.tap(mic4);
      await tester.pump();
      await tester.pump();
      expect(rec4Ops, ['start:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      final clearBtn4 = find.byKey(const Key('clear-correction'));
      await tester.ensureVisible(clearBtn4);
      await tester.tap(clearBtn4);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec4Ops, ['start:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Fail startStream with an exception -> single cancel starts (NO duplicate from catch)
      final failRec4Start = rec4StartGate;
      rec4StartGate = null;
      failRec4Start.completeError(StateError('native start failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec4Ops, ['start:begin', 'cancel:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Navigate to VoicePitchPage while cancel is still pending -> MUST be blocked
      final pitch4Ops = <String>[];
      final pitch4PcmCtrls = <StreamController<Uint8List>>[];
      final pitch4StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitch4Rec = _DelayedFakeRecorder(
        opLog: pitch4Ops,
        stateController: pitch4StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitch4PcmCtrls.add,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-after-clear-failed-start'),
            url: 'https://test.run.app',
            client: MockClient(
              (_) async => http.Response(
                jsonEncode({'text': '시작 예외 정리 후 녹음'}),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              ),
            ),
            recorder: pitch4Rec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitch4Ops, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      // Complete cancel -> cancel ran EXACTLY ONCE, gate clears, VoicePitchPage records cleanly
      final releaseRec4Cancel = rec4CancelGate;
      rec4CancelGate = null;
      releaseRec4Cancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec4Ops.where((e) => e == 'cancel:begin').length, 1);
      expect(
        rec4Ops,
        containsAllInOrder(['start:begin', 'cancel:begin', 'cancel:end']),
      );
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitch4Ops, ['start:begin', 'start:end']);
      pitch4PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('시작 예외 정리 후 녹음'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await rec4StateCtrl.close();
      await pitch4StateCtrl.close();
    },
  );

  // PCM-SERVER-01: Updated to remove legacy recognizerNotAvailable stub; asserts primary PCM path pauses cleanly.
  testWidgets(
    'RewritePage opening VoicePracticePage pauses active PCM recording and holds shared gate until cancel settles',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      final api = UpsistApi(
        client: MockClient((request) async {
          if (request.url.path == '/evaluate') {
            return http.Response(
              jsonEncode({
                'politeness': 10,
                'clarity': 10,
                'naturalness': 10,
                'context_fit': 10,
                'score': 40,
                'summary': '보완이 필요해요.',
                'strengths': ['의도가 전달돼요.'],
                'suggestions': ['더 정중하게 바꿔보세요.'],
              }),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          if (request.url.path == '/rewrite') {
            return http.Response(
              jsonEncode({
                'corrected': '교수님, 하루 연장 부탁드립니다.',
                'reason': '정중하게 정리했어요.',
              }),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response('{}', 404);
        }),
      );

      final recOps = <String>[];
      final recPcmCtrls = <StreamController<Uint8List>>[];
      final recStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? recCancelGate = Completer<void>();
      final rec = _DelayedFakeRecorder(
        opLog: recOps,
        stateController: recStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => recCancelGate,
        onNewPcmController: recPcmCtrls.add,
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(home: RewritePage(api: api, recorder: rec)),
      );
      await tester.pumpAndSettle();

      await tester.enterText(
        find.byType(TextField).first,
        '교수님 하루만 미뤄주세요',
      );
      await tester.pumpAndSettle();

      final scrollable = find
          .descendant(
            of: find.byType(CustomScrollView),
            matching: find.byType(Scrollable),
          )
          .first;
      final evalBtn = find.text('문장 교정 시작하기');
      await tester.scrollUntilVisible(evalBtn, 200, scrollable: scrollable);
      await tester.ensureVisible(evalBtn);
      await tester.pumpAndSettle();
      await tester.tap(evalBtn);
      await tester.pumpAndSettle();

      final practiceBtn = find.text('원문과 교정 문장 녹음 비교');
      expect(practiceBtn, findsOneWidget);

      final mic = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(mic, -200, scrollable: scrollable);
      await tester.ensureVisible(mic);
      await tester.pumpAndSettle();
      await tester.tap(mic);
      await tester.pump();
      await tester.pump();
      expect(recOps, ['start:begin', 'start:end']);
      expect(SharedRecorderGate.isBusy, isTrue);

      await tester.scrollUntilVisible(practiceBtn, 200, scrollable: scrollable);
      await tester.ensureVisible(practiceBtn);
      await tester.pumpAndSettle();
      expect(practiceBtn.hitTestable(), findsOneWidget);
      await tester.tap(practiceBtn);
      await tester.pumpAndSettle();

      // _openVoicePractice must have paused fallback recording before pushing VoicePracticePage.
      expect(recOps, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.byType(VoicePracticePage), findsOneWidget);

      // Pushed VoicePracticePage is blocked until fallback cancel completes.
      await tester.tap(find.text('원문 녹음'));
      await tester.pumpAndSettle();
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      final releaseCancel = recCancelGate;
      recCancelGate = null;
      releaseCancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recOps, ['start:begin', 'start:end', 'cancel:begin', 'cancel:end']);
      expect(SharedRecorderGate.isBusy, isFalse);

      // Explicitly unmount the prior MaterialApp/Navigator (including the pushed
      // VoicePracticePage route) so the follow-up screen starts with a fresh Navigator.
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(find.byType(VoicePracticePage), findsNothing);
      expect(SharedRecorderGate.isBusy, isFalse);

      final practiceOps = <String>[];
      final practiceStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final practiceRec = _DelayedFakeRecorder(
        opLog: practiceOps,
        stateController: practiceStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('practice-after-open-cleanup-app'),
          home: VoicePracticePage(
            key: const ValueKey('practice-after-open-cleanup'),
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: practiceRec,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('practice-after-open-cleanup')),
        findsOneWidget,
      );

      final recordOriginalBtn = find.text('원문 녹음');
      expect(recordOriginalBtn.hitTestable(), findsOneWidget);
      await tester.tap(recordOriginalBtn);
      await tester.pump();
      await tester.pump();
      expect(practiceOps, ['start:begin', 'start:end']);
      expect(SharedRecorderGate.isBusy, isTrue);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(speechCalls, isEmpty);
      await recStateCtrl.close();
      await practiceStateCtrl.close();
    },
  );

  // PCM-SERVER-01: Replaced obsolete pending speech_to_text listen cancellation test
  // with single-path PCM permission denial (zero unowned cancel), re-tap guard during start,
  // and pending-start cancellation without speech_to_text calls.
  testWidgets(
    'RewritePage PCM avoids unowned cancel on permission denial, ignores re-tap during start, and cancels pending start cleanly without speech_to_text',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      var transcribeCalls = 0;
      final api = UpsistApi(
        client: MockClient((_) async {
          transcribeCalls++;
          return http.Response(
            jsonEncode({'text': '사용되지 않음'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );

      Finder scrollableForRewrite() => find
          .descendant(
            of: find.byType(CustomScrollView),
            matching: find.byType(Scrollable),
          )
          .first;

      // 1) Permission denied -> surfaces guidance, calls ZERO native cancel/dispose until unmount
      final permOps = <String>[];
      final permStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final permRec = _DelayedFakeRecorder(
        opLog: permOps,
        stateController: permStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getPermissionResult: () => false,
        onNewPcmController: (_) {},
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-perm-denied'),
          home: RewritePage(api: api, recorder: permRec),
        ),
      );
      await tester.pumpAndSettle();

      final micPerm = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        micPerm,
        150,
        scrollable: scrollableForRewrite(),
      );
      await tester.tap(micPerm);
      await tester.pumpAndSettle();
      expect(permOps, isEmpty);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(find.text('마이크 권한을 허용해 주세요.'), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await permStateCtrl.close();

      // 2) Cancel during pending hasPermission() -> ZERO startStream and ZERO unowned cancel
      final gatePermOps = <String>[];
      final gatePermStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      Completer<void>? permGate = Completer<void>();
      final gatePermRec = _DelayedFakeRecorder(
        opLog: gatePermOps,
        stateController: gatePermStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getPermissionGate: () => permGate,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-cancel-during-perm'),
          home: RewritePage(api: api, recorder: gatePermRec),
        ),
      );
      await tester.pumpAndSettle();

      final micGatePerm = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        micGatePerm,
        150,
        scrollable: scrollableForRewrite(),
      );
      await tester.tap(micGatePerm);
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const Key('cancel-voice-input')), findsOneWidget);

      await tester.tap(find.byKey(const Key('cancel-voice-input')));
      await tester.pump();
      final releasePerm = permGate;
      permGate = null;
      releasePerm.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(gatePermOps, isEmpty);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(transcribeCalls, 0);
      expect(find.text(SharedRecorderGate.blockedMessage), findsNothing);

      // 2b) Cancel during pending hasPermission while gate locks -> stale response must NOT surface blockedMessage
      permGate = Completer<void>();
      await tester.ensureVisible(micGatePerm);
      await tester.tap(micGatePerm);
      await tester.pump();
      await tester.pump();
      await tester.ensureVisible(find.byKey(const Key('cancel-voice-input')));
      await tester.tap(find.byKey(const Key('cancel-voice-input')));
      await tester.pump();
      SharedRecorderGate.markCleanupPending();
      final staleBusyPerm = permGate;
      permGate = null;
      staleBusyPerm.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(gatePermOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsNothing);
      SharedRecorderGate.markCleanupSettled();

      // 2c) Cancel session 1 during pending hasPermission, start session 2 immediately,
      //     then late session 1 permission resolution must NOT block/cancel session 2 or overwrite text
      await tester.enterText(find.byType(TextField).first, '기존 문장 유지');
      await tester.pumpAndSettle();
      permGate = Completer<void>();
      await tester.scrollUntilVisible(
        micGatePerm,
        150,
        scrollable: scrollableForRewrite(),
      );
      await tester.tap(micGatePerm);
      await tester.pump();
      await tester.pump();
      await tester.ensureVisible(find.byKey(const Key('cancel-voice-input')));
      await tester.tap(find.byKey(const Key('cancel-voice-input')));
      await tester.pump();
      final staleSession1Perm = permGate;
      permGate = null;
      await tester.ensureVisible(micGatePerm);
      await tester.tap(micGatePerm);
      await tester.pump();
      await tester.pump();
      expect(gatePermOps, ['start:begin', 'start:end']);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.byIcon(Icons.stop_rounded), findsOneWidget);
      staleSession1Perm.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(gatePermOps, ['start:begin', 'start:end']);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.byIcon(Icons.stop_rounded), findsOneWidget);
      expect(find.text(SharedRecorderGate.blockedMessage), findsNothing);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 문장 유지',
      );
      await tester.ensureVisible(find.byKey(const Key('cancel-voice-input')));
      await tester.tap(find.byKey(const Key('cancel-voice-input')));
      await tester.pumpAndSettle();
      expect(gatePermOps, ['start:begin', 'start:end', 'cancel']);
      expect(SharedRecorderGate.isBusy, isFalse);

      // 2d) Dispose while hasPermission() is pending and gate becomes busy -> no crash, no extra ops
      permGate = Completer<void>();
      await tester.scrollUntilVisible(
        micGatePerm,
        150,
        scrollable: scrollableForRewrite(),
      );
      await tester.tap(micGatePerm);
      await tester.pump();
      await tester.pump();
      final disposedPerm = permGate;
      permGate = null;
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      SharedRecorderGate.markCleanupPending();
      disposedPerm.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);
      expect(gatePermOps, ['start:begin', 'start:end', 'cancel', 'dispose']);
      SharedRecorderGate.markCleanupSettled();
      await gatePermStateCtrl.close();

      // 3) Re-tap during pending startStream is ignored, and cancel-voice-input
      //    defers single cancel while preserving existing text (zero upload).
      final startOps = <String>[];
      final startStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? startGate = Completer<void>();
      Completer<void>? cancelGate = Completer<void>();
      final startRec = _DelayedFakeRecorder(
        opLog: startOps,
        stateController: startStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => startGate,
        getStopGate: () => null,
        getCancelGate: () => cancelGate,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-retap-and-cancel-start'),
          home: RewritePage(api: api, recorder: startRec),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField).first, '보존될 문장');
      await tester.pumpAndSettle();

      final micStart = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(
        micStart,
        150,
        scrollable: scrollableForRewrite(),
      );
      await tester.tap(micStart);
      await tester.pump();
      await tester.pump();
      expect(startOps, ['start:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      // Re-tap while _startingRecording is true -> disabled / ignored, NO duplicate start
      await tester.tap(micStart, warnIfMissed: false);
      await tester.pump();
      expect(startOps, ['start:begin']);

      // Tap cancel button during pending startStream -> queues single cancel after late start
      await tester.ensureVisible(find.byKey(const Key('cancel-voice-input')));
      await tester.tap(find.byKey(const Key('cancel-voice-input')));
      await tester.pump();

      final releaseStart = startGate;
      startGate = null;
      releaseStart.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(startOps, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      final releaseCancel = cancelGate;
      cancelGate = null;
      releaseCancel.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(startOps, ['start:begin', 'start:end', 'cancel:begin', 'cancel:end']);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(find.byIcon(Icons.stop_rounded), findsNothing);
      expect(find.text(SharedRecorderGate.blockedMessage), findsNothing);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '보존될 문장',
      );
      expect(transcribeCalls, 0);
      expect(speechCalls, isEmpty);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await startStateCtrl.close();
    },
  );

  testWidgets(
    'VoicePracticePage avoids unowned cancel on permission denial and serializes pending startStream before dispose',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );

      // 1) Permission denial must NOT issue unowned recorder.cancel()
      final denyOps = <String>[];
      final denyStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final denyRec = _DelayedFakeRecorder(
        opLog: denyOps,
        stateController: denyStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getPermissionResult: () => false,
        onNewPcmController: (_) {},
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePracticePage(
            key: const ValueKey('practice-permission-denied'),
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: denyRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pumpAndSettle();
      expect(denyOps, isEmpty);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(find.text('녹음을 시작하지 못했습니다. 마이크 권한을 확인해 주세요.'), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(denyOps, ['dispose']);
      await denyStateCtrl.close();

      // 2) Pending startStream -> dispose() -> late startStream succeeds:
      //    dispose waits behind startStream (no concurrent cancel) and holds gate until dispose settles
      final startSuccessOps = <String>[];
      final startSuccessStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      Completer<void>? startGate2 = Completer<void>();
      Completer<void>? disposeGate2 = Completer<void>();
      final startSuccessRec = _DelayedFakeRecorder(
        opLog: startSuccessOps,
        stateController: startSuccessStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => startGate2,
        getStopGate: () => null,
        getDisposeGate: () => disposeGate2,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePracticePage(
            key: const ValueKey('practice-pending-start-success-dispose'),
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: startSuccessRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      expect(startSuccessOps, ['start:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      final pitchOps = <String>[];
      final pitchPcmCtrls = <StreamController<Uint8List>>[];
      final pitchStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final pitchRec = _DelayedFakeRecorder(
        opLog: pitchOps,
        stateController: pitchStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitchPcmCtrls.add,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-during-practice-pending-start'),
            url: 'https://test.run.app',
            client: MockClient(
              (_) async => http.Response(
                jsonEncode({'text': '연습 지연 시작 정리 후 녹음'}),
                200,
                headers: {'content-type': 'application/json; charset=utf-8'},
              ),
            ),
            recorder: pitchRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(startSuccessOps, ['start:begin']);
      expect(SharedRecorderGate.isBlocked, isTrue);

      final releaseStart2 = startGate2;
      startGate2 = null;
      releaseStart2.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(startSuccessOps, ['start:begin', 'start:end', 'dispose:begin']);
      expect(SharedRecorderGate.isBlocked, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      final releaseDispose2 = disposeGate2;
      disposeGate2 = null;
      releaseDispose2.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(startSuccessOps, [
        'start:begin',
        'start:end',
        'dispose:begin',
        'dispose:end',
      ]);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitchOps, ['start:begin', 'start:end']);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await startSuccessStateCtrl.close();
      await pitchStateCtrl.close();

      // 3) Pending startStream -> dispose() -> late startStream throws error:
      //    dispose runs without unowned/concurrent cancel and holds gate until dispose settles
      final startErrOps = <String>[];
      final startErrStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      Completer<void>? startGate3 = Completer<void>();
      Completer<void>? disposeGate3 = Completer<void>();
      final startErrRec = _DelayedFakeRecorder(
        opLog: startErrOps,
        stateController: startErrStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => startGate3,
        getStopGate: () => null,
        getDisposeGate: () => disposeGate3,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePracticePage(
            key: const ValueKey('practice-pending-start-error-dispose'),
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: startErrRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      expect(startErrOps, ['start:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(startErrOps, ['start:begin']);
      expect(SharedRecorderGate.isBlocked, isTrue);

      final failStart3 = startGate3;
      startGate3 = null;
      failStart3.completeError(StateError('native start failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(startErrOps, ['start:begin', 'dispose:begin']);
      expect(SharedRecorderGate.isBlocked, isTrue);

      final releaseDispose3 = disposeGate3;
      disposeGate3 = null;
      releaseDispose3.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(startErrOps, ['start:begin', 'dispose:begin', 'dispose:end']);
      expect(SharedRecorderGate.isBusy, isFalse);
      await startErrStateCtrl.close();
    },
  );

  testWidgets(
    'VoicePitchPage ignores pre-start cancel during permission check and serializes single cancel before Session 2',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );

      // 1) _cancelRequest during pending hasPermission() must NOT invoke unowned recorder.cancel()
      final permOps = <String>[];
      final permStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? permGate = Completer<void>();
      final permRec = _DelayedFakeRecorder(
        opLog: permOps,
        stateController: permStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getPermissionGate: () => permGate,
        onNewPcmController: (_) {},
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-cancel-during-permission'),
            url: 'https://test.run.app',
            client: MockClient((_) async => http.Response('{}', 200)),
            recorder: permRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pump();

      final releasePerm = permGate;
      permGate = null;
      releasePerm.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(permOps, isEmpty);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await permStateCtrl.close();

      // 2) Delayed startStream + _cancelRequest() + immediate Session 2 restart:
      //    exactly 1 cancel runs before Session 2 starts, and Session 2 stays active and transcribes cleanly
      final ops2 = <String>[];
      final pcm2Ctrls = <StreamController<Uint8List>>[];
      final state2Ctrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? startGate = Completer<void>();
      final rec2 = _DelayedFakeRecorder(
        opLog: ops2,
        stateController: state2Ctrl,
        onStateListenChanged: (_) {},
        getStartGate: () => startGate,
        getStopGate: () => null,
        onNewPcmController: pcm2Ctrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            key: const ValueKey('pitch-cancel-then-restart'),
            url: 'https://test.run.app',
            client: MockClient((request) async {
              if (request.url.path == '/voice/transcribe') {
                return http.Response(
                  jsonEncode({'text': '지연 취소 후 2차 녹음'}),
                  200,
                  headers: {'content-type': 'application/json; charset=utf-8'},
                );
              }
              throw StateError('Unexpected path: ${request.url.path}');
            }),
            recorder: rec2,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(ops2, ['start:begin']);

      await tester.tap(find.byKey(const Key('cancel-voice-request')));
      await tester.pump();

      // Immediately start Session 2 while Session 1's startStream is still pending
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();

      final releaseStart = startGate;
      startGate = null;
      releaseStart.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 30)),
      );
      await tester.pump();
      await tester.pump();

      expect(ops2, ['start:begin', 'start:end', 'cancel', 'start:begin', 'start:end']);

      pcm2Ctrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('지연 취소 후 2차 녹음'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await state2Ctrl.close();
    },
  );

  // PCM-SERVER-01: Replaced obsolete speech_to_text post-stop final result test with
  // single PCM stop->lease-release->transcribe sequencing, 640000B/20s limits, and stale response guards.
  testWidgets(
    'RewritePage PCM releases lease after native stop before /voice/transcribe, enforces 640000B/20s limits, and blocks stale responses',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      Completer<void>? stopGate;
      Completer<void>? transcribeGate;
      var nextTranscribeText = '정상 서버 전사 결과';
      var transcribeCount = 0;
      Uint8List? lastUploadedWav;
      final api = UpsistApi(
        client: MockClient((request) async {
          if (request.url.path == '/voice/transcribe') {
            transcribeCount++;
            lastUploadedWav = _decodeUploadedWav(request);
            final gate = transcribeGate;
            if (gate != null) await gate.future;
            return http.Response(
              jsonEncode({'text': nextTranscribeText}),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response('{}', 404);
        }),
      );

      final rec1PcmCtrls = <StreamController<Uint8List>>[];
      final rec1StateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final rec1Ops = <String>[];
      final rec1 = _DelayedFakeRecorder(
        opLog: rec1Ops,
        stateController: rec1StateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => stopGate,
        onNewPcmController: rec1PcmCtrls.add,
      );

      Finder scrollableForRewrite() => find
          .descendant(
            of: find.byType(CustomScrollView),
            matching: find.byType(Scrollable),
          )
          .first;

      Future<void> startRec() async {
        final mic = find.byTooltip('한국어 음성으로 입력');
        await tester.scrollUntilVisible(
          mic,
          150,
          scrollable: scrollableForRewrite(),
        );
        await tester.ensureVisible(mic);
        await tester.pumpAndSettle();
        await tester.tap(mic);
        await tester.pump();
        await tester.pump();
      }

      Future<void> tapStop() async {
        final stopBtn = find.byIcon(Icons.stop_rounded);
        expect(stopBtn, findsOneWidget);
        await tester.ensureVisible(stopBtn);
        await tester.pumpAndSettle();
        await tester.tap(stopBtn);
        await tester.pump();
      }

      String messageText() =>
          tester
              .widget<TextField>(find.byType(TextField).first)
              .controller!
              .text;

      // 1) Lease held during pending stop(), released IMMEDIATELY when stop() completes BEFORE server wait!
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-seq-1'),
          home: RewritePage(api: api, recorder: rec1),
        ),
      );
      await tester.pumpAndSettle();

      await startRec();
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isTrue);

      Completer<void>? stopGate1 = Completer<void>();
      stopGate = stopGate1;
      Completer<void>? transcribeGate1 = Completer<void>();
      transcribeGate = transcribeGate1;

      await tapStop();
      expect(rec1Ops, contains('stop:begin'));
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(transcribeCount, 0);

      stopGate = null;
      final releaseStop1 = stopGate1;
      stopGate1 = null;
      releaseStop1.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(rec1Ops, containsAllInOrder(['stop:begin', 'stop:end']));
      expect(transcribeCount, 1);
      // Rule 4: Lease MUST already be released while waiting on /voice/transcribe!
      expect(SharedRecorderGate.isBusy, isFalse);

      transcribeGate = null;
      final releaseTranscribe1 = transcribeGate1;
      transcribeGate1 = null;
      releaseTranscribe1.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(messageText(), '정상 서버 전사 결과');

      // 2a) 640000B max byte limit triggers deferred single auto-stop and capped upload once,
      //     ignoring duplicate synchronous huge chunks without sync:true stop->close re-entrancy.
      final clearBtn = find.byKey(const Key('clear-correction'));
      await tester.ensureVisible(clearBtn);
      await tester.tap(clearBtn);
      await tester.pumpAndSettle();
      rec1Ops.clear();
      nextTranscribeText = '최대 바이트 자동 종료';

      await startRec();
      final hugeChunk = Uint8List(700000);
      for (var i = 0; i < hugeChunk.length; i += 2) {
        hugeChunk[i] = 0x10;
        hugeChunk[i + 1] = 0x04;
      }
      rec1PcmCtrls.last.add(hugeChunk);
      rec1PcmCtrls.last.add(hugeChunk);
      await tester.pump();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(rec1Ops.where((e) => e == 'stop:begin').length, 1);
      expect(rec1Ops.where((e) => e == 'stop:end').length, 1);
      expect(transcribeCount, 2);
      _expectValidWav16kMonoPcm16(
        lastUploadedWav!,
        expectedPcmLength: 640000,
      );
      expect(lastUploadedWav!.sublist(44, 46), [0x10, 0x04]);
      expect(
        lastUploadedWav!.sublist(lastUploadedWav!.length - 2),
        [0x10, 0x04],
      );
      expect(messageText(), '최대 바이트 자동 종료');

      // 2b) 20s max duration timer triggers deferred single auto-stop and single upload
      await tester.ensureVisible(clearBtn);
      await tester.tap(clearBtn);
      await tester.pumpAndSettle();
      rec1Ops.clear();
      nextTranscribeText = '20초 자동 종료';

      await startRec();
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump(const Duration(seconds: 20));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(rec1Ops.where((e) => e == 'stop:begin').length, 1);
      expect(rec1Ops.where((e) => e == 'stop:end').length, 1);
      expect(transcribeCount, 3);
      expect(messageText(), '20초 자동 종료');

      // 2c) Scheduled auto-finish invalidated when paused/cancelled before deferred timer runs,
      //     causing zero stop/upload and zero leakage into the next session.
      await tester.ensureVisible(clearBtn);
      await tester.tap(clearBtn);
      await tester.pumpAndSettle();
      rec1Ops.clear();

      await startRec();
      rec1PcmCtrls.last.add(hugeChunk);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
      await tester.pump();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(rec1Ops.where((e) => e == 'stop:begin').length, 0);
      expect(rec1Ops, ['start:begin', 'start:end', 'cancel']);
      expect(transcribeCount, 3);
      expect(SharedRecorderGate.isBusy, isFalse);

      // Fresh session completes cleanly without being aborted by any stale auto-finish timer.
      nextTranscribeText = '취소 후 정상 재녹음';
      await startRec();
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStop();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCount, 4);
      expect(messageText(), '취소 후 정상 재녹음');

      // 2d) User completion racing before deferred hugeChunk timer produces single stop and single upload.
      await tester.ensureVisible(clearBtn);
      await tester.tap(clearBtn);
      await tester.pumpAndSettle();
      rec1Ops.clear();
      nextTranscribeText = '경합 단일 종료';

      await startRec();
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      final stopIconRace = find.byIcon(Icons.stop_rounded);
      await tester.ensureVisible(stopIconRace);
      await tester.pumpAndSettle();
      rec1PcmCtrls.last.add(hugeChunk);
      await tester.tap(stopIconRace);
      await tester.pump();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(rec1Ops.where((e) => e == 'stop:begin').length, 1);
      expect(rec1Ops.where((e) => e == 'stop:end').length, 1);
      expect(transcribeCount, 5);
      expect(messageText(), '경합 단일 종료');

      // 3a) Stale server response after clear-correction is blocked
      await tester.ensureVisible(clearBtn);
      await tester.tap(clearBtn);
      await tester.pumpAndSettle();

      Completer<void>? staleClearGate = Completer<void>();
      transcribeGate = staleClearGate;
      nextTranscribeText = '지연 초기화 응답';
      await startRec();
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStop();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();

      await tester.ensureVisible(clearBtn);
      await tester.tap(clearBtn);
      await tester.pump();
      transcribeGate = null;
      staleClearGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(messageText(), isEmpty);

      // 3b) Stale server response after manual text edit (revision change) is blocked
      Completer<void>? staleEditGate = Completer<void>();
      transcribeGate = staleEditGate;
      nextTranscribeText = '편집 후 지연 응답';
      await startRec();
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStop();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();

      await tester.enterText(find.byType(TextField).first, '사용자가 직접 수정함');
      await tester.pump();
      transcribeGate = null;
      staleEditGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(messageText(), '사용자가 직접 수정함');

      // 3c) Stale server response arriving after dispose is ignored cleanly without error or leak
      await tester.ensureVisible(clearBtn);
      await tester.tap(clearBtn);
      await tester.pumpAndSettle();
      Completer<void>? staleDisposeGate = Completer<void>();
      transcribeGate = staleDisposeGate;
      nextTranscribeText = '종료 후 지연 응답';
      await startRec();
      rec1PcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStop();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      transcribeGate = null;
      staleDisposeGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();

      expect(speechCalls, isEmpty);
      expect(SharedRecorderGate.isBusy, isFalse);
      await rec1StateCtrl.close();
    },
  );

  test(
    'NativeAudioLifecycle quarantines shared gate on stop/cancel/dispose failure, prevents duplicate cleanup and late-callback release, and reuses cleanly on success',
    () async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();

      // 1) stop failure quarantines gate and blocks duplicate cleanup/release/bypass
      var stopCancelCount = 0;
      var stopDisposeCount = 0;
      final stopLifecycle = NativeAudioLifecycle(
        onCancel: () async => stopCancelCount++,
        onDispose: () async => stopDisposeCount++,
      );
      expect(await stopLifecycle.start(() async => 'ok'), 'ok');
      await expectLater(
        stopLifecycle.stop(
          () => Future<void>.error(StateError('native stop failed')),
        ),
        throwsA(isA<StateError>()),
      );
      expect(stopLifecycle.isQuarantined, isTrue);
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBlocked, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(SharedRecorderGate.tryAcquire(), isNull);

      await stopLifecycle.cancel();
      await stopLifecycle.dispose();
      stopLifecycle.releaseIfIdle();
      expect(stopCancelCount, 0);
      expect(stopDisposeCount, 0);
      expect(SharedRecorderGate.isQuarantined, isTrue);

      var secondStartedAfterStop = false;
      final afterStopLifecycle = NativeAudioLifecycle(onCancel: () async {});
      expect(
        await afterStopLifecycle.start(() async {
          secondStartedAfterStop = true;
          return true;
        }),
        isNull,
      );
      expect(secondStartedAfterStop, isFalse);

      // 2) cancel failure quarantines gate without throwing or duplicating cancel
      SharedRecorderGate.resetForTesting();
      var cancelFailureCalls = 0;
      var cancelDisposeCalls = 0;
      final cancelLifecycle = NativeAudioLifecycle(
        onCancel: () async {
          cancelFailureCalls++;
          throw StateError('native cancel failed');
        },
        onDispose: () async => cancelDisposeCalls++,
      );
      expect(await cancelLifecycle.start(() async => 'ok'), 'ok');
      await cancelLifecycle.cancel();
      expect(cancelLifecycle.isQuarantined, isTrue);
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBlocked, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);

      await cancelLifecycle.cancel();
      await cancelLifecycle.dispose();
      cancelLifecycle.releaseIfIdle();
      expect(cancelFailureCalls, 1);
      expect(cancelDisposeCalls, 0);
      expect(SharedRecorderGate.isQuarantined, isTrue);

      var secondStartedAfterCancel = false;
      final afterCancelLifecycle = NativeAudioLifecycle(onCancel: () async {});
      expect(
        await afterCancelLifecycle.start(() async {
          secondStartedAfterCancel = true;
          return true;
        }),
        isNull,
      );
      expect(secondStartedAfterCancel, isFalse);

      // 3) active dispose failure quarantines gate without throwing or duplicating dispose
      SharedRecorderGate.resetForTesting();
      var disposeCancelCalls = 0;
      var disposeFailureCalls = 0;
      final disposeLifecycle = NativeAudioLifecycle(
        onCancel: () async => disposeCancelCalls++,
        onDispose: () async {
          disposeFailureCalls++;
          throw StateError('native dispose failed');
        },
      );
      expect(await disposeLifecycle.start(() async => 'ok'), 'ok');
      await disposeLifecycle.dispose();
      expect(disposeLifecycle.isQuarantined, isTrue);
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBlocked, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);

      await disposeLifecycle.dispose();
      await disposeLifecycle.cancel();
      disposeLifecycle.releaseIfIdle();
      expect(disposeFailureCalls, 1);
      expect(disposeCancelCalls, 0);
      expect(SharedRecorderGate.isQuarantined, isTrue);

      var secondStartedAfterDispose = false;
      final afterDisposeLifecycle = NativeAudioLifecycle(onCancel: () async {});
      expect(
        await afterDisposeLifecycle.start(() async {
          secondStartedAfterDispose = true;
          return true;
        }),
        isNull,
      );
      expect(secondStartedAfterDispose, isFalse);

      // 4) Normal success on stop/cancel/dispose releases cleanly and allows reuse
      SharedRecorderGate.resetForTesting();
      final healthy1 = NativeAudioLifecycle(
        onCancel: () async {},
        onDispose: () async {},
      );
      expect(await healthy1.start(() async => 1), 1);
      await healthy1.stop(() async {});
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);

      final healthy2 = NativeAudioLifecycle(
        onCancel: () async {},
        onDispose: () async {},
      );
      expect(await healthy2.start(() async => 2), 2);
      await healthy2.cancel();
      await healthy2.dispose();
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
    },
  );

  // PCM-SERVER-01: Replaced Scenario A speech stop() quarantine with RewritePage PCM stop() quarantine
  // (verifies zero /voice/transcribe upload and shared quarantine across screens).
  testWidgets(
    'Termination exceptions on stop/cancel/dispose quarantine shared input across screens, keep UI error state without unhandled errors, and survive unmount/late callbacks',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );

      // Scenario A: RewritePage PCM stop() fails -> quarantines gate, NEVER uploads to
      // /voice/transcribe, shows error, survives unmount, and blocks VoicePitchPage before native start.
      var transcribeCalls = 0;
      final api = UpsistApi(
        client: MockClient((request) async {
          if (request.url.path == '/voice/transcribe') {
            transcribeCalls++;
          }
          return http.Response('{}', 404);
        }),
      );
      final recAOps = <String>[];
      final recAPcmCtrls = <StreamController<Uint8List>>[];
      final recAStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? stopGateA = Completer<void>();
      final recA = _DelayedFakeRecorder(
        opLog: recAOps,
        stateController: recAStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => stopGateA,
        onNewPcmController: recAPcmCtrls.add,
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('quarantine-pcm-stop-app'),
          home: RewritePage(api: api, recorder: recA),
        ),
      );
      await tester.pumpAndSettle();

      final scrollable = find
          .descendant(
            of: find.byType(CustomScrollView),
            matching: find.byType(Scrollable),
          )
          .first;
      final mic = find.byTooltip('한국어 음성으로 입력');
      await tester.scrollUntilVisible(mic, 150, scrollable: scrollable);
      await tester.ensureVisible(mic);
      await tester.pumpAndSettle();
      await tester.tap(mic);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isTrue);
      recAPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      final stopIcon = find.byIcon(Icons.stop_rounded);
      await tester.ensureVisible(stopIcon);
      await tester.pumpAndSettle();
      await tester.tap(stopIcon);
      await tester.pump();
      final failStopA = stopGateA;
      stopGateA = null;
      failStopA.completeError(StateError('native pcm stop failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();

      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(transcribeCalls, 0);
      expect(find.byIcon(Icons.stop_rounded), findsNothing);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      final pitchAOps = <String>[];
      final pitchAStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final pitchARec = _DelayedFakeRecorder(
        opLog: pitchAOps,
        stateController: pitchAStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-blocked-by-pcm-stop'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: MockClient((_) async => http.Response('{}', 404)),
            recorder: pitchARec,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(recAOps, ['start:begin', 'start:end', 'stop:begin']);
      expect(SharedRecorderGate.isQuarantined, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchAOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await recAStateCtrl.close();
      await pitchAStateCtrl.close();
      SharedRecorderGate.resetForTesting();

      // Scenario B: VoicePracticePage cancel() fails -> quarantines gate, shows restart message,
      // avoids retry dispose on unmount, and blocks VoicePitchPage.
      final recBOps = <String>[];
      final recBStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? cancelGateB = Completer<void>();
      final recB = _DelayedFakeRecorder(
        opLog: recBOps,
        stateController: recBStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => cancelGateB,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('quarantine-practice-cancel-app'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: recB,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      expect(recBOps, ['start:begin', 'start:end']);

      await tester.tap(find.text('취소하고 녹음 버리기'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recBOps, ['start:begin', 'start:end', 'cancel:begin']);

      final failCancelB = cancelGateB;
      cancelGateB = null;
      failCancelB.completeError(StateError('native cancel failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      expect(find.text('녹음을 취소했습니다. 다시 녹음해 주세요.'), findsNothing);

      final pitchBOps = <String>[];
      final pitchBStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final pitchBRec = _DelayedFakeRecorder(
        opLog: pitchBOps,
        stateController: pitchBStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-blocked-by-practice-cancel'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: MockClient((_) async => http.Response('{}', 404)),
            recorder: pitchBRec,
          ),
        ),
      );
      await tester.pumpAndSettle();
      // Quarantined lifecycle must NOT retry cancel or dispose on unmount.
      expect(recBOps, ['start:begin', 'start:end', 'cancel:begin']);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchBOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await recBStateCtrl.close();
      await pitchBStateCtrl.close();
      SharedRecorderGate.resetForTesting();

      // Scenario C: VoicePracticePage dispose() fails while active -> quarantines gate after unmount
      // without unhandled async error and blocks VoicePitchPage.
      final recCOps = <String>[];
      final recCStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? disposeGateC = Completer<void>();
      final recC = _DelayedFakeRecorder(
        opLog: recCOps,
        stateController: recCStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getDisposeGate: () => disposeGateC,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('quarantine-practice-dispose-app'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: recC,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      expect(recCOps, ['start:begin', 'start:end']);

      final pitchCOps = <String>[];
      final pitchCStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final pitchCRec = _DelayedFakeRecorder(
        opLog: pitchCOps,
        stateController: pitchCStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-blocked-by-practice-dispose'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: MockClient((_) async => http.Response('{}', 404)),
            recorder: pitchCRec,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(recCOps, ['start:begin', 'start:end', 'dispose:begin']);

      final failDisposeC = disposeGateC;
      disposeGateC = null;
      failDisposeC.completeError(StateError('native dispose failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBlocked, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchCOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await recCStateCtrl.close();
      await pitchCStateCtrl.close();
      SharedRecorderGate.resetForTesting();

      // Scenario D: VoicePracticePage stop() fails -> quarantines gate, keeps error state,
      // avoids retry dispose on unmount, and blocks VoicePitchPage.
      final recDOps = <String>[];
      final recDPcmCtrls = <StreamController<Uint8List>>[];
      final recDStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? stopGateD = Completer<void>();
      final recD = _DelayedFakeRecorder(
        opLog: recDOps,
        stateController: recDStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => stopGateD,
        onNewPcmController: recDPcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('quarantine-practice-stop-app'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: recD,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('원문 녹음'));
      await tester.pump();
      await tester.pump();
      recDPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      await tester.tap(find.text('녹음 완료 및 분석'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recDOps, ['start:begin', 'start:end', 'stop:begin']);

      final failStopD = stopGateD;
      stopGateD = null;
      failStopD.completeError(StateError('native stop failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      final pitchDOps = <String>[];
      final pitchDStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final pitchDRec = _DelayedFakeRecorder(
        opLog: pitchDOps,
        stateController: pitchDStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-blocked-by-practice-stop'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: MockClient((_) async => http.Response('{}', 404)),
            recorder: pitchDRec,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(recDOps, ['start:begin', 'start:end', 'stop:begin']);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchDOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await recDStateCtrl.close();
      await pitchDStateCtrl.close();
    },
  );

  testWidgets(
    'VoicePitchPage termination exceptions on stop/cancel/dispose quarantine shared input across screens and survive unmount',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );

      // A) stop() throws during _finish() -> UI exits busy with blockedMessage,
      //    quarantines gate, avoids retry dispose on unmount, blocks VoicePracticePage.
      final stopOps = <String>[];
      final stopPcmCtrls = <StreamController<Uint8List>>[];
      final stopStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? stopGate = Completer<void>();
      final stopRec = _DelayedFakeRecorder(
        opLog: stopOps,
        stateController: stopStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => stopGate,
        onNewPcmController: stopPcmCtrls.add,
      );
      var transcribeCalls = 0;
      final pitchClient = MockClient((request) async {
        transcribeCalls++;
        return http.Response(jsonEncode({'text': 'unused'}), 200);
      });

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('vp-stop-fail-app'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: pitchClient,
            recorder: stopRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      stopPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();

      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(stopOps, ['start:begin', 'start:end', 'stop:begin']);

      final failStop = stopGate;
      stopGate = null;
      failStop.completeError(StateError('native stop failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(transcribeCalls, 0);
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.byType(LinearProgressIndicator), findsNothing);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      final otherOpsA = <String>[];
      final otherStateCtrlA = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final otherRecA = _DelayedFakeRecorder(
        opLog: otherOpsA,
        stateController: otherStateCtrlA,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('practice-blocked-by-vp-stop'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: otherRecA,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(stopOps, ['start:begin', 'start:end', 'stop:begin']);

      await tester.tap(find.text('원문 녹음'));
      await tester.pumpAndSettle();
      expect(otherOpsA, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await stopStateCtrl.close();
      await otherStateCtrlA.close();
      SharedRecorderGate.resetForTesting();

      // B) cancel() throws during _cancel() -> UI ends with blockedMessage (not canceled),
      //    quarantines gate, avoids retry dispose on unmount, blocks VoicePracticePage.
      final cancelOps = <String>[];
      final cancelStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      Completer<void>? cancelGate = Completer<void>();
      final cancelRec = _DelayedFakeRecorder(
        opLog: cancelOps,
        stateController: cancelStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => cancelGate,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('vp-cancel-fail-app'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: pitchClient,
            recorder: cancelRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();

      await tester.ensureVisible(find.text('녹음 취소'));
      await tester.tap(find.text('녹음 취소'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(cancelOps, ['start:begin', 'start:end', 'cancel:begin']);

      final failCancel = cancelGate;
      cancelGate = null;
      failCancel.completeError(StateError('native cancel failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      expect(find.text('녹음을 취소했어요.'), findsNothing);

      final otherOpsB = <String>[];
      final otherStateCtrlB = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final otherRecB = _DelayedFakeRecorder(
        opLog: otherOpsB,
        stateController: otherStateCtrlB,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('practice-blocked-by-vp-cancel'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: otherRecB,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(cancelOps, ['start:begin', 'start:end', 'cancel:begin']);

      await tester.tap(find.text('원문 녹음'));
      await tester.pumpAndSettle();
      expect(otherOpsB, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await cancelStateCtrl.close();
      await otherStateCtrlB.close();
      SharedRecorderGate.resetForTesting();

      // C) dispose() throws on active VoicePitchPage -> no unhandled async error,
      //    quarantines gate, blocks VoicePracticePage before native start.
      final disposeOps = <String>[];
      final disposeStateCtrl = StreamController<RecordState>.broadcast(
        sync: true,
      );
      Completer<void>? disposeGate = Completer<void>();
      final disposeRec = _DelayedFakeRecorder(
        opLog: disposeOps,
        stateController: disposeStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getDisposeGate: () => disposeGate,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('vp-dispose-fail-app'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: pitchClient,
            recorder: disposeRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();

      final otherOpsC = <String>[];
      final otherStateCtrlC = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final otherRecC = _DelayedFakeRecorder(
        opLog: otherOpsC,
        stateController: otherStateCtrlC,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('practice-blocked-by-vp-dispose'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: otherRecC,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(disposeOps, ['start:begin', 'start:end', 'dispose:begin']);

      final failDispose = disposeGate;
      disposeGate = null;
      failDispose.completeError(StateError('native dispose failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);

      await tester.tap(find.text('원문 녹음'));
      await tester.pumpAndSettle();
      expect(otherOpsC, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await disposeStateCtrl.close();
      await otherStateCtrlC.close();
    },
  );

  testWidgets(
    'VoicePitchPage start failure runs single cancel (reuses on success, quarantines on failure) and timeout preserves protection across late cancel failure',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );

      final client = MockClient((request) async {
        if (request.url.path == '/voice/transcribe') {
          return http.Response(
            jsonEncode({'text': '시작 실패 정리 후 녹음'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        throw StateError('Unexpected path: ${request.url.path}');
      });

      // A) startStream fails -> single cancel pending -> cancel succeeds -> normal reuse
      final opsA = <String>[];
      final pcmCtrlsA = <StreamController<Uint8List>>[];
      final stateCtrlA = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? startGateA = Completer<void>();
      Completer<void>? cancelGateA = Completer<void>();
      final recA = _DelayedFakeRecorder(
        opLog: opsA,
        stateController: stateCtrlA,
        onStateListenChanged: (_) {},
        getStartGate: () => startGateA,
        getStopGate: () => null,
        getCancelGate: () => cancelGateA,
        onNewPcmController: pcmCtrlsA.add,
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('vp-start-fail-reuse-app'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: client,
            recorder: recA,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(opsA, ['start:begin']);

      final failStartA = startGateA;
      startGateA = null;
      failStartA.completeError(StateError('start failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      // Single cancel started before releasing lease; UI stays busy until cancel settles.
      expect(opsA, ['start:begin', 'cancel:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      final releaseCancelA = cancelGateA;
      cancelGateA = null;
      releaseCancelA.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(opsA, ['start:begin', 'cancel:begin', 'cancel:end']);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);

      // Normal reuse after start failure + cancel success
      opsA.clear();
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(opsA, ['start:begin', 'start:end']);
      pcmCtrlsA.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('시작 실패 정리 후 녹음'), findsOneWidget);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await stateCtrlA.close();
      SharedRecorderGate.resetForTesting();

      // B) startStream fails -> cancel fails -> quarantines gate, shows blockedMessage,
      //    avoids retry dispose on unmount, blocks VoicePracticePage.
      final opsB = <String>[];
      final stateCtrlB = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? startGateB = Completer<void>();
      Completer<void>? cancelGateB = Completer<void>();
      final recB = _DelayedFakeRecorder(
        opLog: opsB,
        stateController: stateCtrlB,
        onStateListenChanged: (_) {},
        getStartGate: () => startGateB,
        getStopGate: () => null,
        getCancelGate: () => cancelGateB,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('vp-start-cancel-fail-app'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: client,
            recorder: recB,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();

      final failStartB = startGateB;
      startGateB = null;
      failStartB.completeError(StateError('start failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(opsB, ['start:begin', 'cancel:begin']);

      final failCancelB = cancelGateB;
      cancelGateB = null;
      failCancelB.completeError(StateError('cancel after start failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      final otherOpsB = <String>[];
      final otherStateCtrlB = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final otherRecB = _DelayedFakeRecorder(
        opLog: otherOpsB,
        stateController: otherStateCtrlB,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('practice-blocked-by-start-cancel-fail'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: otherRecB,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(opsB, ['start:begin', 'cancel:begin']);

      await tester.tap(find.text('원문 녹음'));
      await tester.pumpAndSettle();
      expect(otherOpsB, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await stateCtrlB.close();
      await otherStateCtrlB.close();
      SharedRecorderGate.resetForTesting();

      // C) Delayed startStream times out UI at 4s -> late start completion enters single cancel ->
      //    late cancel fails -> zero unhandled async errors, quarantine stays across unmount, blocks VoicePracticePage.
      final opsC = <String>[];
      final stateCtrlC = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? startGateC = Completer<void>();
      Completer<void>? cancelGateC = Completer<void>();
      final recC = _DelayedFakeRecorder(
        opLog: opsC,
        stateController: stateCtrlC,
        onStateListenChanged: (_) {},
        getStartGate: () => startGateC,
        getStopGate: () => null,
        getCancelGate: () => cancelGateC,
        onNewPcmController: (_) {},
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('vp-timeout-late-cancel-fail-app'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: client,
            recorder: recC,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(opsC, ['start:begin']);

      await tester.pump(const Duration(seconds: 5));
      await tester.pump();
      await tester.pumpAndSettle();
      expect(find.byType(LinearProgressIndicator), findsNothing);
      expect(find.textContaining('코드 start_timeout'), findsOneWidget);
      expect(SharedRecorderGate.isBlocked, isTrue);

      final releaseLateStartC = startGateC;
      startGateC = null;
      releaseLateStartC.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(opsC, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isBlocked, isTrue);

      final failLateCancelC = cancelGateC;
      cancelGateC = null;
      failLateCancelC.completeError(StateError('late cancel failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBlocked, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);

      final otherOpsC = <String>[];
      final otherStateCtrlC = StreamController<RecordState>.broadcast(
        sync: true,
      );
      final otherRecC = _DelayedFakeRecorder(
        opLog: otherOpsC,
        stateController: otherStateCtrlC,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('practice-blocked-by-timeout-late-cancel-fail'),
          home: VoicePracticePage(
            url: 'https://test.run.app',
            original: '안녕하세요 테스트 문장입니다',
            corrected: '안녕하세요 교정 문장입니다',
            recorder: otherRecC,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(opsC, ['start:begin', 'start:end', 'cancel:begin']);
      expect(SharedRecorderGate.isQuarantined, isTrue);

      await tester.tap(find.text('원문 녹음'));
      await tester.pumpAndSettle();
      expect(otherOpsC, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await stateCtrlC.close();
      await otherStateCtrlC.close();
    },
  );

  // PCM-SERVER-01: Replaced obsolete speech_to_text cancelOnError and AUDIO-TERM-02 tests
  // (speech_to_text path completely removed) with PCM zero/short/stream-error upload blocking,
  // low-volume non-zero PCM pass-through, and stream-error cancel failure quarantine.
  testWidgets(
    'RewritePage PCM rejects empty, all-zero, short, and stream-error recordings without upload, allows low-volume non-zero PCM, and quarantines on stream-error cancel failure',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      var transcribeCalls = 0;
      final api = UpsistApi(
        client: MockClient((request) async {
          if (request.url.path == '/voice/transcribe') {
            transcribeCalls++;
            return http.Response(
              jsonEncode({'text': '작은 소리 전사 성공'}),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response('{}', 404);
        }),
      );
      final pitchClient = MockClient((request) async {
        if (request.url.path == '/voice/transcribe') {
          return http.Response(
            jsonEncode({'text': '오류 취소 후 타 화면 녹음'}),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          );
        }
        return http.Response('{}', 404);
      });

      Finder scrollableForRewrite() => find
          .descendant(
            of: find.byType(CustomScrollView),
            matching: find.byType(Scrollable),
          )
          .first;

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

      Future<void> tapMic() async {
        final mic = find.byTooltip('한국어 음성으로 입력');
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        for (var i = 0; i < 10; i++) {
          if (mic.evaluate().isNotEmpty) {
            final rect = tester.getRect(mic);
            if (rect.top >= scrollRect.top &&
                rect.bottom <= scrollRect.bottom) {
              break;
            }
          }
          await dragOuterScroll(dy: 180);
        }
        await tester.ensureVisible(mic);
        await tester.pumpAndSettle();
        await tester.tap(mic);
        await tester.pump();
        await tester.pump();
      }

      Future<void> expectRewriteErrorVisible(String text) async {
        final errorFinder = find.text(text);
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

      Future<void> tapStop() async {
        final stopBtn = find.byIcon(Icons.stop_rounded);
        expect(stopBtn, findsOneWidget);
        await tester.ensureVisible(stopBtn);
        await tester.pumpAndSettle();
        await tester.tap(stopBtn);
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 20)),
        );
        await tester.pumpAndSettle();
      }

      // 1-4) Empty (0B), all-zero PCM, short PCM (<8000B), and low-volume non-zero PCM (amp 15)
      final recAOps = <String>[];
      final recAPcmCtrls = <StreamController<Uint8List>>[];
      final recAStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? recACancelGate;
      final recA = _DelayedFakeRecorder(
        opLog: recAOps,
        stateController: recAStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => recACancelGate,
        onNewPcmController: recAPcmCtrls.add,
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-audio-validation'),
          home: RewritePage(api: api, recorder: recA),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField).first, '기존 문장');
      await tester.pumpAndSettle();

      // 1) 0-byte recording -> zero uploads, error shown, input preserved
      await tapMic();
      await tapStop();
      expect(transcribeCalls, 0);
      await expectRewriteErrorVisible(
        '녹음된 소리가 없어요. 마이크를 확인하고 다시 말씀해 주세요.',
      );
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 문장',
      );
      expect(SharedRecorderGate.isBusy, isFalse);

      // 2) All-zero PCM -> zero uploads, error shown, input preserved
      await tapMic();
      recAPcmCtrls.last.add(Uint8List(32000));
      await tester.pump();
      await tapStop();
      expect(transcribeCalls, 0);
      await expectRewriteErrorVisible(
        '녹음된 소리가 없어요. 마이크를 확인하고 다시 말씀해 주세요.',
      );
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 문장',
      );
      expect(SharedRecorderGate.isBusy, isFalse);

      // 3) Short non-zero PCM (<8000B) -> zero uploads, short-speech error
      await tapMic();
      recAPcmCtrls.last.add(_pcmSineFrame(4200, frames: 2));
      await tester.pump();
      await tapStop();
      expect(transcribeCalls, 0);
      await expectRewriteErrorVisible('말소리가 너무 짧아요. 1초 이상 말씀해 주세요.');
      expect(SharedRecorderGate.isBusy, isFalse);

      // 4) Low-volume non-zero PCM (amplitude 15, >= 8000B) MUST STILL BE UPLOADED (do not block!)
      await tapMic();
      recAPcmCtrls.last.add(_pcmSineFrame(15, frames: 12));
      await tester.pump();
      await tapStop();
      expect(transcribeCalls, 1);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 문장 작은 소리 전사 성공',
      );
      expect(SharedRecorderGate.isBusy, isFalse);

      // 5A) Stream error -> single cancel, zero uploads, blocks VoicePitchPage while pending cancel, allows reuse
      recAOps.clear();
      recACancelGate = Completer<void>();
      await tapMic();
      recAPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      recAPcmCtrls.last.addError(StateError('stream read error'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();

      expect(recAOps.where((e) => e == 'cancel:begin').length, 1);
      expect(transcribeCalls, 1);
      expect(SharedRecorderGate.isBusy, isTrue);
      await expectRewriteErrorVisible('녹음 중 오류가 발생했어요. 다시 시도해 주세요.');

      final pitchAOps = <String>[];
      final pitchAPcm = <StreamController<Uint8List>>[];
      final pitchAState = StreamController<RecordState>.broadcast(sync: true);
      final pitchARec = _DelayedFakeRecorder(
        opLog: pitchAOps,
        stateController: pitchAState,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: pitchAPcm.add,
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-during-pcm-stream-cancel'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: pitchClient,
            recorder: pitchARec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchAOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      final releaseCancelA = recACancelGate;
      recACancelGate = null;
      releaseCancelA.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recAOps.where((e) => e == 'cancel:begin').length, 1);
      expect(SharedRecorderGate.isBusy, isFalse);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(pitchAOps, ['start:begin', 'start:end']);
      pitchAPcm.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tester.ensureVisible(find.text('녹음 완료'));
      await tester.tap(find.text('녹음 완료'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(find.text('오류 취소 후 타 화면 녹음'), findsOneWidget);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await recAStateCtrl.close();
      await pitchAState.close();
      SharedRecorderGate.resetForTesting();

      // 5B) Stream error where cancel() throws -> quarantines gate, shows blockedMessage,
      //     zero uploads, and blocks VoicePitchPage before native start.
      final recBOps = <String>[];
      final recBPcmCtrls = <StreamController<Uint8List>>[];
      final recBStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      Completer<void>? cancelGateB = Completer<void>();
      final recB = _DelayedFakeRecorder(
        opLog: recBOps,
        stateController: recBStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        getCancelGate: () => cancelGateB,
        onNewPcmController: recBPcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-stream-cancel-quarantine'),
          home: RewritePage(api: api, recorder: recB),
        ),
      );
      await tester.pumpAndSettle();

      await tapMic();
      recBPcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      recBPcmCtrls.last.addError(StateError('fatal stream error'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recBOps.where((e) => e == 'cancel:begin').length, 1);

      final failCancelB = cancelGateB;
      cancelGateB = null;
      failCancelB.completeError(StateError('native cancel failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();

      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(transcribeCalls, 1);
      await expectRewriteErrorVisible(SharedRecorderGate.blockedMessage);

      final pitchBOps = <String>[];
      final pitchBState = StreamController<RecordState>.broadcast(sync: true);
      final pitchBRec = _DelayedFakeRecorder(
        opLog: pitchBOps,
        stateController: pitchBState,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-blocked-by-stream-cancel-fail'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: pitchClient,
            recorder: pitchBRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchBOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      expect(speechCalls, isEmpty);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await recBStateCtrl.close();
      await pitchBState.close();
    },
  );

  // PCM-SERVER-01 재개: Verifies sticky RecordState.pause detection across start/capture/resume,
  // zero partial upload across user-stop / 20s-timer / 640000B-cap, single cleanup & error scroll exposure,
  // per-session RecordState subscription cleanup, and quarantine on cleanup failure.
  testWidgets(
    'RewritePage PCM preserves sticky RecordState.pause interruption across complete/resume/limits/pending-start, blocks partial upload, cleans state subscriptions per session, and quarantines on failed cleanup',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      const interruptedMessage =
          '녹음 중 오디오 포커스 전환으로 일부 구간이 누락됐을 수 있어요. 처음부터 다시 녹음해 주세요.';

      var transcribeCalls = 0;
      final api = UpsistApi(
        client: MockClient((request) async {
          if (request.url.path == '/voice/transcribe') {
            transcribeCalls++;
            return http.Response(
              jsonEncode({'text': '중단 후 정상 전사'}),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response('{}', 404);
        }),
      );

      Finder scrollableForRewrite() => find
          .descendant(
            of: find.byType(CustomScrollView),
            matching: find.byType(Scrollable),
          )
          .first;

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

      Future<void> tapMic() async {
        final mic = find.byTooltip('한국어 음성으로 입력');
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        for (var i = 0; i < 10; i++) {
          if (mic.evaluate().isNotEmpty) {
            final rect = tester.getRect(mic);
            if (rect.top >= scrollRect.top &&
                rect.bottom <= scrollRect.bottom) {
              break;
            }
          }
          await dragOuterScroll(dy: 180);
        }
        await tester.ensureVisible(mic);
        await tester.pumpAndSettle();
        await tester.tap(mic);
        await tester.pump();
        await tester.pump();
      }

      Future<void> tapStop() async {
        final stopBtn = find.byIcon(Icons.stop_rounded);
        expect(stopBtn, findsOneWidget);
        await tester.ensureVisible(stopBtn);
        await tester.pumpAndSettle();
        await tester.tap(stopBtn);
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 20)),
        );
        await tester.pumpAndSettle();
      }

      Future<void> expectRewriteErrorVisible(String text) async {
        final errorFinder = find.text(text);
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

      // A) Permission denied never attaches state listener or calls native cancel.
      var permStateListeners = 0;
      final permOps = <String>[];
      final permStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final permRec = _DelayedFakeRecorder(
        opLog: permOps,
        stateController: permStateCtrl,
        onStateListenChanged: (delta) => permStateListeners += delta,
        getStartGate: () => null,
        getStopGate: () => null,
        getPermissionResult: () => false,
        onNewPcmController: (_) {},
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pause-perm-denied'),
          home: RewritePage(api: api, recorder: permRec),
        ),
      );
      await tester.pumpAndSettle();
      await tapMic();
      expect(permStateListeners, 0);
      expect(permOps, isEmpty);
      await expectRewriteErrorVisible('마이크 권한을 허용해 주세요.');
      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await permStateCtrl.close();

      // B) Pause scenarios on single RewritePage instance + recovery re-record.
      final recOps = <String>[];
      final pcmCtrls = <StreamController<Uint8List>>[];
      final stateCtrl = StreamController<RecordState>.broadcast(sync: true);
      var activeStateListeners = 0;
      Completer<void>? startGate;
      Completer<void>? cancelGate;
      final recorder = _DelayedFakeRecorder(
        opLog: recOps,
        stateController: stateCtrl,
        onStateListenChanged: (delta) => activeStateListeners += delta,
        getStartGate: () => startGate,
        getStopGate: () => null,
        getCancelGate: () => cancelGate,
        onNewPcmController: pcmCtrls.add,
      );

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pause-main'),
          home: RewritePage(api: api, recorder: recorder),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField).first, '기존 작성 원문');
      await tester.pumpAndSettle();

      // 1) pause -> user complete: 0 uploads, original text preserved, error exposed, sub cleaned.
      await tapMic();
      expect(activeStateListeners, 1);
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      stateCtrl.add(RecordState.pause);
      await tester.pump();
      await tapStop();
      expect(transcribeCalls, 0);
      expect(recOps.where((e) => e == 'stop:begin'), isEmpty);
      expect(recOps.where((e) => e == 'cancel').length, 1);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 작성 원문',
      );
      await expectRewriteErrorVisible(interruptedMessage);

      // 2) pause -> resume (RecordState.record) -> user complete: sticky pause still blocks upload.
      recOps.clear();
      await tapMic();
      expect(activeStateListeners, 1);
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      stateCtrl.add(RecordState.pause);
      await tester.pump();
      stateCtrl.add(RecordState.record);
      await tester.pump();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStop();
      expect(transcribeCalls, 0);
      expect(recOps.where((e) => e == 'cancel').length, 1);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 작성 원문',
      );
      await expectRewriteErrorVisible(interruptedMessage);

      // 3a) pause -> 20s timer auto-finish: 0 uploads, error exposed, sub cleaned.
      recOps.clear();
      await tapMic();
      expect(activeStateListeners, 1);
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      stateCtrl.add(RecordState.pause);
      await tester.pump(const Duration(seconds: 20));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 0);
      expect(recOps.where((e) => e == 'cancel').length, 1);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      await expectRewriteErrorVisible(interruptedMessage);

      // 3b) pause -> 640000B byte limit auto-finish: 0 uploads, error exposed, sub cleaned.
      recOps.clear();
      await tapMic();
      expect(activeStateListeners, 1);
      stateCtrl.add(RecordState.pause);
      await tester.pump();
      final hugeChunk = Uint8List(700000);
      for (var i = 0; i < hugeChunk.length; i += 2) {
        hugeChunk[i] = 0x10;
        hugeChunk[i + 1] = 0x04;
      }
      pcmCtrls.last.add(hugeChunk);
      await tester.pump();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(transcribeCalls, 0);
      expect(recOps.where((e) => e == 'cancel').length, 1);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      await expectRewriteErrorVisible(interruptedMessage);

      // 4) pause arriving while startStream is still pending (+ resume) -> still blocks upload.
      recOps.clear();
      Completer<void>? pendingStartGate = Completer<void>();
      startGate = pendingStartGate;
      await tapMic();
      expect(recOps, ['start:begin']);
      expect(activeStateListeners, 1);
      stateCtrl.add(RecordState.pause);
      stateCtrl.add(RecordState.record);
      startGate = null;
      pendingStartGate.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStop();
      expect(transcribeCalls, 0);
      expect(recOps.where((e) => e == 'cancel').length, 1);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      await expectRewriteErrorVisible(interruptedMessage);

      // 5) Re-record after interrupted sessions succeeds cleanly once without leaked pause flags.
      recOps.clear();
      await tapMic();
      expect(activeStateListeners, 1);
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStop();
      expect(transcribeCalls, 1);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '기존 작성 원문 중단 후 정상 전사',
      );

      // 6) Native start failure detaches its own state listener cleanly and clears lease.
      recOps.clear();
      Completer<void>? failStartGate = Completer<void>();
      startGate = failStartGate;
      await tapMic();
      expect(activeStateListeners, 1);
      startGate = null;
      failStartGate.completeError(StateError('native start failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);

      // 7) Interrupted cleanup (cancel) pending blocks VoicePitchPage; cancel failure quarantines gate.
      recOps.clear();
      Completer<void>? failCancelGate = Completer<void>();
      cancelGate = failCancelGate;
      await tapMic();
      expect(activeStateListeners, 1);
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      stateCtrl.add(RecordState.pause);
      await tester.pump();
      final stopBtn7 = find.byIcon(Icons.stop_rounded);
      await tester.ensureVisible(stopBtn7);
      await tester.pumpAndSettle();
      await tester.tap(stopBtn7);
      await tester.pump();
      expect(recOps, contains('cancel:begin'));
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isTrue);

      cancelGate = null;
      failCancelGate.completeError(StateError('native cancel failed'));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(transcribeCalls, 1);
      await expectRewriteErrorVisible(SharedRecorderGate.blockedMessage);

      final pitchOps = <String>[];
      final pitchStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitchRec = _DelayedFakeRecorder(
        opLog: pitchOps,
        stateController: pitchStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-blocked-after-pause-cancel-fail'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: MockClient((_) async => http.Response('{}', 404)),
            recorder: pitchRec,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      expect(speechCalls, isEmpty);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await stateCtrl.close();
      await pitchStateCtrl.close();
    },
  );

  // PCM-SERVER-01 종료 경계: Verifies native stop() + PCM streamDone completion order,
  // tail chunk preservation during/after stop(), done-before-stop ordering,
  // stop-window pause / state-error / pcm-error upload blocking, 5s done-timeout quarantine,
  // and cancel/clear/dispose abort without hangs, leaks, or stale uploads.
  testWidgets(
    'RewritePage PCM enforces stop+streamDone boundary across tail chunks, stop-window pause/errors, 5s done timeout quarantine, and cancel/dispose abort',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );
      final speechCalls = <String>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('plugin.csdcorp.com/speech_to_text'),
            (call) async {
              speechCalls.add(call.method);
              return true;
            },
          );

      const interruptedMessage =
          '녹음 중 오디오 포커스 전환으로 일부 구간이 누락됐을 수 있어요. 처음부터 다시 녹음해 주세요.';

      final uploadedWavs = <Uint8List>[];
      var nextText = '종료 경계 정상 전사';
      final api = UpsistApi(
        client: MockClient((request) async {
          if (request.url.path == '/voice/transcribe') {
            uploadedWavs.add(_decodeUploadedWav(request));
            return http.Response(
              jsonEncode({'text': nextText}),
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response('{}', 404);
        }),
      );

      final recOps = <String>[];
      final pcmCtrls = <StreamController<Uint8List>>[];
      final stateCtrl = StreamController<RecordState>.broadcast(sync: true);
      var activeStateListeners = 0;
      Completer<void>? stopGate;
      Completer<void>? cancelGate;
      var closeOnStop = true;
      final recorder = _DelayedFakeRecorder(
        opLog: recOps,
        stateController: stateCtrl,
        onStateListenChanged: (delta) => activeStateListeners += delta,
        getStartGate: () => null,
        getStopGate: () => stopGate,
        getCancelGate: () => cancelGate,
        getCloseOnStop: () => closeOnStop,
        onNewPcmController: pcmCtrls.add,
      );

      Future<void> pumpBoundedFrames({
        int frames = 6,
        Duration step = const Duration(milliseconds: 16),
      }) async {
        for (var i = 0; i < frames; i++) {
          await tester.pump(step);
        }
      }

      Future<void> dragOuterScroll({
        required double dy,
        bool settle = true,
      }) async {
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        final dragStart = Offset(scrollRect.left + 8, scrollRect.center.dy);
        final textField = find.byType(TextField);
        if (textField.evaluate().isNotEmpty) {
          expect(tester.getRect(textField.first).contains(dragStart), isFalse);
        }
        await tester.dragFrom(dragStart, Offset(0, dy));
        if (settle) {
          await tester.pumpAndSettle();
        } else {
          await pumpBoundedFrames();
        }
      }

      Future<void> tapMic() async {
        final mic = find.byTooltip('한국어 음성으로 입력');
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        for (var i = 0; i < 10; i++) {
          if (mic.evaluate().isNotEmpty) {
            final rect = tester.getRect(mic);
            if (rect.top >= scrollRect.top &&
                rect.bottom <= scrollRect.bottom) {
              break;
            }
          }
          await dragOuterScroll(dy: 180);
        }
        await tester.ensureVisible(mic);
        await tester.pumpAndSettle();
        await tester.tap(mic);
        await tester.pump();
        await tester.pump();
      }

      Future<void> tapStopNow() async {
        final stopBtn = find.byIcon(Icons.stop_rounded);
        expect(stopBtn, findsOneWidget);
        await tester.ensureVisible(stopBtn);
        await tester.pumpAndSettle();
        await tester.tap(stopBtn);
        await tester.pump();
      }

      Future<void> tapClearNow() async {
        final clearBtn = find.byKey(const Key('clear-correction'));
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        for (var i = 0; i < 10; i++) {
          if (clearBtn.evaluate().isNotEmpty) {
            final rect = tester.getRect(clearBtn);
            if (rect.top >= scrollRect.top &&
                rect.bottom <= scrollRect.bottom) {
              break;
            }
          }
          await dragOuterScroll(dy: 180, settle: false);
        }
        await tester.ensureVisible(clearBtn);
        await pumpBoundedFrames();
        expect(clearBtn, findsOneWidget);
        final rect = tester.getRect(clearBtn);
        expect(rect.top, greaterThanOrEqualTo(scrollRect.top));
        expect(rect.bottom, lessThanOrEqualTo(scrollRect.bottom));
        expect(clearBtn.hitTestable(), findsOneWidget);
        expect(tester.widget<TextButton>(clearBtn).onPressed, isNotNull);
        await tester.tap(clearBtn);
        await tester.pump();
      }

      Future<void> enterOriginal(String text) async {
        final field = find.byType(TextField).first;
        final scrollRect = tester.getRect(find.byType(CustomScrollView));
        for (var i = 0; i < 10; i++) {
          if (field.evaluate().isNotEmpty) {
            final rect = tester.getRect(field);
            if (rect.top >= scrollRect.top &&
                rect.bottom <= scrollRect.bottom) {
              break;
            }
          }
          await dragOuterScroll(dy: 180);
        }
        await tester.enterText(field, text);
        await tester.pumpAndSettle();
      }

      Future<void> expectRewriteErrorVisible(String text) async {
        final errorFinder = find.text(text);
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

      Uint8List taggedTailChunk(int markerByte, {int length = 8000}) {
        final out = Uint8List(length);
        for (var i = 0; i < out.length; i += 2) {
          out[i] = markerByte;
          out[i + 1] = 0x11;
        }
        return out;
      }

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-stop-boundary-suite'),
          home: RewritePage(api: api, recorder: recorder),
        ),
      );
      await tester.pumpAndSettle();

      // Case 1: Tail PCM delivered WHILE stop() is pending is included in uploaded WAV.
      final head1 = _pcmSineFrame(4200, frames: 8);
      final tail1 = taggedTailChunk(0x5A, length: 4000);
      Completer<void>? stopGate1 = Completer<void>();
      stopGate = stopGate1;
      closeOnStop = true;
      await tapMic();
      pcmCtrls.last.add(head1);
      await tester.pump();
      await tapStopNow();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(uploadedWavs, isEmpty);

      pcmCtrls.last.add(tail1);
      await tester.pump();
      expect(uploadedWavs, isEmpty);

      stopGate = null;
      stopGate1.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(uploadedWavs.length, 1);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(activeStateListeners, 0);
      final expected1 = Uint8List.fromList([...head1, ...tail1]);
      _expectValidWav16kMonoPcm16(
        uploadedWavs.last,
        expectedPcmLength: 32000,
      );
      expect(
        uploadedWavs.last.sublist(44, 44 + expected1.length),
        expected1,
      );

      // Case 2: Tail PCM arriving AFTER stop() returns and BEFORE stream.close()
      // holds gate until done, uploads complete WAV once, and cleans state listener.
      await enterOriginal('');
      recOps.clear();
      closeOnStop = false;
      final head2 = _pcmSineFrame(3800, frames: 12);
      final tail2 = taggedTailChunk(0x6B, length: 4000);
      await tapMic();
      pcmCtrls.last.add(head2);
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(uploadedWavs.length, 1);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(activeStateListeners, 1);

      pcmCtrls.last.add(tail2);
      await tester.pump();
      expect(uploadedWavs.length, 1);
      expect(SharedRecorderGate.isBusy, isTrue);

      await pcmCtrls.last.close();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(uploadedWavs.length, 2);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(activeStateListeners, 0);
      final expected2 = Uint8List.fromList([...head2, ...tail2]);
      _expectValidWav16kMonoPcm16(
        uploadedWavs.last,
        expectedPcmLength: expected2.length,
      );
      expect(
        uploadedWavs.last.sublist(44, 44 + expected2.length),
        expected2,
      );

      // Case 3: stream.close() arrives BEFORE native stop() returns -> must still
      // await native stop() before releasing gate or uploading!
      await enterOriginal('');
      recOps.clear();
      Completer<void>? stopGate3 = Completer<void>();
      stopGate = stopGate3;
      closeOnStop = false;
      final head3 = _pcmSineFrame(3600, frames: 12);
      final tail3 = taggedTailChunk(0x7C, length: 8000);
      await tapMic();
      pcmCtrls.last.add(head3);
      pcmCtrls.last.add(tail3);
      await tester.pump();
      await tapStopNow();
      await pcmCtrls.last.close();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin']);
      expect(uploadedWavs.length, 2);
      expect(SharedRecorderGate.isBusy, isTrue);

      stopGate = null;
      stopGate3.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(uploadedWavs.length, 3);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(activeStateListeners, 0);
      final expected3 = Uint8List.fromList([...head3, ...tail3]);
      _expectValidWav16kMonoPcm16(
        uploadedWavs.last,
        expectedPcmLength: expected3.length,
      );
      expect(
        uploadedWavs.last.sublist(44, 44 + expected3.length),
        expected3,
      );

      // Case 4a: pause -> resume DURING pending stop() blocks upload & preserves input.
      await enterOriginal('stop중pause원문');
      recOps.clear();
      Completer<void>? stopGate4a = Completer<void>();
      stopGate = stopGate4a;
      closeOnStop = true;
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      expect(activeStateListeners, 1);
      stateCtrl.add(RecordState.pause);
      stateCtrl.add(RecordState.record);
      await tester.pump();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin']);

      stopGate = null;
      stopGate4a.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(uploadedWavs.length, 3);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        'stop중pause원문',
      );
      await expectRewriteErrorVisible(interruptedMessage);

      // Case 4b: pause AFTER stop() returned and BEFORE stream.close() blocks upload.
      recOps.clear();
      closeOnStop = false;
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(activeStateListeners, 1);
      stateCtrl.add(RecordState.pause);
      await pcmCtrls.last.close();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(uploadedWavs.length, 3);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        'stop중pause원문',
      );
      await expectRewriteErrorVisible(interruptedMessage);

      // Case 4c: state error AFTER stop() before stream.close() blocks upload cleanly without duplicate cancel.
      recOps.clear();
      closeOnStop = false;
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      stateCtrl.addError(StateError('post-stop state error'));
      await tester.pump();
      expect(recOps.where((e) => e.startsWith('cancel')), isEmpty);
      await pcmCtrls.last.close();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(uploadedWavs.length, 3);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        'stop중pause원문',
      );
      await expectRewriteErrorVisible('녹음 중 오류가 발생했어요. 다시 시도해 주세요.');

      // Case 4d: PCM stream error AFTER stop() before stream.close() blocks upload cleanly without duplicate cancel.
      recOps.clear();
      closeOnStop = false;
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      pcmCtrls.last.addError(StateError('post-stop pcm error'));
      await tester.pump();
      expect(recOps.where((e) => e.startsWith('cancel')), isEmpty);
      await pcmCtrls.last.close();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(uploadedWavs.length, 3);
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        'stop중pause원문',
      );
      await expectRewriteErrorVisible('녹음 중 오류가 발생했어요. 다시 시도해 주세요.');

      // Case 5a: Clear/cancel WHILE stop() is pending (even if stream never closes):
      // detaches listeners immediately, ignores late tail, completes stop cleanly without 5s hang/quarantine!
      recOps.clear();
      Completer<void>? stopGate5a = Completer<void>();
      stopGate = stopGate5a;
      closeOnStop = false;
      await tapMic();
      final ctrl5a = pcmCtrls.last;
      ctrl5a.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tapClearNow();
      expect(activeStateListeners, 0);
      expect(recOps, ['start:begin', 'start:end', 'stop:begin']);
      expect(SharedRecorderGate.isBusy, isTrue);

      ctrl5a.add(taggedTailChunk(0x8D, length: 4000));
      stopGate = null;
      stopGate5a.complete();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      expect(uploadedWavs.length, 3);

      // Case 5b: Clear/cancel AFTER stop() returned while awaiting stream.close():
      // aborts streamDone wait immediately with 0 uploads and allows fresh session right away.
      recOps.clear();
      closeOnStop = false;
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isTrue);

      await tapClearNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      expect(uploadedWavs.length, 3);

      // Fresh session immediately succeeds after 5b abort.
      closeOnStop = true;
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(uploadedWavs.length, 4);
      expect(SharedRecorderGate.isBusy, isFalse);

      // Case 5c: Dispose AFTER stop() returned while awaiting stream.close():
      // aborts done wait immediately with zero 5s timer leak and releases gate cleanly.
      recOps.clear();
      closeOnStop = false;
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(SharedRecorderGate.isBusy, isTrue);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 6));
      expect(activeStateListeners, 0);
      expect(SharedRecorderGate.isBusy, isFalse);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      expect(uploadedWavs.length, 4);

      // Case 6: stream.close() never arrives after stop() -> 5s timeout quarantines shared gate,
      // uploads 0 times, preserves input, exposes blockedMessage, and blocks VoicePitchPage.
      recOps.clear();
      closeOnStop = false;
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pcm-done-timeout-app'),
          home: RewritePage(api: api, recorder: recorder),
        ),
      );
      await tester.pumpAndSettle();
      await enterOriginal('타임아웃 보존 문장');
      await tapMic();
      pcmCtrls.last.add(_pcmSineFrame(4200, frames: 12));
      await tester.pump();
      await tapStopNow();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pump();
      expect(recOps, ['start:begin', 'start:end', 'stop:begin', 'stop:end']);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(SharedRecorderGate.isQuarantined, isFalse);

      await tester.pump(const Duration(seconds: 4));
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(SharedRecorderGate.isQuarantined, isFalse);
      expect(uploadedWavs.length, 4);

      await tester.pump(const Duration(seconds: 1));
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(activeStateListeners, 0);
      expect(uploadedWavs.length, 4);
      expect(
        tester.widget<TextField>(find.byType(TextField).first).controller!.text,
        '타임아웃 보존 문장',
      );
      await expectRewriteErrorVisible(SharedRecorderGate.blockedMessage);

      final pitchOps = <String>[];
      final pitchStateCtrl = StreamController<RecordState>.broadcast(sync: true);
      final pitchRec = _DelayedFakeRecorder(
        opLog: pitchOps,
        stateController: pitchStateCtrl,
        onStateListenChanged: (_) {},
        getStartGate: () => null,
        getStopGate: () => null,
        onNewPcmController: (_) {},
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('pitch-blocked-by-done-timeout'),
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: MockClient((_) async => http.Response('{}', 404)),
            recorder: pitchRec,
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(pitchOps, isEmpty);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);
      expect(speechCalls, isEmpty);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      for (final c in pcmCtrls) {
        if (!c.isClosed) await c.close();
      }
      await stateCtrl.close();
      await pitchStateCtrl.close();
    },
  );

  // Separate explicit sync:true re-entrant close contract test:
  // Confirms that when an abnormal synchronous broadcast fake invokes close() re-entrantly
  // during onError -> cancel, NativeAudioLifecycle preserves conservative quarantine rather
  // than weakening device-cleanup protection.
  testWidgets(
    'VoicePitchPage conservatively quarantines shared gate when a sync-broadcast fake re-entrantly closes during onError cancel',
    (tester) async {
      addTearDown(SharedRecorderGate.resetForTesting);
      SharedRecorderGate.resetForTesting();
      FlutterSecureStorage.setMockInitialValues({});
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('com.upsist.mobile/pcm'),
            (_) async => null,
          );
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
            const MethodChannel('flutter_tts'),
            (_) async => null,
          );

      final syncRecorder = _SyncReentrantCancelFakeRecorder();
      final client = MockClient((_) async => http.Response('{}', 404));

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpWidget(
        MaterialApp(
          home: VoicePitchPage(
            url: 'https://test.run.app',
            client: client,
            recorder: syncRecorder,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pump();
      await tester.pump();
      expect(syncRecorder.startCount, 1);
      expect(SharedRecorderGate.isBusy, isTrue);

      syncRecorder.controller!.addError(
        PlatformException(code: 'sync_dead', message: 'sync detail'),
      );
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 20)),
      );
      await tester.pumpAndSettle();

      expect(syncRecorder.cancelCount, 1);
      expect(SharedRecorderGate.isQuarantined, isTrue);
      expect(SharedRecorderGate.isBusy, isTrue);
      expect(find.text(SharedRecorderGate.blockedMessage), findsOneWidget);

      await tester.tap(find.byKey(const Key('voice-record-button')));
      await tester.pumpAndSettle();
      expect(syncRecorder.startCount, 1);

      await tester.pumpWidget(const SizedBox());
      await tester.pumpAndSettle();
      expect(SharedRecorderGate.isQuarantined, isTrue);
      await syncRecorder.closeLeakedForTest();
    },
  );
}

class _SyncReentrantCancelFakeRecorder implements AudioRecorder {
  final StreamController<RecordState> stateController =
      StreamController<RecordState>.broadcast(sync: true);
  final List<StreamController<Uint8List>> _openedControllers = [];
  StreamController<Uint8List>? controller;
  int startCount = 0;
  int cancelCount = 0;

  @override
  Future<bool> hasPermission({bool request = true}) async => true;

  @override
  Stream<RecordState> onStateChanged() => stateController.stream;

  @override
  Future<Stream<Uint8List>> startStream(RecordConfig config) async {
    startCount++;
    final c = StreamController<Uint8List>.broadcast(sync: true);
    _openedControllers.add(c);
    controller = c;
    stateController.add(RecordState.record);
    return c.stream;
  }

  @override
  Future<String?> stop() async {
    final c = controller;
    controller = null;
    if (c != null && !c.isClosed) await c.close();
    return null;
  }

  @override
  Future<void> cancel() async {
    cancelCount++;
    final c = controller;
    controller = null;
    if (c != null && !c.isClosed) {
      // Intentionally closes sync:true broadcast controller during dispatch without prior await.
      await c.close();
    }
  }

  @override
  Future<void> dispose() async {
    if (!stateController.isClosed) {
      await stateController.close();
    }
  }

  Future<void> closeLeakedForTest() async {
    controller = null;
    for (final c in _openedControllers) {
      if (!c.isClosed) await c.close();
    }
    _openedControllers.clear();
    if (!stateController.isClosed) {
      await stateController.close();
    }
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

class _DelayedFakeRecorder implements AudioRecorder {
  _DelayedFakeRecorder({
    required this.opLog,
    required this.stateController,
    required this.onStateListenChanged,
    required this.getStartGate,
    required this.getStopGate,
    this.getCancelGate,
    this.getDisposeGate,
    this.getPermissionGate,
    this.getPermissionResult,
    this.getCloseOnStop,
    required this.onNewPcmController,
  });

  final List<String> opLog;
  final StreamController<RecordState> stateController;
  final void Function(int delta) onStateListenChanged;
  final Completer<void>? Function() getStartGate;
  final Completer<void>? Function() getStopGate;
  final Completer<void>? Function()? getCancelGate;
  final Completer<void>? Function()? getDisposeGate;
  final Completer<void>? Function()? getPermissionGate;
  final bool Function()? getPermissionResult;
  final bool Function()? getCloseOnStop;
  final void Function(StreamController<Uint8List>) onNewPcmController;
  StreamController<Uint8List>? _currentPcm;

  @override
  Future<bool> hasPermission({bool request = true}) async {
    final gate = getPermissionGate?.call();
    if (gate != null) await gate.future;
    return getPermissionResult?.call() ?? true;
  }

  @override
  Stream<RecordState> onStateChanged() {
    late StreamController<RecordState> proxy;
    StreamSubscription<RecordState>? inner;
    proxy = StreamController<RecordState>(
      sync: true,
      onListen: () {
        onStateListenChanged(1);
        inner = stateController.stream.listen(
          proxy.add,
          onError: proxy.addError,
          onDone: proxy.close,
        );
      },
      onCancel: () async {
        onStateListenChanged(-1);
        await inner?.cancel();
      },
    );
    return proxy.stream;
  }

  @override
  Future<Stream<Uint8List>> startStream(RecordConfig config) async {
    opLog.add('start:begin');
    final gate = getStartGate();
    if (gate != null) await gate.future;
    final ctrl = StreamController<Uint8List>.broadcast(sync: true);
    _currentPcm = ctrl;
    onNewPcmController(ctrl);
    opLog.add('start:end');
    return ctrl.stream;
  }

  @override
  Future<String?> stop() async {
    opLog.add('stop:begin');
    final gate = getStopGate();
    if (gate != null) await gate.future;
    final c = _currentPcm;
    _currentPcm = null;
    if ((getCloseOnStop?.call() ?? true) && c != null && !c.isClosed) {
      unawaited(c.close());
    }
    opLog.add('stop:end');
    return null;
  }

  @override
  Future<void> cancel() async {
    final gate = getCancelGate?.call();
    if (gate != null) {
      opLog.add('cancel:begin');
      await gate.future;
      final c = _currentPcm;
      _currentPcm = null;
      if (c != null && !c.isClosed) unawaited(c.close());
      opLog.add('cancel:end');
      return;
    }
    opLog.add('cancel');
    final c = _currentPcm;
    _currentPcm = null;
    if (c != null && !c.isClosed) unawaited(c.close());
  }

  @override
  Future<void> dispose() async {
    final gate = getDisposeGate?.call();
    if (gate != null) {
      opLog.add('dispose:begin');
      await gate.future;
      final c = _currentPcm;
      _currentPcm = null;
      if (c != null && !c.isClosed) unawaited(c.close());
      opLog.add('dispose:end');
      return;
    }
    opLog.add('dispose');
    final c = _currentPcm;
    _currentPcm = null;
    if (c != null && !c.isClosed) unawaited(c.close());
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}
