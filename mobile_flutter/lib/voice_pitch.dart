import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;
import 'app_auth.dart';
import 'package:record/record.dart';
import 'recording_meter.dart';
import 'voice_practice.dart' show pcmToWav;
import 'speaking_feedback.dart';
import 'prosody_diagnostics.dart';

const _vpInk = Color(0xFF171717);
const _vpMuted = Color(0xFF777777);
const _vpGreen = Color(0xFF176B3A);
const _vpLine = Color(0xFFE9E9E9);
const _vpDanger = Color(0xFFB42318);

Uint8List wavToPcm(Uint8List wav) {
  if (wav.length < 32044 || wav.length > 640044)
    throw const FormatException('WAV 크기 오류');
  final b = ByteData.sublistView(wav);
  String tag(int n) => ascii.decode(wav.sublist(n, n + 4), allowInvalid: true);
  if (tag(0) != 'RIFF' ||
      tag(8) != 'WAVE' ||
      tag(12) != 'fmt ' ||
      tag(36) != 'data' ||
      b.getUint32(16, Endian.little) != 16 ||
      b.getUint16(20, Endian.little) != 1 ||
      b.getUint16(22, Endian.little) != 1 ||
      b.getUint32(24, Endian.little) != 16000 ||
      b.getUint16(34, Endian.little) != 16 ||
      b.getUint32(40, Endian.little) != wav.length - 44 ||
      (wav.length - 44).isOdd)
    throw const FormatException('16kHz 모노 PCM16 WAV만 재생할 수 있어요.');
  return Uint8List.fromList(wav.sublist(44));
}

Uint8List sliceWavSegment(Uint8List wav, double startSec, double endSec) {
  final pcm = wavToPcm(wav);
  final totalSamples = pcm.length ~/ 2;
  if (totalSamples <= 0) throw const FormatException('재생할 구간이 비어 있어요.');
  var s0 = (startSec * 16000).floor().clamp(0, totalSamples - 1);
  var s1 = (endSec * 16000).ceil().clamp(s0 + 1, totalSamples);
  if (s1 - s0 < 800) {
    final center = (s0 + s1) ~/ 2;
    s0 = math.max(0, center - 400);
    s1 = math.min(totalSamples, s0 + 800);
    if (s1 - s0 < 800) s0 = math.max(0, s1 - 800);
  }
  final out = Uint8List.fromList(pcm.sublist(s0 * 2, s1 * 2));
  final bd = ByteData.sublistView(out);
  final n = out.length ~/ 2;
  final fade = math.min(160, n ~/ 4);
  for (var i = 0; i < fade; i++) {
    final w = 0.5 * (1.0 - math.cos(math.pi * i / fade));
    final vHead = (bd.getInt16(i * 2, Endian.little) * w).round().clamp(-32768, 32767);
    bd.setInt16(i * 2, vHead, Endian.little);
    final j = n - 1 - i;
    final vTail = (bd.getInt16(j * 2, Endian.little) * w).round().clamp(-32768, 32767);
    bd.setInt16(j * 2, vTail, Endian.little);
  }
  return out;
}

class VoicePitchPage extends StatefulWidget {
  const VoicePitchPage({
    super.key,
    required this.url,
    this.client,
    this.recorder,
  });
  final String url;
  final http.Client? client;
  final AudioRecorder? recorder;
  @override
  State<VoicePitchPage> createState() => _VoicePitchPageState();
}

class _RecorderGateBlockedException implements Exception {
  const _RecorderGateBlockedException();
}

class _RecorderSlot {
  _RecorderSlot(this.recorder);

  final AudioRecorder recorder;
  late final NativeAudioLifecycle lifecycle = NativeAudioLifecycle(
    onCancel: () => recorder.cancel(),
    onDispose: () => recorder.dispose(),
  );
  Future<void> _queue = Future<void>.value();
  bool hung = false;
  bool _cleanupGateHeld = false;
  int _queuedCount = 0;

  bool get isQuarantined => lifecycle.isQuarantined;

  void _holdCleanupGate() {
    if (!_cleanupGateHeld) {
      _cleanupGateHeld = true;
      SharedRecorderGate.markCleanupPending();
    }
  }

  void _releaseCleanupGateIfSettled() {
    if (_queuedCount > 0) return;
    if (_cleanupGateHeld) {
      hung = false;
      _cleanupGateHeld = false;
      SharedRecorderGate.markCleanupSettled();
    }
  }

  Future<T> _enqueue<T>(Future<T> Function() action) {
    final completer = Completer<T>();
    _queuedCount++;
    _queue = _queue.whenComplete(() async {
      try {
        completer.complete(await action());
      } catch (error, stack) {
        completer.completeError(error, stack);
      } finally {
        _queuedCount--;
        _releaseCleanupGateIfSettled();
      }
    });
    return completer.future;
  }

  Future<void> _trackOnQueue(Future<void> pending) {
    return _enqueue<void>(() => pending);
  }

  Future<T> _withUiTimeout<T>(
    Future<T> rawFuture, {
    required Duration timeout,
    required bool cancelOnLateComplete,
  }) {
    return rawFuture.timeout(
      timeout,
      onTimeout: () {
        unawaited(rawFuture.then<void>((_) {}, onError: (_) {}));
        hung = true;
        _holdCleanupGate();
        if (cancelOnLateComplete) {
          unawaited(scheduleCancel(holdGate: true));
        }
        throw TimeoutException('recorder_op_timeout', timeout);
      },
    );
  }

  Future<Stream<Uint8List>?> startBounded({
    required bool Function() shouldProceed,
    required void Function(AudioRecorder recorder) onOwnedBeforeStart,
    required RecordConfig config,
    required Duration timeout,
  }) {
    final rawFuture = _enqueue<Stream<Uint8List>?>(() async {
      if (!shouldProceed()) return null;
      if (SharedRecorderGate.isBusy) {
        throw const _RecorderGateBlockedException();
      }
      var entered = false;
      final stream = await lifecycle.start<Stream<Uint8List>>(() {
        entered = true;
        onOwnedBeforeStart(recorder);
        return recorder.startStream(config);
      });
      if (!entered) {
        throw const _RecorderGateBlockedException();
      }
      return stream;
    });
    return _withUiTimeout(
      rawFuture,
      timeout: timeout,
      cancelOnLateComplete: true,
    );
  }

  Future<void> stopBounded({required Duration timeout}) {
    final rawFuture = _enqueue<void>(
      () => lifecycle.stop(() async {
        await recorder.stop();
      }),
    );
    return _withUiTimeout(
      rawFuture,
      timeout: timeout,
      cancelOnLateComplete: false,
    );
  }

  Future<void> cancelBounded({required Duration timeout}) {
    final rawFuture = scheduleCancel();
    return _withUiTimeout(
      rawFuture,
      timeout: timeout,
      cancelOnLateComplete: false,
    );
  }

  Future<void> scheduleCancel({bool holdGate = false}) {
    if (holdGate) _holdCleanupGate();
    final cancelFuture = lifecycle.cancel();
    return _trackOnQueue(cancelFuture);
  }

  Future<void> disposeSlot() {
    _holdCleanupGate();
    final disposeFuture = lifecycle.dispose();
    return _trackOnQueue(disposeFuture);
  }
}

class _RecordingSession {
  _RecordingSession(this.revision, this.slot);

  final int revision;
  final _RecorderSlot slot;
  final BytesBuilder bytes = BytesBuilder(copy: true);
  final RecordingLevelTracker tracker = RecordingLevelTracker();
  final Completer<void> done = Completer<void>();
  StreamSubscription<Uint8List>? pcmSub;
  StreamSubscription<RecordState>? stateSub;
  Timer? tickTimer;
  Timer? noDataTimer;
  RecordState lastState = RecordState.stop;
  bool collecting = false;
  bool pausedNow = false;
  bool wasInterruptedByPause = false;
  bool disposed = false;
  bool startEntered = false;
  bool cancelScheduled = false;

  Future<void> disposeResources() {
    disposed = true;
    collecting = false;
    tickTimer?.cancel();
    tickTimer = null;
    noDataTimer?.cancel();
    noDataTimer = null;
    final p = pcmSub;
    final s = stateSub;
    pcmSub = null;
    stateSub = null;
    if (!done.isCompleted) done.complete();
    if (p != null) {
      try {
        unawaited(p.cancel().catchError((_) {}));
      } catch (_) {
        /* Ignore stream cleanup errors. */
      }
    }
    if (s != null) {
      try {
        unawaited(s.cancel().catchError((_) {}));
      } catch (_) {
        /* Ignore state stream cleanup errors. */
      }
    }
    bytes.clear();
    tracker.reset();
    return Future<void>.value();
  }
}

class _VoicePitchPageState extends State<VoicePitchPage>
    with WidgetsBindingObserver {
  static const _player = MethodChannel('com.upsist.mobile/pcm');
  static const _recorderOpTimeout = Duration(seconds: 4);
  late final _RecorderSlot _recorderSlot = _RecorderSlot(
    widget.recorder ?? AudioRecorder(),
  );
  late final _client = widget.client ?? FirebaseAuthClient();
  RecordingLevelState _levelState = RecordingLevelTracker.initialState;
  _RecordingSession? _activeSession;
  Uint8List? _original, _pitched;
  bool _recording = false, _busy = false;
  bool _shortenPauses = true, _adjustTempo = true;
  String _error = '', _playing = '';
  String _recordingDiagnostic = '';
  String _stage = '';
  SpeakingMetrics? _voiceMetrics;
  String _feedbackError = '';
  String _transcript = '';
  bool _transcriptConfirmed = false;
  ProsodyDiagnostics? _prosody;
  String _prosodyError = '';
  int _seconds = 0, _semitones = 0, _revision = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _player.setMethodCallHandler((call) async {
      if (call.method == 'complete' && mounted) setState(() => _playing = '');
    });
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _revision++;
    final session = _activeSession;
    _activeSession = null;
    if (session != null) {
      session.cancelScheduled = true;
      unawaited(session.disposeResources());
    }
    unawaited(_recorderSlot.disposeSlot());
    _client.close();
    _original = null;
    _pitched = null;
    _player.setMethodCallHandler(null);
    unawaited(_player.invokeMethod<void>('stop').catchError((_) {}));
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed) {
      unawaited(_stopPlayback());
      if (_recording) unawaited(_cancel());
    }
  }

  Future<void> _stopPlayback() async {
    try {
      await _player.invokeMethod<void>('stop');
    } catch (_) {
      /* Android-only playback. */
    }
    if (mounted) setState(() => _playing = '');
  }

  void _cancelRequest() {
    if (!_busy || _recording) return;
    _revision++;
    final session = _activeSession;
    _activeSession = null;
    if (session != null) {
      unawaited(session.disposeResources());
      if (session.startEntered && !session.cancelScheduled) {
        session.cancelScheduled = true;
        unawaited(session.slot.scheduleCancel());
      }
    }
    setState(() {
      _busy = false;
      _stage = '';
      _error = '요청을 취소했어요.';
      _recordingDiagnostic = '';
    });
  }

  Future<void> _play(Uint8List wav, String name) async {
    if (_busy || _recording) return;
    try {
      await _stopPlayback();
      if (!mounted) return;
      await _player.invokeMethod<void>('play', {'pcm': wavToPcm(wav)});
      if (mounted)
        setState(() {
          _playing = name;
          _error = '';
        });
    } catch (_) {
      if (mounted)
        setState(() => _error = '재생하지 못했어요. Android 소리 출력을 확인해 주세요.');
    }
  }

  Future<void> _playSegment(
    Uint8List wav,
    double startSec,
    double endSec,
    String label,
  ) async {
    if (_busy || _recording) return;
    try {
      await _stopPlayback();
      if (!mounted) return;
      final segmentPcm = sliceWavSegment(wav, startSec, endSec);
      await _player.invokeMethod<void>('playSegment', {'pcm': segmentPcm});
      if (mounted) {
        setState(() {
          _playing = label;
          _error = '';
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() => _error = '구간을 재생하지 못했어요. Android 소리 출력을 확인해 주세요.');
      }
    }
  }

  String _safeErrorCode(Object error) {
    if (error is PlatformException) {
      final cleaned = error.code.replaceAll(RegExp(r'[^a-zA-Z0-9_.-]'), '');
      if (cleaned.isEmpty) return 'platform_error';
      return cleaned.length > 32 ? cleaned.substring(0, 32) : cleaned;
    }
    if (error is TimeoutException) return 'timeout';
    if (error is FormatException) return 'format_error';
    if (error is StateError) return 'state_error';
    return 'recorder_error';
  }

  String _formatRecordingDiag(
    _RecordingSession? session,
    String code, {
    int? bytes,
    double? maxRms,
  }) {
    final b = bytes ?? session?.tracker.receivedBytes ?? 0;
    final r = maxRms ?? session?.tracker.maxRms ?? 0.0;
    final stateName = (session?.lastState ?? RecordState.stop).name;
    return '진단: 수신 ${b}B · 최대 음량 ${r.toStringAsFixed(3)} · 상태 $stateName · 코드 $code';
  }

  Future<void> _abortRecordingWithError(
    _RecordingSession session,
    String message,
    String code,
  ) async {
    if (!mounted || !identical(_activeSession, session)) return;
    final revision = ++_revision;
    final diag = _formatRecordingDiag(session, code);
    _activeSession = null;
    setState(() {
      _recording = false;
      _busy = true;
      _levelState = RecordingLevelTracker.initialState;
    });
    try {
      session.cancelScheduled = true;
      if (!session.slot.hung) {
        await session.slot.cancelBounded(timeout: _recorderOpTimeout);
      }
    } on TimeoutException {
      /* Slot remains blocked until native cancel/dispose actually settles. */
    } finally {
      await session.disposeResources();
      if (mounted && revision == _revision) {
        setState(() {
          _busy = false;
          _error = session.slot.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : message;
          _recordingDiagnostic = diag;
        });
      }
    }
  }

  Future<void> _cancel() async {
    final revision = ++_revision;
    final session = _activeSession;
    _activeSession = null;
    setState(() {
      _recording = false;
      _busy = true;
      _levelState = RecordingLevelTracker.initialState;
      _recordingDiagnostic = '';
    });
    try {
      if (session != null) {
        session.cancelScheduled = true;
        if (!session.slot.hung) {
          await session.slot.cancelBounded(timeout: _recorderOpTimeout);
        }
      }
    } on TimeoutException {
      /* Slot remains blocked until native cancel/dispose actually settles. */
    } finally {
      if (session != null) {
        await session.disposeResources();
      }
      if (mounted && revision == _revision) {
        setState(() {
          _busy = false;
          _error = (session != null && session.slot.isQuarantined)
              ? SharedRecorderGate.blockedMessage
              : '녹음을 취소했어요.';
          _recordingDiagnostic = '';
        });
      }
    }
  }

  void _attachStateListener(_RecordingSession session, AudioRecorder recorder) {
    try {
      session.stateSub = recorder.onStateChanged().listen(
        (state) {
          if (!mounted ||
              session.disposed ||
              !identical(_activeSession, session)) {
            return;
          }
          session.lastState = state;
          if (state == RecordState.pause) {
            session.pausedNow = true;
            session.wasInterruptedByPause = true;
            session.noDataTimer?.cancel();
            session.noDataTimer = null;
            if (_recording) {
              setState(() {
                _levelState = session.tracker.markPaused();
                _recordingDiagnostic = _formatRecordingDiag(
                  session,
                  'recorder_paused',
                );
              });
            }
          } else if (state == RecordState.record) {
            session.pausedNow = false;
            if (_recording && session.wasInterruptedByPause) {
              setState(() {
                _recordingDiagnostic = _formatRecordingDiag(
                  session,
                  'recorder_interrupted',
                );
              });
            }
          }
        },
        onError: (Object error) {
          if (mounted &&
              !session.disposed &&
              identical(_activeSession, session) &&
              _recording) {
            unawaited(
              _abortRecordingWithError(
                session,
                '녹음 장치 오류가 발생했어요. 다시 녹음해 주세요.',
                _safeErrorCode(error),
              ),
            );
          }
        },
      );
    } catch (_) {
      /* Some test doubles do not implement onStateChanged. */
    }
  }

  Future<void> _start() async {
    if (_busy || _recording) return;
    if (_recorderSlot.hung || SharedRecorderGate.isBlocked) {
      setState(() {
        _error = SharedRecorderGate.blockedMessage;
        _recordingDiagnostic = _formatRecordingDiag(
          null,
          'recorder_cleanup_pending',
          bytes: 0,
          maxRms: 0,
        );
      });
      return;
    }
    final revision = ++_revision;
    final slot = _recorderSlot;
    final prevSession = _activeSession;
    final session = _RecordingSession(revision, slot);
    _activeSession = session;
    if (prevSession != null) {
      unawaited(prevSession.disposeResources());
    }
    setState(() {
      _busy = true;
      _stage = '녹음을 준비하고 있어요.';
      _error = '';
      _recordingDiagnostic = '';
    });
    await _stopPlayback();
    if (!mounted || !identical(_activeSession, session)) {
      await session.disposeResources();
      return;
    }
    var streamStarted = false;
    try {
      if (!await slot.recorder.hasPermission()) throw StateError('permission');
      if (!mounted || !identical(_activeSession, session)) {
        await session.disposeResources();
        return;
      }
      final stream = await slot.startBounded(
        shouldProceed: () =>
            mounted && !session.disposed && identical(_activeSession, session),
        onOwnedBeforeStart: (r) {
          session.startEntered = true;
          // Attach state listener only once this session owns the recorder queue,
          // so stale pause/stop events from any prior session are never recorded.
          _attachStateListener(session, r);
        },
        config: const RecordConfig(
          encoder: AudioEncoder.pcm16bits,
          sampleRate: 16000,
          numChannels: 1,
          androidConfig: AndroidRecordConfig(
            audioSource: AndroidAudioSource.mic,
          ),
        ),
        timeout: _recorderOpTimeout,
      );
      if (stream == null || !mounted || !identical(_activeSession, session)) {
        if (stream != null && !session.cancelScheduled) {
          session.cancelScheduled = true;
          unawaited(slot.scheduleCancel());
        }
        await session.disposeResources();
        return;
      }
      streamStarted = true;
      if (WidgetsBinding.instance.lifecycleState != AppLifecycleState.resumed) {
        _activeSession = null;
        if (!session.cancelScheduled) {
          session.cancelScheduled = true;
          unawaited(slot.scheduleCancel());
        }
        await session.disposeResources();
        return;
      }
      if (session.lastState == RecordState.stop && !session.pausedNow) {
        session.lastState = RecordState.record;
      }
      final initialLevel = session.pausedNow
          ? session.tracker.markPaused()
          : RecordingLevelTracker.initialState;
      final initialDiag = session.pausedNow
          ? _formatRecordingDiag(session, 'recorder_paused')
          : session.wasInterruptedByPause
          ? _formatRecordingDiag(session, 'recorder_interrupted')
          : '';
      setState(() {
        _original = null;
        _pitched = null;
        _transcript = '';
        _transcriptConfirmed = false;
        _voiceMetrics = null;
        _feedbackError = '';

        _prosody = null;
        _prosodyError = '';

        _recording = true;
        _seconds = 0;
        _levelState = initialLevel;
        _recordingDiagnostic = initialDiag;
      });
      session.collecting = true;
      session.pcmSub = stream.listen(
        (chunk) {
          if (session.disposed ||
              !identical(_activeSession, session) ||
              !session.collecting) {
            return;
          }
          final remaining = 640000 - session.bytes.length;
          if (remaining > 0) {
            final accepted = chunk.length <= remaining
                ? chunk
                : chunk.sublist(0, remaining);
            if (accepted.isNotEmpty) {
              session.noDataTimer?.cancel();
              session.noDataTimer = null;
              session.bytes.add(accepted);
              final nextLevel = session.tracker.addPcmChunk(accepted);
              if (nextLevel != null && mounted && !session.pausedNow) {
                setState(() {
                  _levelState = nextLevel;
                  if (_recordingDiagnostic.contains('stream_no_data')) {
                    _recordingDiagnostic = session.wasInterruptedByPause
                        ? _formatRecordingDiag(session, 'recorder_interrupted')
                        : '';
                  }
                });
              }
            }
          }
          if (session.bytes.length >= 640000) unawaited(_finish());
        },
        onError: (Object error) {
          if (mounted &&
              !session.disposed &&
              identical(_activeSession, session)) {
            unawaited(
              _abortRecordingWithError(
                session,
                '녹음 스트림 오류가 발생했어요. 마이크 연결을 확인한 뒤 다시 녹음해 주세요.',
                _safeErrorCode(error),
              ),
            );
          }
        },
        onDone: () {
          if (!session.done.isCompleted) session.done.complete();
        },
      );
      if (!session.pausedNow) {
        session.noDataTimer = Timer(const Duration(milliseconds: 1500), () {
          if (!mounted ||
              session.disposed ||
              !identical(_activeSession, session) ||
              !_recording ||
              session.pausedNow ||
              session.tracker.receivedBytes > 0) {
            return;
          }
          setState(() {
            _levelState = session.tracker.markNoDataTimeout();
            _recordingDiagnostic = _formatRecordingDiag(
              session,
              'stream_no_data',
            );
          });
        });
      }
      session.tickTimer = Timer.periodic(const Duration(seconds: 1), (_) {
        if (!mounted ||
            session.disposed ||
            !identical(_activeSession, session) ||
            !_recording) {
          return;
        }
        setState(() => _seconds++);
        if (_seconds >= 20) unawaited(_finish());
      });
    } on _RecorderGateBlockedException {
      final stillOwner = identical(_activeSession, session);
      if (stillOwner) _activeSession = null;
      await session.disposeResources();
      if (!mounted || !stillOwner || revision != _revision) return;
      setState(() {
        _recording = false;
        _error = SharedRecorderGate.blockedMessage;
        _recordingDiagnostic = _formatRecordingDiag(
          session,
          'recorder_cleanup_pending',
          bytes: 0,
          maxRms: 0,
        );
      });
    } on TimeoutException {
      final stillOwner = identical(_activeSession, session);
      if (stillOwner) _activeSession = null;
      await session.disposeResources();
      if (!mounted || !stillOwner || revision != _revision) return;
      setState(() {
        _recording = false;
        _error =
            '녹음 시작 응답이 지연됐어요. 이전 녹음 장치 정리가 끝날 때까지 기다리거나, 계속되면 앱을 다시 실행해 주세요.';
        _recordingDiagnostic = _formatRecordingDiag(
          session,
          'start_timeout',
          bytes: 0,
          maxRms: 0,
        );
      });
    } catch (error) {
      final stillOwner = identical(_activeSession, session);
      if (stillOwner) _activeSession = null;
      if (streamStarted &&
          stillOwner &&
          !slot.hung &&
          !session.cancelScheduled) {
        session.cancelScheduled = true;
        unawaited(slot.scheduleCancel());
      }
      await session.disposeResources();
      if (!mounted || !stillOwner || revision != _revision) return;
      final isPermission =
          error is StateError && error.message == 'permission';
      final code = isPermission ? 'permission_denied' : _safeErrorCode(error);
      setState(() {
        _recording = false;
        _error = slot.isQuarantined
            ? SharedRecorderGate.blockedMessage
            : isPermission
            ? '마이크 권한을 확인하고 허용해 주세요.'
            : '녹음을 시작하지 못했어요. 마이크 연결과 권한을 확인해 주세요.';
        _recordingDiagnostic = _formatRecordingDiag(
          session,
          code,
          bytes: 0,
          maxRms: 0,
        );
      });
    } finally {
      if (mounted && revision == _revision) setState(() => _busy = false);
    }
  }

  Future<void> _finish() async {
    final session = _activeSession;
    if (!_recording || session == null) return;
    final revision = session.revision;
    final slot = session.slot;
    session.tickTimer?.cancel();
    session.tickTimer = null;
    session.noDataTimer?.cancel();
    session.noDataTimer = null;
    setState(() {
      _recording = false;
      _busy = true;
      _stage = '녹음을 정리하고 있어요.';
      _levelState = RecordingLevelTracker.initialState;
    });
    try {
      await slot.stopBounded(timeout: _recorderOpTimeout);
      await session.done.future.timeout(const Duration(seconds: 3));
      if (!mounted || !identical(_activeSession, session) || session.disposed) {
        return;
      }
      session.collecting = false;
      final pcm = session.bytes.takeBytes();
      final finalMaxRms = session.tracker.maxRms;
      final hasNonZero =
          session.tracker.hasNonZeroSample || pcm.any((byte) => byte != 0);
      final wasInterrupted = session.wasInterruptedByPause;
      if (pcm.isEmpty) {
        setState(() {
          _error = wasInterrupted
              ? '오디오 포커스 전환으로 녹음이 중단되어 저장된 음성이 없어요. 다시 녹음해 주세요.'
              : '마이크에서 오디오 데이터가 수신되지 않았어요. 입력 장치와 권한을 확인해 주세요.';
          _recordingDiagnostic = _formatRecordingDiag(
            session,
            wasInterrupted ? 'recorder_paused_empty' : 'pcm_empty',
            bytes: 0,
            maxRms: 0,
          );
        });
      } else if (wasInterrupted) {
        setState(() {
          _original = null;
          _error = '녹음 중 오디오 포커스 전환으로 일부 구간이 누락됐을 수 있어요. 처음부터 다시 녹음해 주세요.';
          _recordingDiagnostic = _formatRecordingDiag(
            session,
            'recorder_interrupted',
            bytes: pcm.length,
            maxRms: finalMaxRms,
          );
        });
      } else if (pcm.length < 32000) {
        setState(() {
          _error = '1초 이상 녹음해 주세요.';
          _recordingDiagnostic = _formatRecordingDiag(
            session,
            'pcm_too_short',
            bytes: pcm.length,
            maxRms: finalMaxRms,
          );
        });
      } else if (!hasNonZero) {
        setState(() {
          _original = null;
          _error = '녹음된 데이터가 모두 무음(0)이에요. 마이크 입력 장치와 음소거 상태를 확인해 주세요.';
          _recordingDiagnostic = _formatRecordingDiag(
            session,
            'all_zero_pcm',
            bytes: pcm.length,
            maxRms: finalMaxRms,
          );
        });
      } else if (mounted && identical(_activeSession, session)) {
        setState(() {
          _original = pcmToWav(pcm);
          _recordingDiagnostic = '';
        });
      }
    } on TimeoutException {
      if (mounted && identical(_activeSession, session)) {
        setState(() {
          _error =
              '녹음 종료 응답이 지연됐어요. 이전 녹음 장치 정리가 끝날 때까지 기다리거나, 계속되면 앱을 다시 실행해 주세요.';
          _recordingDiagnostic = _formatRecordingDiag(
            session,
            'stop_timeout',
            bytes: session.bytes.length,
            maxRms: session.tracker.maxRms,
          );
        });
      }
    } catch (error) {
      if (mounted && identical(_activeSession, session)) {
        setState(() {
          _error = slot.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : '녹음을 마무리하지 못했어요. 다시 녹음해 주세요.';
          _recordingDiagnostic = _formatRecordingDiag(
            session,
            _safeErrorCode(error),
            bytes: session.bytes.length,
            maxRms: session.tracker.maxRms,
          );
        });
      }
    } finally {
      final stillOwner = identical(_activeSession, session);
      if (stillOwner) _activeSession = null;
      await session.disposeResources();
      if (mounted && stillOwner && revision == _revision) {
        setState(() => _busy = false);
      }
    }
    if (mounted && revision == _revision && _original != null)
      await _transcribeOnly();
  }

  Future<Map<String, dynamic>> _post(
    String path,
    Map<String, dynamic> payload,
  ) async {
    if (mounted) {
      setState(
        () => _stage = switch (path) {
          '/voice/import' => '음성 파일을 준비하고 있어요.',
          '/voice/transcribe' => '말씀하신 내용을 받아쓰고 있어요.',
          '/voice/analyze' => '말 빠르기와 쉼을 분석하고 있어요.',
          '/voice/prosody/v2/analyze' => '낱말 위치와 원본 음정을 분석하고 있어요.',
          _ => '처리 중이에요.',
        },
      );
    }
    final response = await _client
        .post(
          Uri.parse('${widget.url}$path'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(const Duration(seconds: 90));
    if (response.statusCode == 404)
      throw const FormatException('새 음성 기능을 API와 코랩에 먼저 배포해 주세요.');
    final body = jsonDecode(utf8.decode(response.bodyBytes));
    if (response.statusCode != 200)
      throw FormatException(
        body is Map && body['detail'] is String
            ? body['detail'] as String
            : '음성 처리에 실패했어요.',
      );
    if (body is! Map<String, dynamic>) throw const FormatException('서버 응답 오류');
    return body;
  }

  String _requestError(Object error, String fallback) => switch (error) {
    AppAuthenticationException() => error.toString(),
    FormatException(:final message) => message,
    _ => fallback,
  };

  String _adjustmentError(Object error) => switch (error) {
    AppAuthenticationException() => error.toString(),
    TimeoutException() =>
      '요청 시간이 길어져 목소리를 조정하지 못했어요. 원본은 그대로예요. 잠시 후 다시 시도해 주세요.',
    _ => '목소리를 조정하지 못했어요. 원본은 그대로예요. 잠시 후 다시 시도해 주세요.',
  };

  Future<void> _pickFile() async {
    if (_busy || _recording) return;
    final revision = ++_revision;
    bool imported = false;
    setState(() {
      _busy = true;
      _error = '';
      _recordingDiagnostic = '';
    });
    try {
      await _stopPlayback();
      final bytes = await _player.invokeMethod<Uint8List>('pickAudio');
      if (bytes == null || !mounted || revision != _revision) return;
      if (bytes.length > 5000000)
        throw const FormatException('5MB 이하의 파일을 선택해 주세요.');
      final body = await _post('/voice/import', {
        'audio_base64': base64Encode(bytes),
      });
      final wav = base64Decode(body['wav_base64'] as String);
      wavToPcm(wav);
      if (mounted && revision == _revision)
        setState(() {
          _original = wav;
          _pitched = null;
          _transcript = '';
          _transcriptConfirmed = false;
          _voiceMetrics = null;
          _feedbackError = '';

          _prosody = null;
          _prosodyError = '';

          imported = true;
        });
    } catch (error) {
      if (mounted && revision == _revision)
        setState(() => _error = _requestError(error, '음성 파일을 가져오지 못했어요.'));
    } finally {
      if (mounted && revision == _revision) setState(() => _busy = false);
    }
    if (mounted && revision == _revision && imported) await _transcribeOnly();
  }

  Future<void> _transcribeOnly() async {
    final wav = _original;
    if (wav == null || _busy || _recording) return;
    final revision = ++_revision;
    setState(() {
      _busy = true;
      _error = '';
      _transcript = '';
      _transcriptConfirmed = false;

      _prosody = null;
      _prosodyError = '';
      _voiceMetrics = null;
      _feedbackError = '';
    });
    try {
      final speech = await _post('/voice/transcribe', {
        'wav_base64': base64Encode(wav),
      });
      if (!mounted || revision != _revision) return;
      final transcript = speech['text'];
      if (transcript is! String ||
          transcript.trim().length < 2 ||
          transcript.trim().length > 1000) {
        throw const FormatException('받아쓴 내용을 확인하지 못했어요. 다시 녹음하거나 직접 입력해 주세요.');
      }
      setState(() {
        _transcript = transcript.trim();
      });
    } catch (error) {
      if (mounted && revision == _revision) {
        setState(
          () => _error = _requestError(
            error,
            '받아쓰기에 실패했어요. 다시 시도하거나 직접 입력해 주세요.',
          ),
        );
      }
    } finally {
      if (mounted && revision == _revision) setState(() => _busy = false);
    }
  }

  Future<void> _openTranscriptEditor() async {
    if (_original == null || _busy || _recording) return;
    await _stopPlayback();
    if (!mounted) return;
    final edited = await showModalBottomSheet<String>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      isDismissible: true,
      enableDrag: false,
      barrierColor: Colors.black54,
      backgroundColor: Colors.transparent,
      builder: (_) => _TranscriptEditBottomSheet(initialText: _transcript),
    );
    if (!mounted || edited == null) return;
    final next = edited.trim();
    if (next == _transcript) return;
    _editTranscript(next);
  }

  void _editTranscript(String value) {
    setState(() {
      _transcript = value.trim();
      _transcriptConfirmed = false;

      _prosody = null;
      _prosodyError = '';
      _voiceMetrics = null;
      _feedbackError = '';

      _error = '';
    });
  }

  Future<void> _correctVoice() async {
    final wav = _original;
    if (wav == null || _busy || _recording) return;
    final transcript = _transcript.trim();
    if (transcript.length < 2 || transcript.length > 1000) {
      setState(() => _error = '실제로 말한 내용을 2~1000자로 확인해 주세요.');
      return;
    }
    FocusManager.instance.primaryFocus?.unfocus();
    final revision = ++_revision;
    setState(() {
      _busy = true;
      _error = '';
      _transcript = transcript;
      _transcriptConfirmed = true;
      _voiceMetrics = null;
      _feedbackError = '';
      _pitched = null;
      _prosody = null;
      _prosodyError = '';
    });
    try {
      final result = await _post('/voice/prosody/v2/analyze', {
        'schema_version': 2,
        'wav_base64': base64Encode(wav),
        'transcript': _transcript,
        'language': 'ko',
        'shorten_pauses': _shortenPauses,
        'adjust_tempo': _adjustTempo,
      });
      if (!mounted || revision != _revision) return;
      final analysis = ProsodyDiagnostics.fromJson(
        result,
        transcript: _transcript,
        duration: (wav.length - 44) / 32000,
      );
      setState(() => _prosody = analysis);
    } catch (error) {
      if (mounted && revision == _revision) {
        setState(() => _prosodyError = _adjustmentError(error));
      }
    } finally {
      if (mounted && revision == _revision) setState(() => _busy = false);
    }
  }

  Future<void> _analyzeSpeaking() async {
    final wav = _original;
    if (wav == null || _transcript.isEmpty || _busy || _recording) return;
    final revision = ++_revision;
    setState(() {
      _busy = true;
      _feedbackError = '';
    });
    try {
      final response = await _post('/voice/analyze', {
        'wav_base64': base64Encode(wav),
        'transcript': _transcript,
      });
      final metrics = SpeakingMetrics.fromJson(response);
      if (mounted && revision == _revision)
        setState(() => _voiceMetrics = metrics);
    } catch (error) {
      if (mounted && revision == _revision)
        setState(
          () => _feedbackError = _requestError(
            error,
            '말하기 분석에 실패했어요. 다시 시도해 주세요.',
          ),
        );
    } finally {
      if (mounted && revision == _revision) setState(() => _busy = false);
    }
  }

  Future<void> _transform() async {
    final original = _original;
    if (original == null || _busy || _recording) return;
    final revision = ++_revision;
    await _stopPlayback();
    if (!mounted || revision != _revision) return;
    setState(() {
      _busy = true;
      _stage = '선택한 높이로 음성을 바꾸고 있어요.';
      _error = '';
    });
    try {
      final response = await _client
          .post(
            Uri.parse('${widget.url}/voice/transform'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'wav_base64': base64Encode(original),
              'semitones': _semitones,
            }),
          )
          .timeout(const Duration(seconds: 90));
      if (!mounted || revision != _revision) return;
      if (response.statusCode == 404)
        throw const FormatException('API 서버에 음정 변환 기능을 먼저 배포해 주세요.');
      final value = jsonDecode(utf8.decode(response.bodyBytes));
      if (response.statusCode != 200) {
        throw FormatException(
          value is Map && value['detail'] is String
              ? value['detail'] as String
              : '음정 변환에 실패했어요.',
        );
      }
      if (value is! Map ||
          value['wav_base64'] is! String ||
          value['semitones'] != _semitones ||
          (value['wav_base64'] as String).length > 853392)
        throw const FormatException('음성 응답 형식 오류');
      final wav = base64Decode(value['wav_base64'] as String);
      wavToPcm(wav);
      if (wav.length != original.length)
        throw const FormatException('변환된 녹음 길이 오류');
      setState(() => _pitched = wav);
    } catch (error) {
      if (mounted && revision == _revision) {
        setState(() => _error = _adjustmentError(error));
      }
    } finally {
      if (mounted && revision == _revision) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) => PopScope(
    canPop: !_recording && !_busy,
    child: Scaffold(
      backgroundColor: Colors.white,
      appBar: AppBar(
        title: const Text(
          '음성 교정',
          style: TextStyle(
            color: _vpInk,
            fontSize: 18,
            fontWeight: FontWeight.w700,
          ),
        ),
        backgroundColor: Colors.white,
        foregroundColor: _vpInk,
        elevation: 0,
        surfaceTintColor: Colors.transparent,
        shape: const Border(bottom: BorderSide(color: _vpLine)),
      ),
      body: SafeArea(
        top: false,
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 18, 20, 28),
          children: [
            const Text(
              '목소리의 억양과 음정을 다듬어요.',
              style: TextStyle(
                color: _vpInk,
                fontSize: 20,
                fontWeight: FontWeight.w700,
                height: 1.35,
              ),
            ),
            const SizedBox(height: 8),
            const Text(
              '말한 내용은 그대로 유지해요.\n받아쓴 내용을 확인한 뒤 분석을 시작하세요.',
              style: TextStyle(color: _vpMuted, height: 1.5),
            ),
            const SizedBox(height: 16),
            if (_recording) ...[
              Text(
                '녹음 중 $_seconds / 20초',
                style: const TextStyle(
                  color: _vpInk,
                  fontWeight: FontWeight.w600,
                ),
              ),
              RecordingLevelMeter(state: _levelState),
              if (_recordingDiagnostic.isNotEmpty)
                Padding(
                  padding: const EdgeInsets.only(bottom: 8),
                  child: Text(
                    _recordingDiagnostic,
                    key: const Key('recording-diagnostic-text'),
                    style: const TextStyle(color: _vpMuted, fontSize: 11),
                  ),
                ),
              ElevatedButton(
                onPressed: _finish,
                style: ElevatedButton.styleFrom(
                  backgroundColor: _vpGreen,
                  foregroundColor: Colors.white,
                  minimumSize: const Size.fromHeight(48),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(10),
                  ),
                ),
                child: const Text('녹음 완료'),
              ),
              TextButton(
                onPressed: _cancel,
                style: TextButton.styleFrom(
                  foregroundColor: _vpMuted,
                  minimumSize: const Size(48, 48),
                ),
                child: const Text('녹음 취소'),
              ),
            ] else ...[
              Row(
                children: [
                  Expanded(
                    child: TextButton.icon(
                      key: const Key('voice-record-button'),
                      onPressed: _busy ? null : _start,
                      style: TextButton.styleFrom(
                        foregroundColor: _vpInk,
                        minimumSize: const Size(48, 48),
                      ),
                      icon: const Icon(Icons.mic_none_rounded, size: 20),
                      label: Text(_original == null ? '내 목소리 녹음' : '다시 녹음'),
                    ),
                  ),
                  Container(width: 1, height: 22, color: _vpLine),
                  Expanded(
                    child: TextButton.icon(
                      key: const Key('voice-upload-button'),
                      onPressed: _busy || _recording ? null : _pickFile,
                      style: TextButton.styleFrom(
                        foregroundColor: _vpInk,
                        minimumSize: const Size(48, 48),
                      ),
                      icon: const Icon(Icons.upload_outlined, size: 20),
                      label: const Text('파일 불러오기'),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 4),
              const Center(
                child: Text(
                  'WAV · MP3 · M4A / 최대 20초',
                  style: TextStyle(color: _vpMuted, fontSize: 12),
                ),
              ),
            ],
            if (_busy)
              Padding(
                padding: const EdgeInsets.only(top: 12, bottom: 4),
                child: Column(
                  children: [
                    const LinearProgressIndicator(color: _vpGreen),
                    const SizedBox(height: 8),
                    Text(
                      _stage.isEmpty ? '녹음을 준비하고 있어요.' : _stage,
                      style: const TextStyle(color: _vpInk),
                    ),
                    if (_stage == '말씀하신 내용을 받아쓰고 있어요.')
                      const Text(
                        '첫 요청은 모델 준비로 더 걸릴 수 있어요.',
                        style: TextStyle(color: _vpMuted, fontSize: 12),
                      ),
                    if (!_recording)
                      TextButton(
                        key: const Key('cancel-voice-request'),
                        onPressed: _cancelRequest,
                        style: TextButton.styleFrom(
                          foregroundColor: _vpMuted,
                          minimumSize: const Size(48, 48),
                        ),
                        child: const Text('요청 취소'),
                      ),
                  ],
                ),
              ),
            if (_error.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 10),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(_error, style: const TextStyle(color: _vpDanger)),
                    if (!_recording && _recordingDiagnostic.isNotEmpty)
                      Padding(
                        padding: const EdgeInsets.only(top: 4),
                        child: Text(
                          _recordingDiagnostic,
                          key: const Key('recording-diagnostic-text'),
                          style: const TextStyle(color: _vpMuted, fontSize: 11),
                        ),
                      ),
                  ],
                ),
              ),
            if (_original != null) ...[
              const Divider(height: 28, color: _vpLine),
              const Text(
                '받아쓴 내용 확인',
                style: TextStyle(
                  color: _vpInk,
                  fontSize: 16,
                  fontWeight: FontWeight.w600,
                ),
              ),
              const SizedBox(height: 4),
              Row(
                children: [
                  TextButton.icon(
                    key: const Key('play-original-voice'),
                    onPressed: _busy || _recording
                        ? null
                        : () => _playing == '원본'
                            ? _stopPlayback()
                            : _play(_original!, '원본'),
                    style: TextButton.styleFrom(
                      foregroundColor: _vpInk,
                      minimumSize: const Size(48, 48),
                      padding: const EdgeInsets.symmetric(horizontal: 8),
                    ),
                    icon: Icon(
                      _playing == '원본'
                          ? Icons.stop_rounded
                          : Icons.play_arrow_outlined,
                      size: 20,
                    ),
                    label: Text(_playing == '원본' ? '재생 멈추기' : '원본 목소리'),
                  ),
                  const SizedBox(width: 8),
                  TextButton.icon(
                    key: const Key('edit-voice-transcript-button'),
                    onPressed: _busy || _recording
                        ? null
                        : _openTranscriptEditor,
                    style: TextButton.styleFrom(
                      foregroundColor: _vpInk,
                      minimumSize: const Size(48, 48),
                      padding: const EdgeInsets.symmetric(horizontal: 8),
                    ),
                    icon: const Icon(Icons.edit_outlined, size: 18),
                    label: const Text('텍스트 수정'),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Container(
                key: const Key('voice-transcript-display'),
                padding: const EdgeInsets.symmetric(vertical: 4),
                child: Text(
                  _transcript.isNotEmpty
                      ? _transcript
                      : '받아쓴 내용이 없어요. 텍스트 수정을 눌러 실제로 말한 내용을 입력해 주세요.',
                  style: TextStyle(
                    color: _transcript.isNotEmpty ? _vpInk : _vpMuted,
                    fontSize: _transcript.isNotEmpty ? 16 : 14,
                    height: 1.55,
                  ),
                ),
              ),
              const SizedBox(height: 10),
              const Text(
                '원본을 듣고 실제로 말한 내용을 확인해 주세요.',
                style: TextStyle(color: _vpMuted, fontSize: 12),
              ),
              const SizedBox(height: 14),
              ElevatedButton(
                key: const Key('confirm-voice-transcript'),
                onPressed: _busy || _recording || _transcript.length < 2
                    ? null
                    : _correctVoice,
                style: ElevatedButton.styleFrom(
                  backgroundColor: _vpGreen,
                  foregroundColor: Colors.white,
                  minimumSize: const Size.fromHeight(50),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(10),
                  ),
                ),
                child: const Text('이 내용으로 억양 분석·음성 교정'),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 4,
                children: [
                  FilterChip(
                    key: const Key('toggle-shorten-pauses'),
                    label: const Text('긴 쉼 줄이기'),
                    selected: _shortenPauses,
                    selectedColor: const Color(0xFFE6F4EA),
                    checkmarkColor: _vpGreen,
                    backgroundColor: Colors.white,
                    side: BorderSide(
                      color: _shortenPauses ? _vpGreen : _vpLine,
                    ),
                    labelStyle: TextStyle(
                      color: _shortenPauses ? _vpGreen : _vpInk,
                      fontSize: 13,
                    ),
                    materialTapTargetSize: MaterialTapTargetSize.padded,
                    onSelected: _busy || _recording
                        ? null
                        : (v) => setState(() => _shortenPauses = v),
                  ),
                  FilterChip(
                    key: const Key('toggle-adjust-tempo'),
                    label: const Text('말 빠르기 다듬기'),
                    selected: _adjustTempo,
                    selectedColor: const Color(0xFFE6F4EA),
                    checkmarkColor: _vpGreen,
                    backgroundColor: Colors.white,
                    side: BorderSide(
                      color: _adjustTempo ? _vpGreen : _vpLine,
                    ),
                    labelStyle: TextStyle(
                      color: _adjustTempo ? _vpGreen : _vpInk,
                      fontSize: 13,
                    ),
                    materialTapTargetSize: MaterialTapTargetSize.padded,
                    onSelected: _busy || _recording
                        ? null
                        : (v) => setState(() => _adjustTempo = v),
                  ),
                ],
              ),
              Center(
                child: TextButton(
                  onPressed: _busy || _recording ? null : _transcribeOnly,
                  style: TextButton.styleFrom(
                    foregroundColor: _vpMuted,
                    minimumSize: const Size(48, 48),
                  ),
                  child: const Text('같은 녹음 다시 받아쓰기'),
                ),
              ),
            ],
            if (_transcriptConfirmed && _transcript.isNotEmpty) ...[
              const SizedBox(height: 12),
              SpeakingFeedback(
                transcript: _transcript,
                metrics: _voiceMetrics,
                error: _feedbackError,
                onAnalyze: _busy || _recording ? null : _analyzeSpeaking,
              ),
              const SizedBox(height: 12),
            ],
            if (_prosody != null)
              ProsodyDiagnosticsView(
                analysis: _prosody!,
                onPlaySourceSegment: _original == null
                    ? null
                    : (s, e, label) => _playSegment(_original!, s, e, '원본 "$label"'),
                onPlayOutputSegment: _prosody?.synthesizedWav == null
                    ? null
                    : (s, e, label) => _playSegment(
                        _prosody!.synthesizedWav!,
                        s,
                        e,
                        '교정 "$label"',
                      ),
              ),
            if (_prosody?.synthesizedWav != null) ...[
              const SizedBox(height: 8),
              OutlinedButton.icon(
                onPressed: _busy || _recording
                    ? null
                    : () => _play(_prosody!.synthesizedWav!, '자동 억양 조정본'),
                icon: const Icon(Icons.graphic_eq),
                label: Text(
                  _prosody!.hasTimeChange
                      ? '교정된 음성 듣기 (${_prosody!.duration.toStringAsFixed(1)}초 → ${_prosody!.outputDuration.toStringAsFixed(1)}초)'
                      : '자동 억양 조정 음성 듣기',
                ),
              ),
            ],
            if (_prosodyError.isNotEmpty) ...[
              const SizedBox(height: 8),
              const Text(
                '지금은 목소리를 조정하지 못했어요.',
                style: TextStyle(fontWeight: FontWeight.bold, color: _vpInk),
              ),
              Text(_prosodyError, style: const TextStyle(color: _vpDanger)),
            ],
            if (_playing.isNotEmpty && _playing != '원본')
              TextButton(
                onPressed: _stopPlayback,
                style: TextButton.styleFrom(
                  foregroundColor: _vpInk,
                  minimumSize: const Size(48, 48),
                ),
                child: Text('$_playing 재생 중 · 멈추기'),
              ),
            const Divider(height: 28, color: _vpLine),
            ExpansionTile(
              tilePadding: EdgeInsets.zero,
              childrenPadding: const EdgeInsets.only(bottom: 12),
              shape: const Border(),
              collapsedShape: const Border(),
              title: const Text(
                '음정 직접 조절',
                style: TextStyle(
                  color: _vpInk,
                  fontSize: 15,
                  fontWeight: FontWeight.w600,
                ),
              ),
              subtitle: const Text(
                '원래 목소리 높이를 -4~+4반음 조절해요.',
                style: TextStyle(color: _vpMuted, fontSize: 12),
              ),
              children: [
                Text(
                  '음정: ${_semitones > 0 ? '+' : ''}$_semitones반음 (${_semitones == 0
                      ? '원래 높이'
                      : _semitones > 0
                      ? '더 높게'
                      : '더 낮게'})',
                ),
                Slider(
                  value: _semitones.toDouble(),
                  min: -4,
                  max: 4,
                  divisions: 8,
                  activeColor: _vpGreen,
                  label: '$_semitones반음',
                  onChanged: _busy || _recording
                      ? null
                      : (v) {
                          unawaited(_stopPlayback());
                          setState(() {
                            _semitones = v.round();
                            _pitched = null;
                          });
                        },
                ),
                ElevatedButton(
                  onPressed: _original == null || _busy || _recording
                      ? null
                      : _transform,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: _vpGreen,
                    foregroundColor: Colors.white,
                    minimumSize: const Size.fromHeight(48),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(10),
                    ),
                  ),
                  child: Text(_busy ? '처리 중…' : '선택한 음정으로 변환'),
                ),
                const SizedBox(height: 8),
                OutlinedButton.icon(
                  onPressed: _pitched == null || _busy || _recording
                      ? null
                      : () => _play(_pitched!, '음정 조절본'),
                  icon: const Icon(Icons.play_arrow),
                  label: const Text('음정 조절 음성 듣기'),
                ),
              ],
            ),
          ],
        ),
      ),
    ),
  );
}

class _TranscriptEditBottomSheet extends StatefulWidget {
  const _TranscriptEditBottomSheet({required this.initialText});

  final String initialText;

  @override
  State<_TranscriptEditBottomSheet> createState() =>
      _TranscriptEditBottomSheetState();
}

class _TranscriptEditBottomSheetState extends State<_TranscriptEditBottomSheet>
    with SingleTickerProviderStateMixin {
  late final TextEditingController _controller = TextEditingController(
    text: widget.initialText,
  );
  late final AnimationController _springController;
  Animation<double>? _springAnimation;
  double _dragOffset = 0;
  double _dragStartY = 0;
  String _error = '';

  @override
  void initState() {
    super.initState();
    _springController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 180),
    )..addListener(() {
        if (_springAnimation != null && mounted) {
          setState(() => _dragOffset = _springAnimation!.value);
        }
      });
  }

  @override
  void dispose() {
    _springController.dispose();
    _controller.dispose();
    super.dispose();
  }

  void _onDragStart(DragStartDetails details) {
    _springController.stop();
    _dragStartY = details.globalPosition.dy - _dragOffset;
  }

  void _onDragUpdate(DragUpdateDetails details) {
    setState(() {
      _dragOffset = math.max(0.0, details.globalPosition.dy - _dragStartY);
    });
  }

  void _onDragEnd(DragEndDetails details) {
    final sheetHeight = context.size?.height ?? 360.0;
    final threshold = math.min(90.0, sheetHeight * 0.25);
    final velocity = details.primaryVelocity ?? 0;
    if (_dragOffset > threshold || velocity > 500) {
      Navigator.of(context).pop();
      return;
    }
    _springAnimation = Tween<double>(
      begin: _dragOffset,
      end: 0,
    ).animate(CurvedAnimation(parent: _springController, curve: Curves.easeOut));
    _springController.forward(from: 0);
  }

  void _apply() {
    final trimmed = _controller.text.trim();
    if (trimmed.isEmpty || trimmed.length < 2) {
      setState(() => _error = '실제로 말한 내용을 2자 이상 입력해 주세요.');
      return;
    }
    if (trimmed.length > 1000) {
      setState(() => _error = '받아쓴 내용은 1000자 이하로 입력해 주세요.');
      return;
    }
    Navigator.of(context).pop(trimmed);
  }

  @override
  Widget build(BuildContext context) {
    final viewInsets = MediaQuery.viewInsetsOf(context).bottom;
    final availableHeight = math.max(
      260.0,
      MediaQuery.sizeOf(context).height - viewInsets,
    );
    return Padding(
      padding: EdgeInsets.only(bottom: viewInsets),
      child: ConstrainedBox(
        constraints: BoxConstraints(maxHeight: availableHeight * 0.85),
        child: Transform.translate(
          offset: Offset(0, _dragOffset),
          child: Material(
            color: Colors.white,
            borderRadius: const BorderRadius.vertical(top: Radius.circular(20)),
            clipBehavior: Clip.antiAlias,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                GestureDetector(
                  key: const Key('transcript-edit-drag-header'),
                  behavior: HitTestBehavior.opaque,
                  dragStartBehavior: DragStartBehavior.down,
                  onVerticalDragStart: _onDragStart,
                  onVerticalDragUpdate: _onDragUpdate,
                  onVerticalDragEnd: _onDragEnd,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const SizedBox(height: 10),
                      Center(
                        child: Container(
                          key: const Key('transcript-edit-drag-handle'),
                          width: 40,
                          height: 4,
                          decoration: BoxDecoration(
                            color: const Color(0xFFD0D5DD),
                            borderRadius: BorderRadius.circular(2),
                          ),
                        ),
                      ),
                      const Padding(
                        padding: EdgeInsets.fromLTRB(20, 14, 20, 12),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              '텍스트 수정',
                              style: TextStyle(
                                color: _vpInk,
                                fontSize: 20,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                            SizedBox(height: 4),
                            Text(
                              '실제로 말한 내용과 다른 부분만 고쳐 주세요.',
                              style: TextStyle(color: _vpMuted, fontSize: 13),
                            ),
                          ],
                        ),
                      ),
                      const Divider(height: 1, color: _vpLine),
                    ],
                  ),
                ),
                Flexible(
                  child: SafeArea(
                    top: false,
                    child: SingleChildScrollView(
                      padding: const EdgeInsets.fromLTRB(20, 16, 20, 20),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          TextField(
                            key: const Key('voice-transcript-input'),
                            controller: _controller,
                            minLines: 3,
                            maxLines: 6,
                            maxLength: 1000,
                            onChanged: (_) => setState(() => _error = ''),
                            decoration: InputDecoration(
                              hintText: '실제로 말한 내용을 입력해 주세요.',
                              counterText: '',
                              filled: true,
                              fillColor: Colors.white,
                              border: OutlineInputBorder(
                                borderRadius: BorderRadius.circular(10),
                                borderSide: const BorderSide(color: _vpLine),
                              ),
                              enabledBorder: OutlineInputBorder(
                                borderRadius: BorderRadius.circular(10),
                                borderSide: const BorderSide(color: _vpLine),
                              ),
                              focusedBorder: OutlineInputBorder(
                                borderRadius: BorderRadius.circular(10),
                                borderSide: const BorderSide(
                                  color: _vpGreen,
                                  width: 1.5,
                                ),
                              ),
                            ),
                          ),
                          const SizedBox(height: 8),
                          Align(
                            alignment: Alignment.centerRight,
                            child: Text(
                              '${_controller.text.characters.length} / 1000',
                              key: const Key('transcript-edit-counter'),
                              style: const TextStyle(
                                color: _vpMuted,
                                fontSize: 12,
                              ),
                            ),
                          ),
                          if (_error.isNotEmpty)
                            Padding(
                              padding: const EdgeInsets.only(top: 6),
                              child: Text(
                                _error,
                                style: const TextStyle(
                                  color: _vpDanger,
                                  fontSize: 13,
                                ),
                              ),
                            ),
                          const SizedBox(height: 14),
                          Row(
                            children: [
                              TextButton(
                                key: const Key('cancel-transcript-edit'),
                                onPressed: () => Navigator.of(context).pop(),
                                style: TextButton.styleFrom(
                                  foregroundColor: _vpInk,
                                  minimumSize: const Size(64, 48),
                                ),
                                child: const Text('취소'),
                              ),
                              const SizedBox(width: 12),
                              Expanded(
                                child: ElevatedButton(
                                  key: const Key('apply-transcript-edit'),
                                  onPressed: _apply,
                                  style: ElevatedButton.styleFrom(
                                    backgroundColor: _vpGreen,
                                    foregroundColor: Colors.white,
                                    minimumSize: const Size.fromHeight(48),
                                    shape: RoundedRectangleBorder(
                                      borderRadius: BorderRadius.circular(10),
                                    ),
                                  ),
                                  child: const Text('수정 적용'),
                                ),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
