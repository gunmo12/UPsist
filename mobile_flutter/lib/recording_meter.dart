import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';

const _meterInk = Color(0xFF171717);
const _meterMuted = Color(0xFF777777);
const _meterGreen = Color(0xFF176B3A);
const _meterLine = Color(0xFFE9E9E9);
const _meterDanger = Color(0xFFB42318);

/// Represents an active microphone/audio-input ownership lease acquired via
/// [SharedRecorderGate.tryAcquire]. Call [release] once native audio capture
/// has actually stopped/cleaned up.
class SharedAudioLease {
  SharedAudioLease._();

  bool _released = false;

  void release() {
    if (_released) return;
    _released = true;
    SharedRecorderGate._releaseLease();
  }
}

/// Process-wide guard tracking unresolved native recorder operations/cleanup
/// (e.g. hung startStream/stop or deferred cancel/dispose) and active audio
/// input ownership so speech_to_text and AudioRecorder paths cannot bypass
/// pending cleanup across sessions, screen re-entry, or TOCTOU await windows.
class SharedRecorderGate {
  static int _pendingCleanupCount = 0;
  static int _activeLeaseCount = 0;
  static int _quarantinedCount = 0;

  static bool get isQuarantined => _quarantinedCount > 0;
  static bool get isBlocked =>
      _pendingCleanupCount > 0 || _quarantinedCount > 0;
  static bool get isBusy =>
      _pendingCleanupCount > 0 ||
      _activeLeaseCount > 0 ||
      _quarantinedCount > 0;

  static const String blockedMessage =
      '이전 녹음 장치 정리가 아직 끝나지 않아 새 녹음을 시작할 수 없어요. 잠시 후 다시 시도하거나, 계속되면 앱을 다시 실행해 주세요.';

  static SharedAudioLease? tryAcquire() {
    if (_pendingCleanupCount > 0 ||
        _activeLeaseCount > 0 ||
        _quarantinedCount > 0) {
      return null;
    }
    _activeLeaseCount++;
    return SharedAudioLease._();
  }

  static void _releaseLease() {
    if (_activeLeaseCount > 0) _activeLeaseCount--;
  }

  static void markCleanupPending() {
    _pendingCleanupCount++;
  }

  static void markCleanupSettled() {
    if (_pendingCleanupCount > 0) _pendingCleanupCount--;
  }

  static void markQuarantined() {
    _quarantinedCount++;
  }

  @visibleForTesting
  static void resetForTesting() {
    _pendingCleanupCount = 0;
    _activeLeaseCount = 0;
    _quarantinedCount = 0;
  }
}

/// Coordinates [SharedAudioLease] ownership and serialized native
/// start/stop/cancel/dispose transitions for a single audio input plugin
/// instance (e.g. [AudioRecorder] or SpeechToText).
class NativeAudioLifecycle {
  NativeAudioLifecycle({
    required Future<void> Function() onCancel,
    Future<void> Function()? onDispose,
  }) : _onCancel = onCancel,
       _onDispose = onDispose;

  final Future<void> Function() _onCancel;
  final Future<void> Function()? _onDispose;

  int _generation = 0;
  SharedAudioLease? _lease;
  Future<void>? _startFuture;
  Future<void>? _terminationFuture;
  Future<void>? _disposeFuture;
  bool _disposed = false;
  bool _quarantined = false;

  bool get isQuarantined => _quarantined;

  bool get hasActiveWork =>
      _lease != null ||
      _startFuture != null ||
      _terminationFuture != null ||
      _disposeFuture != null ||
      _quarantined;

  void _enterQuarantine() {
    if (_quarantined) return;
    _quarantined = true;
    SharedRecorderGate.markQuarantined();
  }

  /// Acquires a [SharedAudioLease] atomically before invoking [startAction].
  /// Returns `null` if disposed, quarantined, if the global gate is busy, or
  /// if this start was superseded/cancelled before [startAction] settled.
  Future<T?> start<T>(Future<T> Function() startAction) async {
    if (_disposed || _quarantined) return null;
    final lease = SharedRecorderGate.tryAcquire();
    if (lease == null) return null;
    final gen = ++_generation;
    _lease = lease;
    final rawFuture = Future<T>.sync(startAction);
    final trackedStart = rawFuture.then<void>((_) {}, onError: (_) {});
    _startFuture = trackedStart;
    try {
      final value = await rawFuture;
      if (identical(_startFuture, trackedStart)) {
        _startFuture = null;
      }
      if (_disposed || _quarantined || gen != _generation) {
        await _ensureTerminatedFor(lease);
        return null;
      }
      return value;
    } catch (_) {
      if (identical(_startFuture, trackedStart)) {
        _startFuture = null;
      }
      await _ensureTerminatedFor(lease);
      rethrow;
    }
  }

  /// Releases the current lease only when no start/stop/cancel/dispose
  /// operation is currently in flight and this lifecycle is not quarantined.
  void releaseIfIdle() {
    if (_quarantined ||
        _startFuture != null ||
        _terminationFuture != null ||
        _disposeFuture != null) {
      return;
    }
    final lease = _lease;
    _lease = null;
    lease?.release();
  }

  /// Runs [stopAction] while holding the active lease until [stopAction]
  /// succeeds, serializing behind any pending start and quarantining shared
  /// protection if [stopAction] fails.
  Future<void> stop(Future<void> Function() stopAction) async {
    if (_quarantined) {
      throw StateError('audio_lifecycle_quarantined');
    }
    final existing = _disposeFuture ?? _terminationFuture;
    if (existing != null) {
      await existing;
      if (_quarantined) {
        throw StateError('audio_lifecycle_quarantined');
      }
      return;
    }
    final lease = _lease;
    final pendingStart = _startFuture;
    if (lease == null && pendingStart == null) {
      return;
    }
    _generation++;
    _lease = null;
    var succeeded = false;
    final stopFuture = () async {
      if (pendingStart != null) {
        await pendingStart;
      }
      if (_quarantined) {
        throw StateError('audio_lifecycle_quarantined');
      }
      try {
        await Future<void>.sync(stopAction);
        succeeded = true;
      } catch (_) {
        _enterQuarantine();
        rethrow;
      }
    }();
    final trackedStop = stopFuture.then<void>((_) {}, onError: (_) {});
    _terminationFuture = trackedStop;
    try {
      await stopFuture;
    } finally {
      if (identical(_terminationFuture, trackedStop)) {
        _terminationFuture = null;
      }
      if (succeeded && !_quarantined) {
        lease?.release();
      }
    }
  }

  /// Cancels active or pending-start native audio work once, without invoking
  /// [onCancel] when already quarantined or when ownership never started.
  Future<void> cancel() {
    _generation++;
    if (_quarantined) {
      return Future<void>.value();
    }
    final existing = _disposeFuture ?? _terminationFuture;
    if (existing != null) {
      final lease = _lease;
      _lease = null;
      if (lease != null) {
        return existing.whenComplete(() {
          if (!_quarantined) lease.release();
        });
      }
      return existing;
    }
    final lease = _lease;
    final pendingStart = _startFuture;
    if (lease == null && pendingStart == null) {
      return Future<void>.value();
    }
    _lease = null;
    return _scheduleCancel(pendingStart, lease);
  }

  /// Serializes native cleanup on widget dispose, holding
  /// [SharedRecorderGate.markCleanupPending] across active cleanup and keeping
  /// quarantine protection active if termination/dispose fails.
  Future<void> dispose() {
    _disposed = true;
    _generation++;
    final existingDispose = _disposeFuture;
    if (existingDispose != null) return existingDispose;
    if (_quarantined) {
      final quarantinedDispose = Future<void>.value();
      _disposeFuture = quarantinedDispose;
      return quarantinedDispose;
    }
    final lease = _lease;
    _lease = null;
    final pendingStart = _startFuture;
    final pendingTermination = _terminationFuture;
    final hasActiveCleanup =
        lease != null || pendingStart != null || pendingTermination != null;
    final disposeFn = _onDispose;
    if (disposeFn == null) {
      if (!hasActiveCleanup) {
        final idleDispose = Future<void>.value();
        _disposeFuture = idleDispose;
        return idleDispose;
      }
      SharedRecorderGate.markCleanupPending();
      late final Future<void> cleanupFuture;
      var succeeded = false;
      cleanupFuture = (() async {
        if (pendingTermination != null) {
          await pendingTermination;
          succeeded = !_quarantined;
        } else {
          if (pendingStart != null) {
            await pendingStart;
          }
          if (_quarantined) return;
          try {
            await _onCancel();
            succeeded = true;
          } catch (_) {
            _enterQuarantine();
          }
        }
      })().whenComplete(() {
        if (identical(_terminationFuture, cleanupFuture)) {
          _terminationFuture = null;
        }
        if (succeeded && !_quarantined) {
          lease?.release();
        }
        SharedRecorderGate.markCleanupSettled();
      });
      _disposeFuture = cleanupFuture;
      _terminationFuture ??= cleanupFuture;
      return cleanupFuture;
    }

    if (hasActiveCleanup) {
      SharedRecorderGate.markCleanupPending();
    }
    late final Future<void> disposeFuture;
    var succeeded = false;
    disposeFuture = (() async {
      if (pendingStart != null) {
        await pendingStart;
      }
      if (pendingTermination != null) {
        await pendingTermination;
      }
      if (_quarantined) return;
      try {
        await disposeFn();
        succeeded = true;
      } catch (_) {
        if (hasActiveCleanup) {
          _enterQuarantine();
        }
      }
    })().whenComplete(() {
      if (succeeded && !_quarantined) {
        lease?.release();
      }
      if (hasActiveCleanup) {
        SharedRecorderGate.markCleanupSettled();
      }
    });
    _disposeFuture = disposeFuture;
    return disposeFuture;
  }

  Future<void> _ensureTerminatedFor(SharedAudioLease lease) {
    if (identical(_lease, lease)) {
      _lease = null;
    }
    if (_quarantined) {
      return Future<void>.value();
    }
    final existing = _disposeFuture ?? _terminationFuture;
    if (existing != null) {
      return existing.whenComplete(() {
        if (!_quarantined) lease.release();
      });
    }
    return _scheduleCancel(null, lease);
  }

  Future<void> _scheduleCancel(
    Future<void>? pendingStart,
    SharedAudioLease? lease,
  ) {
    late final Future<void> cancelFuture;
    var succeeded = false;
    cancelFuture = (() async {
      if (pendingStart != null) {
        await pendingStart;
      }
      if (_quarantined) return;
      try {
        await _onCancel();
        succeeded = true;
      } catch (_) {
        _enterQuarantine();
      }
    })().whenComplete(() {
      if (identical(_terminationFuture, cancelFuture)) {
        _terminationFuture = null;
      }
      if (succeeded && !_quarantined) {
        lease?.release();
      }
    });
    _terminationFuture = cancelFuture;
    return cancelFuture;
  }
}

enum RecordingLevelStatus {
  checking,
  normal,
  noData,
  noInput,
  tooQuiet,
  clipping,
  paused,
}

@immutable
class RecordingLevelState {
  const RecordingLevelState({
    required this.level,
    required this.status,
    required this.message,
  });

  final double level;
  final RecordingLevelStatus status;
  final String message;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is RecordingLevelState &&
          other.level == level &&
          other.status == status &&
          other.message == message;

  @override
  int get hashCode => Object.hash(level, status, message);
}

/// Analyzes 16kHz mono PCM16 recording chunks into smoothed visual levels and
/// sustained-condition guidance without making momentary jitter warnings.
class RecordingLevelTracker {
  static const int sampleRate = 16000;
  static const int samplesPerFrame = 1600; // 100ms
  static const int bytesPerFrame = samplesPerFrame * 2;
  static const int _clipRawThreshold = 31457; // ~0.96 full scale

  static const initialState = RecordingLevelState(
    level: 0.0,
    status: RecordingLevelStatus.checking,
    message: '입력 음량 확인 중',
  );

  final List<int> _pendingBytes = <int>[];
  final List<bool> _recentClipping = <bool>[];
  int _frameCount = 0;
  int _receivedBytes = 0;
  int _silentFrames = 0;
  int _quietFrames = 0;
  bool _clippingActive = false;
  double _smoothedLevel = 0.0;
  double _maxRms = 0.0;
  double _maxPeak = 0.0;
  RecordingLevelState _current = initialState;

  RecordingLevelState get current => _current;
  int get receivedBytes => _receivedBytes;
  double get maxRms => _maxRms;
  double get maxPeak => _maxPeak;
  bool get hasNonZeroSample => _maxPeak > 0.0;

  void reset() {
    _pendingBytes.clear();
    _recentClipping.clear();
    _frameCount = 0;
    _receivedBytes = 0;
    _silentFrames = 0;
    _quietFrames = 0;
    _clippingActive = false;
    _smoothedLevel = 0.0;
    _maxRms = 0.0;
    _maxPeak = 0.0;
    _current = initialState;
  }

  /// Marks that no PCM chunks arrived within the startup timeout window.
  RecordingLevelState markNoDataTimeout() {
    _current = const RecordingLevelState(
      level: 0.0,
      status: RecordingLevelStatus.noData,
      message: '마이크에서 오디오 데이터가 들어오지 않아요. 입력 장치·권한을 확인해 주세요.',
    );
    return _current;
  }

  /// Marks that the platform recorder paused capture (e.g. audio focus loss).
  RecordingLevelState markPaused() {
    _current = const RecordingLevelState(
      level: 0.0,
      status: RecordingLevelStatus.paused,
      message: '오디오 포커스 전환으로 녹음이 일시 정지됐어요. 다시 녹음해 주세요.',
    );
    return _current;
  }

  /// Feeds raw PCM16 bytes. Returns a new state when >=1 100ms frame completes.
  RecordingLevelState? addPcmChunk(Uint8List chunk) {
    if (chunk.isEmpty) return null;
    _receivedBytes += chunk.length;
    _pendingBytes.addAll(chunk);
    var updated = false;
    while (_pendingBytes.length >= bytesPerFrame) {
      final frame = Uint8List.fromList(_pendingBytes.sublist(0, bytesPerFrame));
      _pendingBytes.removeRange(0, bytesPerFrame);
      _processFrame(frame);
      updated = true;
    }
    return updated ? _current : null;
  }

  void _processFrame(Uint8List frameBytes) {
    final data = ByteData.sublistView(frameBytes);
    var sum = 0.0;
    var peak = 0.0;
    var clippedSamples = 0;
    final samples = List<double>.filled(samplesPerFrame, 0.0, growable: false);

    for (var i = 0; i < samplesPerFrame; i++) {
      final raw = data.getInt16(i * 2, Endian.little);
      final absRaw = raw.abs();
      if (absRaw >= _clipRawThreshold) clippedSamples++;
      final norm = raw / 32768.0;
      samples[i] = norm;
      sum += norm;
      final absNorm = norm.abs();
      if (absNorm > peak) peak = absNorm;
    }

    final mean = sum / samplesPerFrame;
    var sqSum = 0.0;
    for (var i = 0; i < samplesPerFrame; i++) {
      final centered = samples[i] - mean;
      sqSum += centered * centered;
    }
    final rms = math.sqrt(sqSum / samplesPerFrame);
    if (rms > _maxRms) _maxRms = rms;
    if (peak > _maxPeak) _maxPeak = peak;
    _frameCount++;

    final rawLevel = rms < 0.001
        ? 0.0
        : math.min(1.0, math.sqrt(rms / 0.25)).toDouble();
    _smoothedLevel = _smoothedLevel * 0.55 + rawLevel * 0.45;
    if (_smoothedLevel < 0.005) _smoothedLevel = 0.0;

    final isFrameClipping =
        peak >= 0.96 || (clippedSamples / samplesPerFrame) >= 0.01;
    _recentClipping.add(isFrameClipping);
    if (_recentClipping.length > 10) {
      _recentClipping.removeAt(0);
    }
    final clipCount = _recentClipping.where((c) => c).length;
    if (clipCount >= 5) {
      _clippingActive = true;
    } else if (clipCount <= 1) {
      _clippingActive = false;
    }

    if (rms < 0.0015) {
      _silentFrames++;
    } else if (rms >= 0.0025) {
      _silentFrames = 0;
    }

    if (rms < 0.008) {
      _quietFrames++;
    } else if (rms >= 0.012) {
      _quietFrames = 0;
    }

    final RecordingLevelStatus status;
    final String message;
    if (_clippingActive) {
      status = RecordingLevelStatus.clipping;
      message = '입력이 너무 커요. 마이크와 거리를 조금 두어 주세요.';
    } else if (_silentFrames >= 15) {
      status = RecordingLevelStatus.noInput;
      message = '마이크 입력이 감지되지 않아요. 마이크 연결과 권한을 확인해 주세요.';
    } else if (_quietFrames >= 18) {
      status = RecordingLevelStatus.tooQuiet;
      message = '목소리가 계속 작게 들어가고 있어요. 마이크에 조금 더 가까이 말해 주세요.';
    } else if (_frameCount < 5 && rms < 0.012) {
      status = RecordingLevelStatus.checking;
      message = '입력 음량 확인 중';
    } else {
      status = RecordingLevelStatus.normal;
      message = '입력 음량이 감지되고 있어요.';
    }

    _current = RecordingLevelState(
      level: _smoothedLevel.clamp(0.0, 1.0),
      status: status,
      message: message,
    );
  }
}

class RecordingLevelMeter extends StatelessWidget {
  const RecordingLevelMeter({super.key, required this.state});

  final RecordingLevelState state;

  @override
  Widget build(BuildContext context) {
    final barColor = switch (state.status) {
      RecordingLevelStatus.clipping => _meterDanger,
      RecordingLevelStatus.normal => _meterGreen,
      _ => _meterMuted,
    };
    final messageColor = switch (state.status) {
      RecordingLevelStatus.clipping ||
      RecordingLevelStatus.noData => _meterDanger,
      RecordingLevelStatus.noInput ||
      RecordingLevelStatus.tooQuiet ||
      RecordingLevelStatus.paused => _meterInk,
      _ => _meterMuted,
    };

    return Padding(
      padding: const EdgeInsets.only(top: 8, bottom: 10),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Text(
                '입력 음량',
                style: TextStyle(
                  color: _meterMuted,
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(
                    key: const Key('recording-level-bar'),
                    value: state.level,
                    minHeight: 6,
                    backgroundColor: _meterLine,
                    valueColor: AlwaysStoppedAnimation<Color>(barColor),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            state.message,
            key: const Key('recording-level-message'),
            style: TextStyle(color: messageColor, fontSize: 12, height: 1.4),
          ),
        ],
      ),
    );
  }
}
