import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'app_auth.dart';
import 'recording_meter.dart';
import 'package:record/record.dart';

Uint8List pcmToWav(Uint8List pcm) {
  final out = Uint8List(44 + pcm.length);
  final header = ByteData.sublistView(out);
  void label(int offset, String value) =>
      out.setRange(offset, offset + value.length, ascii.encode(value));
  label(0, 'RIFF');
  header.setUint32(4, 36 + pcm.length, Endian.little);
  label(8, 'WAVE');
  label(12, 'fmt ');
  header.setUint32(16, 16, Endian.little);
  header.setUint16(20, 1, Endian.little);
  header.setUint16(22, 1, Endian.little);
  header.setUint32(24, 16000, Endian.little);
  header.setUint32(28, 32000, Endian.little);
  header.setUint16(32, 2, Endian.little);
  header.setUint16(34, 16, Endian.little);
  label(36, 'data');
  header.setUint32(40, pcm.length, Endian.little);
  out.setRange(44, out.length, pcm);
  return out;
}

class VoicePracticePage extends StatefulWidget {
  const VoicePracticePage({
    super.key,
    required this.url,
    required this.original,
    required this.corrected,
    this.recorder,
  });
  final String url, original, corrected;
  final AudioRecorder? recorder;
  @override
  State<VoicePracticePage> createState() => _VoicePracticePageState();
}

class _VoicePracticePageState extends State<VoicePracticePage>
    with WidgetsBindingObserver {
  late final _recorder = widget.recorder ?? AudioRecorder();
  final _client = FirebaseAuthClient();
  final _pcm = BytesBuilder(copy: true);
  late final _original = TextEditingController(text: widget.original);
  late final _corrected = TextEditingController(text: widget.corrected);
  StreamSubscription<Uint8List>? _subscription;
  Timer? _timer;
  Completer<void>? _done;
  late final NativeAudioLifecycle _recorderLifecycle = NativeAudioLifecycle(
    onCancel: () => _recorder.cancel(),
    onDispose: () => _recorder.dispose(),
  );
  Map<String, dynamic>? _first, _second;
  bool _busy = false, _recording = false, _practice = false;
  bool _collecting = false;
  String _error = '', _readText = '';
  int _seconds = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _timer?.cancel();
    _collecting = false;
    if (!(_done?.isCompleted ?? true)) _done!.complete();
    unawaited(_subscription?.cancel());
    unawaited(_recorderLifecycle.dispose());
    _client.close();
    _pcm.clear();
    _original.dispose();
    _corrected.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed && _recording) unawaited(_cancel());
  }

  Future<void> _cancel() async {
    if (!_recording) return;
    _timer?.cancel();
    _collecting = false;
    setState(() {
      _recording = false;
      _busy = true;
    });
    try {
      await _recorderLifecycle.cancel();
      await _subscription?.cancel();
    } catch (_) {
      /* Always discard local audio even when the plugin fails. */
    } finally {
      _collecting = false;
      _pcm.clear();
      if (mounted)
        setState(() {
          _busy = false;
          _error = _recorderLifecycle.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : '녹음을 취소했습니다. 다시 녹음해 주세요.';
        });
    }
  }

  Future<void> _start(bool practice) async {
    if (_busy || _recording) return;
    if (SharedRecorderGate.isBusy) {
      setState(() => _error = SharedRecorderGate.blockedMessage);
      return;
    }
    final words = (practice ? _corrected : _original).text.trim();
    if (words.length < 2 || words.length > 1000) {
      setState(() => _error = '읽을 문장을 2~1000자로 확인해 주세요.');
      return;
    }
    setState(() {
      _busy = true;
      _error = '';
    });
    try {
      if (!await _recorder.hasPermission()) throw Exception('마이크 권한을 허용해 주세요.');
      if (!mounted) return;
      final stream = await _recorderLifecycle.start(() {
        _pcm.clear();
        _done = Completer<void>();
        _readText = words;
        _practice = practice;
        return _recorder.startStream(
          const RecordConfig(
            encoder: AudioEncoder.pcm16bits,
            sampleRate: 16000,
            numChannels: 1,
          ),
        );
      });
      if (!mounted) return;
      if (stream == null) {
        if (SharedRecorderGate.isBusy) {
          setState(() => _error = SharedRecorderGate.blockedMessage);
        }
        return;
      }
      if (WidgetsBinding.instance.lifecycleState != AppLifecycleState.resumed) {
        await _recorderLifecycle.cancel();
        return;
      }
      setState(() {
        _recording = true;
        _seconds = 0;
      });
      _collecting = true;
      _subscription = stream.listen(
        (chunk) {
          if (!_collecting) return;
          final space = 640000 - _pcm.length;
          if (space > 0)
            _pcm.add(chunk.length <= space ? chunk : chunk.sublist(0, space));
          if (_pcm.length >= 640000) unawaited(_finish());
        },
        onError: (Object error) {
          unawaited(_cancel());
        },
        onDone: () {
          if (!(_done?.isCompleted ?? true)) _done!.complete();
        },
      );
      _timer = Timer.periodic(const Duration(seconds: 1), (_) {
        if (!mounted || !_recording) return;
        setState(() => _seconds++);
        if (_seconds >= 20) unawaited(_finish());
      });
    } catch (_) {
      _collecting = false;
      _pcm.clear();
      _timer?.cancel();
      if (mounted)
        setState(() {
          _recording = false;
          _error = '녹음을 시작하지 못했습니다. 마이크 권한을 확인해 주세요.';
        });
    } finally {
      if (mounted && !_recording) setState(() => _busy = false);
    }
    if (mounted && _recording) setState(() => _busy = false);
  }

  Future<void> _finish() async {
    if (!_recording) return;
    _timer?.cancel();
    setState(() {
      _recording = false;
      _busy = true;
    });
    try {
      // Drain buffered PCM until stop closes the stream, without exceeding 20 seconds.
      await _recorderLifecycle.stop(() async {
        await _recorder.stop();
      });
      if (!mounted) return;
      await _done?.future.timeout(const Duration(seconds: 3));
      _collecting = false;
      await _subscription?.cancel();
      final pcm = _pcm.takeBytes();
      if (pcm.length < 32000) throw const FormatException('1초 이상 녹음해 주세요.');
      final response = await _client
          .post(
            Uri.parse('${widget.url}/voice/analyze'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'wav_base64': base64Encode(pcmToWav(pcm)),
              'transcript': _readText,
            }),
          )
          .timeout(const Duration(seconds: 90));
      if (!mounted) return;
      final value = jsonDecode(utf8.decode(response.bodyBytes));
      if (response.statusCode != 200)
        throw FormatException(
          value is Map && value['detail'] is String
              ? value['detail'] as String
              : '음성 분석 실패',
        );
      if (value is! Map<String, dynamic> ||
          value['duration_seconds'] is! num ||
          value['pause_count'] is! num ||
          value['quiet_ratio'] is! num ||
          value['warnings'] is! List ||
          value['observations'] is! List)
        throw const FormatException('서버 응답 형식 오류');
      setState(() {
        if (_practice) {
          _second = value;
        } else {
          _first = value;
          _second = null;
        }
      });
    } on TimeoutException {
      if (mounted)
        setState(() => _error = '서버 응답 시간이 초과됐습니다. 잠시 후 다시 시도해 주세요.');
    } on FormatException catch (error) {
      if (mounted) setState(() => _error = error.message);
    } on AppAuthenticationException catch (error) {
      if (mounted) setState(() => _error = error.toString());
    } catch (_) {
      if (mounted)
        setState(
          () => _error = _recorderLifecycle.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : '음성 분석에 실패했습니다. 네트워크와 서버 상태를 확인해 주세요.',
        );
    } finally {
      _collecting = false;
      _pcm.clear();
      await _subscription?.cancel();
      if (mounted) setState(() => _busy = false);
    }
  }

  String _metric(Map<String, dynamic> data, String key, String unit) {
    final value = data[key];
    return value is num ? '${value.toStringAsFixed(1)}$unit' : '측정 불가';
  }

  Widget _results(String label, Map<String, dynamic> data) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(label, style: Theme.of(context).textTheme.titleLarge),
      Text('녹음 길이: ${_metric(data, "duration_seconds", "초")}'),
      Text('읽기 속도 추정: ${_metric(data, "syllables_per_second", " 한국어 음절/초")}'),
      Text('0.3초 이상 내부 저음량 구간: ${data["pause_count"]}개'),
      Text(
        '내부 저음량 비율: ${((data["quiet_ratio"] as num) * 100).toStringAsFixed(1)}%',
      ),
      Text('중앙 음높이: ${_metric(data, "pitch_median_hz", "Hz")}'),
      Text('음높이 변화 폭: ${_metric(data, "pitch_range_semitones", " 반음")}'),
      ...[...data['observations'] as List, ...data['warnings'] as List].map(
        (v) => Padding(
          padding: const EdgeInsets.only(top: 6),
          child: Text('$v', style: const TextStyle(fontSize: 13)),
        ),
      ),
      const SizedBox(height: 22),
    ],
  );

  @override
  Widget build(BuildContext context) => PopScope(
    canPop: !_recording && !_busy,
    child: Scaffold(
      appBar: AppBar(title: const Text('음성 컨설팅 · 베타')),
      body: ListView(
        padding: const EdgeInsets.all(24),
        children: [
          const Text('확인한 문장을 읽고, 교정 문장으로 다시 연습하세요. 감정·성격이나 좋고 나쁨을 판정하지 않습니다.'),
          TextField(
            controller: _original,
            enabled: !_busy && !_recording,
            maxLength: 1000,
            minLines: 2,
            maxLines: 5,
            decoration: const InputDecoration(labelText: '실제로 읽을 원문'),
            onChanged: (_) => setState(() {
              _first = null;
              _second = null;
            }),
          ),
          TextField(
            controller: _corrected,
            enabled: !_busy && !_recording,
            maxLength: 1000,
            minLines: 2,
            maxLines: 5,
            decoration: const InputDecoration(labelText: '연습할 교정 문장'),
            onChanged: (_) => setState(() => _second = null),
          ),
          if (_recording) ...[
            Text('녹음 중 $_seconds / 20초'),
            ElevatedButton(onPressed: _finish, child: const Text('녹음 완료 및 분석')),
            TextButton(onPressed: _cancel, child: const Text('취소하고 녹음 버리기')),
          ] else ...[
            ElevatedButton(
              onPressed: !_busy ? () => _start(false) : null,
              child: const Text('원문 녹음'),
            ),
            OutlinedButton(
              onPressed: !_busy && _first != null ? () => _start(true) : null,
              child: const Text('교정 문장 재녹음'),
            ),
          ],
          if (_busy)
            const Padding(
              padding: EdgeInsets.all(16),
              child: Center(child: CircularProgressIndicator()),
            ),
          if (_error.isNotEmpty)
            Text(_error, style: const TextStyle(color: Colors.red)),
          const SizedBox(height: 22),
          if (_first != null) _results('첫 녹음', _first!),
          if (_second != null) ...[
            const Text(
              '첫 녹음과 재녹음 비교',
              style: TextStyle(fontWeight: FontWeight.bold),
            ),
            Table(
              columnWidths: const {
                0: FlexColumnWidth(1.4),
                1: FlexColumnWidth(),
                2: FlexColumnWidth(),
              },
              children: [
                const TableRow(
                  children: [Text('측정'), Text('첫 녹음'), Text('재녹음')],
                ),
                ...[
                  ('속도 추정', 'syllables_per_second', '음절/초'),
                  ('내부 쉼', 'pause_count', '개'),
                  ('중앙 음높이', 'pitch_median_hz', 'Hz'),
                  ('음높이 폭', 'pitch_range_semitones', '반음'),
                ].map(
                  (m) => TableRow(
                    children: [
                      Text(m.$1),
                      Text(_metric(_first!, m.$2, m.$3)),
                      Text(_metric(_second!, m.$2, m.$3)),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 16),
            _results('재녹음', _second!),
            const Text('두 측정값을 비교해 보세요. 문장 길이가 달라질 수 있어 차이를 개선 점수로 해석하지 않습니다.'),
          ],
        ],
      ),
    ),
  );
}
