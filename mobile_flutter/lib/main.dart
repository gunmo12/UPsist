import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'voice_feature_settings.dart';
import 'package:flutter/services.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:http/http.dart' as http;
import 'package:record/record.dart';
import 'voice_practice.dart';
import 'correction_history.dart';
import 'recording_meter.dart';
import 'voice_pitch.dart';
import 'text_changes.dart';
import 'app_auth.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const UpsistApp());
}

const _ink = Color(0xFF171717);
const _muted = Color(0xFF777777);
const _green = Color(0xFF176B3A);
const _lime = Color(0xFFDDF7A8);
const _canvas = Color(0xFFFFFFFF);
const _line = Color(0xFFE9E9E9);
const _danger = Color(0xFFB42318);
const upsistAppVersion = '0.4.2-dev.2+7';

class UpsistApp extends StatelessWidget {
  const UpsistApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'UPsist',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
      useMaterial3: true,
      scaffoldBackgroundColor: _canvas,
      colorScheme: ColorScheme.fromSeed(
        seedColor: _ink,
        primary: _ink,
        surface: Colors.white,
        error: _danger,
      ),
      fontFamily: 'sans-serif',
      dividerColor: _line,
      textButtonTheme: TextButtonThemeData(
        style: TextButton.styleFrom(foregroundColor: _ink),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: _ink,
          side: const BorderSide(color: _line),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
          ),
        ),
      ),
      appBarTheme: const AppBarTheme(
        backgroundColor: _canvas,
        foregroundColor: _ink,
        elevation: 0,
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: Colors.white,
        hintStyle: const TextStyle(color: Color(0xFF929A92)),
        contentPadding: const EdgeInsets.all(16),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: _line),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: _line),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(10),
          borderSide: const BorderSide(color: _green, width: 1.5),
        ),
      ),
      elevatedButtonTheme: ElevatedButtonThemeData(
        style: ElevatedButton.styleFrom(
          backgroundColor: _green,
          foregroundColor: Colors.white,
          minimumSize: const Size.fromHeight(50),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
          ),
          textStyle: const TextStyle(
            fontWeight: FontWeight.w600,
            fontFamily: 'sans-serif',
          ),
        ),
      ),
    ),
    home: const UpsistHome(),
  );
}

@immutable
class ServerSettings {
  const ServerSettings({this.serverUrl = upsistApiOrigin});

  final String serverUrl;
}

@immutable
class RewriteResult {
  const RewriteResult({required this.corrected, required this.reason});

  final String corrected;
  final String reason;
}

@immutable
class EvaluationResult {
  const EvaluationResult({
    required this.score,
    required this.summary,
    required this.strengths,
    required this.suggestions,
    required this.rubric,
  });
  final int score;
  final String summary;
  final List<String> strengths, suggestions;
  final Map<String, int> rubric;

  factory EvaluationResult.fromJson(Map<String, dynamic> data) {
    const limits = {
      'politeness': 30,
      'clarity': 30,
      'naturalness': 20,
      'context_fit': 20,
    };
    final rubric = <String, int>{};
    for (final entry in limits.entries) {
      final value = data[entry.key];
      if (value is! int || value < 0 || value > entry.value) {
        throw const UpsistApiException('평가 점수 형식이 올바르지 않아요.');
      }
      rubric[entry.key] = value;
    }
    final score = data['score'];
    if (score is! int ||
        score != rubric.values.reduce((a, b) => a + b) ||
        data['summary'] is! String ||
        (data['summary'] as String).trim().isEmpty) {
      throw const UpsistApiException('평가 점수 합계가 올바르지 않아요.');
    }
    List<String> lines(String key, {bool required = false}) {
      final values = data[key];
      if (values is! List ||
          values.length > 3 ||
          (required && values.isEmpty) ||
          values.any(
            (v) => v is! String || v.trim().isEmpty || v.length > 200,
          )) {
        throw const UpsistApiException('평가 설명 형식이 올바르지 않아요.');
      }
      return values.cast<String>();
    }

    return EvaluationResult(
      score: score,
      summary: data['summary'] as String,
      strengths: lines('strengths', required: true),
      suggestions: lines('suggestions'),
      rubric: rubric,
    );
  }
}

class UpsistApi {
  UpsistApi({http.Client? client}) : _client = client ?? FirebaseAuthClient();

  final http.Client _client;

  static const _headers = {
    'Accept': 'application/json',
    'Content-Type': 'application/json',
  };

  Uri _uri(String base, String path) => Uri.parse('${normalizeUrl(base)}$path');

  Future<http.Response> _send(Future<http.Response> Function() request) async {
    try {
      return await request().timeout(const Duration(seconds: 90));
    } on TimeoutException {
      throw const UpsistApiException('서버 응답 시간이 초과됐어요. 잠시 후 다시 시도해 주세요.');
    } on AppAuthenticationException catch (error) {
      throw UpsistApiException(error.toString());
    } on UpsistApiException {
      rethrow;
    } catch (_) {
      throw const UpsistApiException('연결할 수 없어요. 인터넷을 확인하고 잠시 후 다시 시도해 주세요.');
    }
  }

  Future<void> checkHealth(ServerSettings settings) async {
    final response = await _send(
      () => _client.get(
        _uri(settings.serverUrl, '/health'),
        headers: _headers,
      ),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw _responseError(response);
    }
  }

  Future<({List<String> recipients, List<String> purposes, List<String> tones})>
  analyze(
    ServerSettings settings, {
    required String situation,
    required String message,
  }) async {
    final response = await _send(
      () => _client.post(
        _uri(settings.serverUrl, '/analyze'),
        headers: _headers,
        body: jsonEncode({'situation': situation, 'message': message}),
      ),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw _responseError(response);
    }
    final body = _decode(response);
    List<String> readChoices(String key) {
      final values = body[key];
      if (values is! List ||
          values.length != 3 ||
          values.any((value) => value is! String)) {
        throw const UpsistApiException('추천 선택지 형식이 올바르지 않아요.');
      }
      final labels = values
          .cast<String>()
          .map((v) => v.replaceAll(RegExp(r'\s+'), ' ').trim())
          .toList();
      if (labels.toSet().length != 3 ||
          labels.any(
            (v) =>
                v.isEmpty ||
                v.length > 50 ||
                !RegExp(r'[가-힣]').hasMatch(v) ||
                !RegExp(r'^[가-힣A-Z0-9 ()·/.,+\-]+$').hasMatch(v) ||
                RegExp(r'[A-Z]{9,}').hasMatch(v) ||
                RegExp(r'^후보\s*[0-9]+$').hasMatch(v),
          )) {
        throw const UpsistApiException('추천에 한국어가 아닌 표현이 포함됐어요. 다시 추천받아 주세요.');
      }
      return labels;
    }

    return (
      recipients: readChoices('recipients'),
      purposes: readChoices('purposes'),
      tones: readChoices('tones'),
    );
  }

  Future<RewriteResult> rewrite(
    ServerSettings settings, {
    required String situation,
    required String message,
    required String recipient,
    required String purpose,
    required String tone,
  }) async {
    final response = await _send(
      () => _client.post(
        _uri(settings.serverUrl, '/rewrite'),
        headers: _headers,
        body: jsonEncode({
          'situation': situation,
          'message': message,
          'recipient': recipient,
          'purpose': purpose,
          'tone': tone,
        }),
      ),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw _responseError(response);
    }
    final body = _decode(response);
    if (body['corrected'] is! String || body['reason'] is! String) {
      throw const UpsistApiException('서버 응답 형식이 올바르지 않아요.');
    }
    return RewriteResult(
      corrected: body['corrected'] as String,
      reason: body['reason'] as String,
    );
  }

  Map<String, dynamic> _decode(http.Response response) {
    try {
      final value = jsonDecode(utf8.decode(response.bodyBytes));
      if (value is Map<String, dynamic>) return value;
    } catch (_) {
      // Report the same safe response error used for malformed server replies.
    }
    throw const UpsistApiException('서버 응답 형식이 올바르지 않아요.');
  }

  UpsistApiException _responseError(http.Response response) {
    if (response.statusCode == 401 || response.statusCode == 403) {
      return const UpsistApiException('자동 연결 인증에 실패했어요. 최신 설치 파일로 업데이트해 주세요.');
    }
    try {
      final body = jsonDecode(utf8.decode(response.bodyBytes));
      if (body is Map &&
          body['detail'] is String &&
          (body['detail'] as String).isNotEmpty) {
        return UpsistApiException(body['detail'] as String);
      }
    } catch (_) {
      // Use the status code below when the response is not JSON.
    }
    return UpsistApiException('서버 오류가 발생했어요. (${response.statusCode})');
  }

  void close() => _client.close();

  Future<Map<String, dynamic>> _postFeature(
    ServerSettings settings,
    String path,
    Map<String, dynamic> data,
  ) async {
    final response = await _send(
      () => _client.post(
        _uri(settings.serverUrl, path),
        headers: _headers,
        body: jsonEncode(data),
      ),
    );
    if (response.statusCode == 404) {
      throw const UpsistApiException(
        '서버에 새 기능이 아직 배포되지 않았어요. API와 Colab 서버를 업데이트해 주세요.',
      );
    }
    if (response.statusCode != 200) throw _responseError(response);
    return _decode(response);
  }

  Future<EvaluationResult> evaluate(
    ServerSettings settings,
    Map<String, dynamic> context,
  ) async => EvaluationResult.fromJson(
    await _postFeature(settings, '/evaluate', context),
  );

  Future<String> transcribe(ServerSettings settings, Uint8List wav) async {
    final data = await _postFeature(settings, '/voice/transcribe', {
      'wav_base64': base64Encode(wav),
    });
    final text = data['text'];
    if (text is! String || text.trim().isEmpty) {
      throw const UpsistApiException('음성 받아쓰기 응답 형식이 올바르지 않아요.');
    }
    return text.trim();
  }

  Future<RewriteResult> refine(
    ServerSettings settings,
    Map<String, dynamic> context, {
    required String currentText,
    required String instruction,
  }) async {
    final data = await _postFeature(settings, '/refine', {
      ...context,
      'current_text': currentText,
      'instruction': instruction,
    });
    if (data['corrected'] is! String ||
        (data['corrected'] as String).trim().isEmpty ||
        data['reason'] is! String) {
      throw const UpsistApiException('추가 수정 응답 형식이 올바르지 않아요.');
    }
    return RewriteResult(
      corrected: data['corrected'] as String,
      reason: data['reason'] as String,
    );
  }
}

class UpsistApiException implements Exception {
  const UpsistApiException(this.message);

  final String message;

  @override
  String toString() => message;
}

String normalizeUrl(String value) =>
    value.trim().replaceFirst(RegExp(r'/+$'), '');

String? validateServerUrl(String value) {
  final normalized = normalizeUrl(value);
  if (normalized.isEmpty) return '앱 연결 정보가 준비되지 않았어요.';
  final uri = Uri.tryParse(normalized);
  if (uri == null || uri.host.isEmpty) return '앱 연결 정보 형식이 올바르지 않아요.';
  if (uri.userInfo.isNotEmpty ||
      uri.hasQuery ||
      uri.hasFragment ||
      uri.path.isNotEmpty) {
    return '경로나 인증 정보 없이 서버의 기본 주소만 입력해 주세요.';
  }
  final isLocal = const {
    'localhost',
    '127.0.0.1',
    '10.0.2.2',
  }.contains(uri.host);
  if (uri.scheme != 'https' && !(isLocal && uri.scheme == 'http')) {
    return '공개 서버는 보안을 위해 https:// 주소만 사용할 수 있어요.';
  }
  return null;
}

class RewritePage extends StatefulWidget {
  const RewritePage({
    super.key,
    this.active = true,
    this.voiceEnabled = true,
    this.onOpenSettings,
    this.api,
    this.recorder,
    this.settings,
  });
  final bool active, voiceEnabled;
  final VoidCallback? onOpenSettings;
  final UpsistApi? api;
  final AudioRecorder? recorder;
  final ServerSettings? settings;

  @override
  State<RewritePage> createState() => _RewritePageState();
}

class _PcmRecordSession {
  _PcmRecordSession(this.id, this.startRevision);

  final int id;
  final int startRevision;
  final BytesBuilder pcm = BytesBuilder(copy: true);
  final Completer<void> streamDone = Completer<void>();
  final Completer<void> abortDoneWait = Completer<void>();
  StreamSubscription<Uint8List>? recordSub;
  StreamSubscription<RecordState>? stateSub;
  Timer? recordTimer;
  Timer? autoFinishTimer;
  bool autoFinishScheduled = false;
  bool interrupted = false;
  bool hadError = false;
  bool disposed = false;

  void completeStreamDone() {
    if (!streamDone.isCompleted) {
      streamDone.complete();
    }
  }

  void signalAbortDoneWait() {
    if (!abortDoneWait.isCompleted) {
      abortDoneWait.complete();
    }
  }

  void detachSubscriptions() {
    recordTimer?.cancel();
    recordTimer = null;
    autoFinishTimer?.cancel();
    autoFinishTimer = null;
    final sub = recordSub;
    recordSub = null;
    if (sub != null) unawaited(sub.cancel());
    final sSub = stateSub;
    stateSub = null;
    if (sSub != null) unawaited(sSub.cancel());
  }

  void invalidate() {
    disposed = true;
    autoFinishScheduled = false;
    detachSubscriptions();
    pcm.clear();
    signalAbortDoneWait();
  }
}

class _RewritePageState extends State<RewritePage> with WidgetsBindingObserver {
  static const _rewriteThreshold = 80;
  static const _streamDoneTimeout = Duration(seconds: 5);
  static const _recordingInterruptedMessage =
      '녹음 중 오디오 포커스 전환으로 일부 구간이 누락됐을 수 있어요. 처음부터 다시 녹음해 주세요.';
  late final _api = widget.api ?? UpsistApi();
  late final _recorder = widget.recorder ?? AudioRecorder();
  _PcmRecordSession? _activeRecordSession;
  late final NativeAudioLifecycle _recorderLifecycle = NativeAudioLifecycle(
    onCancel: () => _recorder.cancel(),
    onDispose: () => _recorder.dispose(),
  );
  final _tts = FlutterTts();
  final _messageController = TextEditingController();
  final _situationController = TextEditingController();
  final _recipientController = TextEditingController();
  final _purposeController = TextEditingController();
  final _toneController = TextEditingController();
  final _refinementController = TextEditingController();
  EvaluationResult? _evaluation;
  bool _evaluating = false, _refining = false, _keptOriginal = false;

  ServerSettings _settings = const ServerSettings();
  List<String> _recipients = const [];
  List<String> _purposes = const [];
  List<String> _tones = const [];
  bool _usedVoiceInput = false;
  String _speechBase = '';
  String _error = '';
  RewriteResult? _result;
  bool _initializing = true;
  bool? _connected;
  bool _situationEnabled = false;
  bool _recipientEnabled = false, _purposeEnabled = false, _toneEnabled = false;
  bool _analyzing = false;
  bool _submitting = false;
  bool _startingRecording = false;
  bool _listening = false;
  bool _stoppingRecording = false;
  bool _transcribing = false;
  int _recordSeconds = 0;
  bool _speaking = false;
  int _speechSession = 0;
  int _textEditRevision = 0;
  int _analysisRevision = 0;
  int _rewriteRevision = 0;

  String get _effectiveRecipient =>
      _recipientEnabled && _recipientController.text.trim().isNotEmpty
      ? _recipientController.text.trim()
      : '상대방 미지정';
  String get _effectivePurpose =>
      _purposeEnabled && _purposeController.text.trim().isNotEmpty
      ? _purposeController.text.trim()
      : '원래 의도 유지';
  String get _effectiveTone =>
      _toneEnabled && _toneController.text.trim().isNotEmpty
      ? _toneController.text.trim()
      : '자연스럽게';

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _loadSettings();
    unawaited(_tts.setLanguage('ko-KR'));
    _tts.setCompletionHandler(() {
      if (mounted) setState(() => _speaking = false);
    });
    _tts.setCancelHandler(() {
      if (mounted) setState(() => _speaking = false);
    });
    _tts.setErrorHandler((_) {
      if (mounted) setState(() => _speaking = false);
    });
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _speechSession++;
    _startingRecording = false;
    _stoppingRecording = false;
    final active = _activeRecordSession;
    _activeRecordSession = null;
    active?.invalidate();
    unawaited(_recorderLifecycle.dispose());
    _messageController.dispose();
    _situationController.dispose();
    _toneController.dispose();
    _purposeController.dispose();
    _recipientController.dispose();
    _refinementController.dispose();
    _api.close();
    _tts.stop();
    super.dispose();
  }

  @override
  void didUpdateWidget(covariant RewritePage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.active && !widget.active) _pauseVoice();
    if (!oldWidget.active && widget.active) _loadSettings();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed) _pauseVoice();
  }

  void _pauseVoice() {
    _speechSession++;
    _startingRecording = false;
    _stoppingRecording = false;
    final active = _activeRecordSession;
    _activeRecordSession = null;
    active?.invalidate();
    unawaited(_recorderLifecycle.cancel());
    unawaited(_tts.stop());
    if (mounted) {
      setState(() {
        _listening = false;
        _transcribing = false;
        _speaking = false;
      });
    }
  }

  Future<void> _loadSettings() async {
    if (!mounted) return;
    setState(() {
      _settings = widget.settings ?? const ServerSettings();
      _initializing = false;
    });
  }

  void _resetAnalysis() {
    _analysisRevision++;
    _rewriteRevision++;
    setState(() {
      _analyzing = false;
      _evaluating = false;
      _submitting = false;
      _refining = false;
      _recipients = const [];
      _purposes = const [];
      _tones = const [];
      _result = null;
      _evaluation = null;
      _keptOriginal = false;
      _refinementController.clear();
    });
  }

  void _showError(String message) {
    if (mounted) setState(() => _error = message);
  }

  static const _connectionUnavailable =
      '앱 연결 정보가 준비되지 않았어요. 최신 설치 파일로 업데이트해 주세요.';

  bool _connectionReady() {
    if (_initializing) {
      _showError('자동 연결을 준비하고 있어요. 잠시 후 다시 시도해 주세요.');
      return false;
    }
    if (validateServerUrl(_settings.serverUrl) != null) {
      _showError(_connectionUnavailable);
      return false;
    }
    return true;
  }

  Future<void> _openConnectionStatus() async {
    var checking = false;
    bool? connected = _connected;
    var statusMessage = '';
    await showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      backgroundColor: Colors.white,
      builder: (sheetContext) => StatefulBuilder(
        builder: (context, setSheetState) => SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(24, 8, 24, 24),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                Row(
                  children: [
                    const Expanded(child: _Eyebrow('연결 상태')),
                    TextButton(
                      onPressed: () => Navigator.pop(context),
                      child: const Text('닫기'),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                const Text('UPsist에 자동으로 연결해요.', style: _sectionHeading),
                const SizedBox(height: 8),
                const Text(
                  '별도 설정 없이 사용할 수 있어요. 연결이 안 되면 인터넷을 확인하고 다시 시도해 주세요.',
                  style: TextStyle(color: _muted, height: 1.5),
                ),
                const SizedBox(height: 20),
                OutlinedButton.icon(
                  onPressed: checking
                      ? null
                      : () async {
                          setSheetState(() {
                            checking = true;
                            statusMessage = '';
                          });
                          try {
                            if (validateServerUrl(_settings.serverUrl) !=
                                null) {
                              throw const UpsistApiException(
                                _connectionUnavailable,
                              );
                            }
                            await _api.checkHealth(_settings);
                            if (!mounted || !sheetContext.mounted) return;
                            setState(() => _connected = true);
                            setSheetState(() {
                              connected = true;
                              statusMessage = '연결됐어요.';
                            });
                          } catch (error) {
                            if (!mounted || !sheetContext.mounted) return;
                            setState(() => _connected = false);
                            setSheetState(() {
                              connected = false;
                              statusMessage = error.toString();
                            });
                          } finally {
                            if (sheetContext.mounted)
                              setSheetState(() => checking = false);
                          }
                        },
                  icon: checking
                      ? const SizedBox.square(
                          dimension: 18,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.refresh),
                  label: Text(checking ? '연결 확인 중…' : '연결 다시 확인'),
                ),
                if (statusMessage.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.only(top: 10),
                    child: Text(
                      statusMessage,
                      style: TextStyle(
                        color: connected == true ? _green : _danger,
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

  void _attachRecordStateListener(_PcmRecordSession active) {
    try {
      active.stateSub = _recorder.onStateChanged().listen(
        (state) {
          if (!mounted ||
              active.disposed ||
              !identical(_activeRecordSession, active)) {
            return;
          }
          if (state == RecordState.pause) {
            active.interrupted = true;
            if (_listening) {
              setState(() {});
            }
          }
          // Sticky: RecordState.record (resume) must not clear active.interrupted.
        },
        onError: (_) {
          if (active.disposed || !identical(_activeRecordSession, active)) {
            return;
          }
          active.hadError = true;
          // During _stoppingRecording, join the active stop boundary instead of
          // issuing circular/duplicate cancel calls.
          if (!_stoppingRecording && (_startingRecording || _listening)) {
            unawaited(_cancelRecording('녹음 중 오류가 발생했어요. 다시 시도해 주세요.'));
          }
        },
        cancelOnError: false,
      );
    } catch (_) {
      /* Some test doubles do not implement onStateChanged. */
    }
  }

  void _scheduleAutoFinish(_PcmRecordSession active) {
    if (active.disposed ||
        !identical(_activeRecordSession, active) ||
        active.id != _speechSession ||
        !_listening ||
        _stoppingRecording ||
        active.autoFinishScheduled) {
      return;
    }
    active.autoFinishScheduled = true;
    active.recordTimer?.cancel();
    active.recordTimer = null;
    // Defer stop() past the synchronous stream callback so sync broadcast controllers
    // cannot re-enter close()/cancel() inside add(), while keeping PCM tail collection alive.
    active.autoFinishTimer = Timer(Duration.zero, () {
      active.autoFinishTimer = null;
      if (!mounted ||
          active.disposed ||
          !identical(_activeRecordSession, active) ||
          active.id != _speechSession) {
        return;
      }
      unawaited(_finishRecording(session: active.id));
    });
  }

  Future<void> _toggleListening() async {
    if (!widget.voiceEnabled) return;
    if (_startingRecording || _stoppingRecording || _transcribing) return;
    _showError('');
    if (_listening) {
      await _finishRecording(session: _speechSession);
      return;
    }
    if (!_connectionReady()) return;
    if (SharedRecorderGate.isBusy) {
      _showError(SharedRecorderGate.blockedMessage);
      return;
    }
    final session = ++_speechSession;
    await _startRecording(session);
  }

  Future<void> _startRecording(int session) async {
    if (!mounted || session != _speechSession) return;
    setState(() {
      _startingRecording = true;
      _error = '';
    });
    _PcmRecordSession? startedSession;
    try {
      final permitted = await _recorder.hasPermission();
      if (!mounted || session != _speechSession) return;
      if (!permitted) {
        _showError('마이크 권한을 허용해 주세요.');
        return;
      }
      if (!_connectionReady()) return;
      final stream = await _recorderLifecycle.start(() {
        final prev = _activeRecordSession;
        _activeRecordSession = null;
        prev?.invalidate();
        final active = _PcmRecordSession(session, _textEditRevision);
        startedSession = active;
        _activeRecordSession = active;
        _speechBase = _messageController.text.trim();
        _attachRecordStateListener(active);
        return _recorder.startStream(
          const RecordConfig(
            encoder: AudioEncoder.pcm16bits,
            sampleRate: 16000,
            numChannels: 1,
          ),
        );
      });
      final active = startedSession;
      if (!mounted || session != _speechSession) {
        active?.invalidate();
        if (active != null && identical(_activeRecordSession, active)) {
          _activeRecordSession = null;
        }
        return;
      }
      if (active == null) {
        if (stream == null) {
          _showError(SharedRecorderGate.blockedMessage);
        }
        return;
      }
      if (active.disposed || !identical(_activeRecordSession, active)) {
        active.invalidate();
        if (identical(_activeRecordSession, active)) {
          _activeRecordSession = null;
        }
        return;
      }
      if (stream == null) {
        active.invalidate();
        if (identical(_activeRecordSession, active)) {
          _activeRecordSession = null;
        }
        _showError(SharedRecorderGate.blockedMessage);
        return;
      }
      setState(() {
        _startingRecording = false;
        _listening = true;
        _recordSeconds = 0;
        _error = '';
      });
      active.recordSub = stream.listen(
        (chunk) {
          if (active.disposed || !identical(_activeRecordSession, active)) {
            return;
          }
          final remaining = 640000 - active.pcm.length;
          if (remaining > 0) {
            active.pcm.add(
              chunk.length <= remaining ? chunk : chunk.sublist(0, remaining),
            );
          }
          if (active.pcm.length >= 640000) {
            _scheduleAutoFinish(active);
          }
        },
        onError: (_) {
          if (active.disposed || !identical(_activeRecordSession, active)) {
            return;
          }
          active.hadError = true;
          if (!_stoppingRecording) {
            unawaited(_cancelRecording('녹음 중 오류가 발생했어요. 다시 시도해 주세요.'));
          }
        },
        onDone: active.completeStreamDone,
        cancelOnError: false,
      );
      active.recordTimer = Timer.periodic(const Duration(seconds: 1), (_) {
        if (!mounted ||
            !_listening ||
            active.disposed ||
            !identical(_activeRecordSession, active) ||
            active.autoFinishScheduled ||
            session != _speechSession) {
          return;
        }
        setState(() => _recordSeconds++);
        if (_recordSeconds >= 20) {
          _scheduleAutoFinish(active);
        }
      });
    } catch (_) {
      final active = startedSession;
      active?.invalidate();
      if (identical(_activeRecordSession, active)) {
        _activeRecordSession = null;
      }
      if (session == _speechSession && mounted) {
        setState(() {
          _startingRecording = false;
          _listening = false;
        });
        _showError(
          _recorderLifecycle.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : '녹음을 시작하지 못했어요. 마이크 권한과 연결 상태를 확인해 주세요.',
        );
      }
    } finally {
      if (session == _speechSession && _startingRecording) {
        if (mounted) {
          setState(() => _startingRecording = false);
        } else {
          _startingRecording = false;
        }
      }
    }
  }

  Future<void> _cancelRecording(String message) async {
    final cancelledSession = ++_speechSession;
    final active = _activeRecordSession;
    _activeRecordSession = null;
    active?.invalidate();
    if (mounted) {
      setState(() {
        _startingRecording = false;
        _stoppingRecording = false;
        _listening = false;
        _transcribing = false;
        if (message.isNotEmpty) {
          _error = _recorderLifecycle.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : message;
        }
      });
    } else {
      _startingRecording = false;
      _stoppingRecording = false;
    }
    try {
      await _recorderLifecycle.cancel();
    } catch (_) {}
    if (cancelledSession == _speechSession && mounted) {
      setState(() {
        _startingRecording = false;
        _stoppingRecording = false;
        _listening = false;
        _transcribing = false;
        if (message.isNotEmpty || _recorderLifecycle.isQuarantined) {
          _error = _recorderLifecycle.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : message;
        }
      });
    }
  }

  Future<void> _finishRecording({required int session}) async {
    final active = _activeRecordSession;
    if (!_listening ||
        _stoppingRecording ||
        active == null ||
        active.disposed ||
        active.id != session ||
        session != _speechSession) {
      return;
    }
    active.autoFinishTimer?.cancel();
    active.autoFinishTimer = null;
    active.autoFinishScheduled = false;
    active.recordTimer?.cancel();
    active.recordTimer = null;
    if (active.interrupted) {
      await _cancelRecording(_recordingInterruptedMessage);
      return;
    }
    setState(() {
      _listening = false;
      _stoppingRecording = true;
      _error = '';
    });
    try {
      // Keep PCM + RecordState subscriptions active across native stop() until
      // the PCM stream closes (or session invalidates / 5s done timeout quarantines).
      await _recorderLifecycle.stop(() async {
        await _recorder.stop();
        if (active.streamDone.isCompleted || active.abortDoneWait.isCompleted) {
          return;
        }
        await Future.any<void>([
          active.streamDone.future,
          active.abortDoneWait.future,
        ]).timeout(_streamDoneTimeout);
      });
      active.detachSubscriptions();
      if (identical(_activeRecordSession, active)) {
        _activeRecordSession = null;
      }
      if (!mounted || active.disposed || session != _speechSession) return;
      if (active.interrupted) {
        active.pcm.clear();
        _showError(_recordingInterruptedMessage);
        return;
      }
      if (active.hadError) {
        active.pcm.clear();
        _showError('녹음 중 오류가 발생했어요. 다시 시도해 주세요.');
        return;
      }
      var pcm = active.pcm.takeBytes();
      if (pcm.length.isOdd) {
        pcm = Uint8List.sublistView(pcm, 0, pcm.length - 1);
      }
      if (pcm.isEmpty || !pcm.any((byte) => byte != 0)) {
        throw const UpsistApiException('녹음된 소리가 없어요. 마이크를 확인하고 다시 말씀해 주세요.');
      }
      if (pcm.length < 8000) {
        throw const UpsistApiException('말소리가 너무 짧아요. 1초 이상 말씀해 주세요.');
      }
      if (pcm.length < 32000) {
        final padded = Uint8List(32000);
        padded.setRange(0, pcm.length, pcm);
        pcm = padded;
      }
      setState(() {
        _stoppingRecording = false;
        _transcribing = true;
      });
      final text = await _api.transcribe(_settings, pcmToWav(pcm));
      if (!mounted ||
          active.disposed ||
          session != _speechSession ||
          active.startRevision != _textEditRevision) {
        return;
      }
      _applyRecognizedWords(text);
    } catch (error) {
      if (mounted && !active.disposed && session == _speechSession) {
        _showError(
          _recorderLifecycle.isQuarantined
              ? SharedRecorderGate.blockedMessage
              : error is UpsistApiException
              ? error.message
              : '음성 인식에 실패했어요. 다시 말씀해 주세요.',
        );
      }
    } finally {
      active.detachSubscriptions();
      active.pcm.clear();
      if (identical(_activeRecordSession, active)) {
        _activeRecordSession = null;
      }
      if (session == _speechSession) {
        if (mounted) {
          setState(() {
            _stoppingRecording = false;
            _transcribing = false;
          });
        } else {
          _stoppingRecording = false;
          _transcribing = false;
        }
      }
    }
  }

  void _applyRecognizedWords(String words) {
    final trimmed = words.trim();
    if (trimmed.isNotEmpty) _usedVoiceInput = true;
    final combined = [
      _speechBase,
      trimmed,
    ].where((part) => part.isNotEmpty).join(' ');
    _messageController.text = combined.characters.take(1000).toString();
    if (_messageController.text.length > 1000) {
      final buffer = StringBuffer();
      for (final character in combined.characters) {
        if (buffer.length + character.length > 1000) break;
        buffer.write(character);
      }
      _messageController.text = buffer.toString();
    }
    if (combined.characters.length > 1000 || combined.length > 1000) {
      _showError('음성 입력은 기존 문장과 합쳐 1,000자까지 입력할 수 있어요.');
    }
    _messageController.selection = TextSelection.collapsed(
      offset: _messageController.text.length,
    );
    _resetAfterSpeechUpdate();
  }

  void _resetAfterSpeechUpdate() {
    _resetAnalysis();
  }

  Future<void> _analyze() async {
    FocusScope.of(context).unfocus();
    setState(() {
      _error = '';
      _result = null;
    });
    if (!_connectionReady()) return;
    final message = _messageController.text.trim();
    if (message.length < 2) {
      _showError('먼저 교정할 말을 2자 이상 입력해 주세요.');
      return;
    }
    setState(() {
      _analyzing = true;
      _invalidateEvaluation();
    });
    final revision = ++_analysisRevision;
    _rewriteRevision++;
    try {
      final suggestions = await _api.analyze(
        _settings,
        situation: _situationEnabled ? _situationController.text.trim() : '',
        message: message,
      );
      if (!mounted || revision != _analysisRevision) return;
      setState(() {
        _invalidateEvaluation();
        _recipients = suggestions.recipients;
        _purposes = suggestions.purposes;
        _tones = suggestions.tones;
        if (_recipientEnabled)
          _recipientController.text = suggestions.recipients.first;
        if (_purposeEnabled)
          _purposeController.text = suggestions.purposes.first;
        if (_toneEnabled) _toneController.text = suggestions.tones.first;
      });
    } catch (error) {
      if (revision == _analysisRevision) _showError(error.toString());
    } finally {
      if (mounted && revision == _analysisRevision) {
        setState(() => _analyzing = false);
      }
    }
  }

  Future<void> _rewrite() async {
    if (_evaluation == null || _submitting || _refining) return;
    FocusScope.of(context).unfocus();
    setState(() {
      _error = '';
      _result = null;
    });
    setState(() => _submitting = true);
    final revision = ++_rewriteRevision;
    try {
      final result = await _api.rewrite(
        _settings,
        situation: _situationEnabled ? _situationController.text.trim() : '',
        message: _messageController.text.trim(),
        recipient: _effectiveRecipient,
        purpose: _effectivePurpose,
        tone: _effectiveTone,
      );
      if (mounted && revision == _rewriteRevision) {
        setState(() {
          _result = result;
          _keptOriginal = false;
        });
        await _saveHistory(result);
      }
    } catch (error) {
      if (revision == _rewriteRevision) _showError(error.toString());
    } finally {
      if (mounted && revision == _rewriteRevision) {
        setState(() => _submitting = false);
      }
    }
  }

  Future<void> _speakResult() async {
    final result = _result;
    if (result == null) return;
    try {
      if (_speaking) {
        await _tts.stop();
        if (mounted) setState(() => _speaking = false);
        return;
      }
      await _tts.setLanguage('ko-KR');
      await _tts.awaitSpeakCompletion(true);
      if (mounted) setState(() => _speaking = true);
      await _tts.speak(result.corrected);
    } catch (_) {
      _showError('한국어 음성 읽기를 시작하지 못했어요. Android TTS 언어 설정을 확인해 주세요.');
    } finally {
      if (mounted) setState(() => _speaking = false);
    }
  }

  Map<String, dynamic> _requestContext() => {
    'situation': _situationEnabled ? _situationController.text.trim() : '',
    'message': _messageController.text.trim(),
    'recipient': _effectiveRecipient,
    'purpose': _effectivePurpose,
    'tone': _effectiveTone,
  };

  void _invalidateEvaluation() {
    _rewriteRevision++;
    _evaluating = false;
    _submitting = false;
    _refining = false;
    _evaluation = null;
    _result = null;
    _keptOriginal = false;
    _refinementController.clear();
  }

  Future<void> _evaluate() async {
    if (_evaluating || _submitting || _analyzing || _refining) return;
    if (_messageController.text.trim().length < 2) {
      _showError('먼저 교정할 말을 2자 이상 입력해 주세요.');
      return;
    }
    if (!_connectionReady()) return;
    FocusScope.of(context).unfocus();
    setState(() {
      _invalidateEvaluation();
      _evaluating = true;
      _error = '';
    });
    final revision = _rewriteRevision;
    try {
      final value = await _api.evaluate(_settings, _requestContext());
      if (mounted && revision == _rewriteRevision) {
        setState(() {
          _evaluation = value;
          _evaluating = false;
        });
        if (value.score < _rewriteThreshold) await _rewrite();
      }
    } catch (error) {
      if (revision == _rewriteRevision) _showError(error.toString());
    } finally {
      if (mounted && revision == _rewriteRevision) {
        setState(() => _evaluating = false);
      }
    }
  }

  Future<void> _refine() async {
    final current = _result;
    final instruction = _refinementController.text.trim();
    if (current == null || _refining || _submitting) return;
    if (instruction.length < 2) {
      _showError('추가 수정 요청을 2자 이상 적어주세요.');
      return;
    }
    FocusScope.of(context).unfocus();
    final revision = ++_rewriteRevision;
    setState(() {
      _refining = true;
      _error = '';
    });
    try {
      final revised = await _api.refine(
        _settings,
        _requestContext(),
        currentText: current.corrected,
        instruction: instruction,
      );
      if (mounted && revision == _rewriteRevision) {
        setState(() {
          _result = revised;
          _refinementController.clear();
        });
        await _saveHistory(revised, instruction: instruction);
      }
    } catch (error) {
      if (revision == _rewriteRevision) _showError(error.toString());
    } finally {
      if (mounted && revision == _rewriteRevision) {
        setState(() => _refining = false);
      }
    }
  }

  Future<void> _saveHistory(
    RewriteResult result, {
    String instruction = '',
  }) async {
    try {
      await CorrectionHistory.add(
        original: _messageController.text.trim(),
        corrected: result.corrected,
        voiceMode: _usedVoiceInput,
        instruction: instruction,
      );
    } catch (_) {
      if (mounted)
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('교정은 완료됐지만 로그를 저장하지 못했어요.')),
        );
    }
  }

  void _clearCorrection() {
    FocusScope.of(context).unfocus();
    _textEditRevision++;
    _pauseVoice();
    setState(() {
      _messageController.clear();
      _situationController.clear();
      _recipientController.clear();
      _purposeController.clear();
      _toneController.clear();
      _situationEnabled = _recipientEnabled = _purposeEnabled = _toneEnabled =
          false;
      _speechBase = '';
      _usedVoiceInput = false;
      _error = '';
    });
    _resetAnalysis();
  }

  Future<void> _openCombinedVoice() async {
    if (!widget.voiceEnabled) return;
    if (!_connectionReady()) return;
    _pauseVoice();
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => VoicePitchPage(url: normalizeUrl(_settings.serverUrl)),
      ),
    );
  }

  Future<void> _openVoicePractice() async {
    if (!widget.voiceEnabled) return;
    final result = _result;
    if (result == null) return;
    final message = _messageController.text.trim();
    final settings = _settings;
    _pauseVoice();
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => VoicePracticePage(
          url: normalizeUrl(settings.serverUrl),
          original: message,
          corrected: result.corrected,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    if (_initializing) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator(color: _green)),
      );
    }
    return Scaffold(
      appBar: AppBar(
        automaticallyImplyLeading: false,
        toolbarHeight: 64,
        title: _header(),
        titleSpacing: 16,
        surfaceTintColor: Colors.transparent,
        shape: const Border(bottom: BorderSide(color: _line)),
      ),
      body: SafeArea(
        top: false,
        child: GestureDetector(
          behavior: HitTestBehavior.translucent,
          onTap: () => FocusScope.of(context).unfocus(),
          child: CustomScrollView(
            keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
            slivers: [
              SliverPadding(
                padding: const EdgeInsets.only(bottom: 32),
                sliver: SliverList.list(
                  children: [
                    Padding(
                      padding: const EdgeInsets.fromLTRB(20, 14, 12, 6),
                      child: Row(
                        children: [
                          const Expanded(
                            child: Text('문장 교정', style: _sectionHeading),
                          ),
                          TextButton(
                            key: const Key('open-voice-correction'),
                            onPressed: widget.voiceEnabled
                                ? _openCombinedVoice
                                : null,
                            style: TextButton.styleFrom(
                              foregroundColor: _ink,
                              minimumSize: const Size(48, 48),
                              padding: const EdgeInsets.symmetric(
                                horizontal: 8,
                              ),
                            ),
                            child: const Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Icon(Icons.graphic_eq, size: 18),
                                SizedBox(width: 6),
                                Text(
                                  '음성 교정',
                                  style: TextStyle(fontWeight: FontWeight.w500),
                                ),
                                SizedBox(width: 2),
                                Icon(Icons.chevron_right, size: 18),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                    _messageCard(),
                    if (_evaluation != null &&
                        _evaluation!.score >= _rewriteThreshold) ...[
                      const Divider(height: 1, color: _line),
                      _evaluationCard(),
                    ],
                    if (_error.isNotEmpty) _errorMessage(),
                    if (_result != null) ...[
                      const Divider(height: 1, color: _line),
                      _resultCard(),
                    ],
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _header() => Row(
    children: [
      const Expanded(
        child: Text(
          'UPsist',
          style: TextStyle(
            color: _ink,
            fontSize: 22,
            fontWeight: FontWeight.w700,
            letterSpacing: -0.4,
          ),
        ),
      ),
      IconButton(
        tooltip: '연결 상태',
        constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
        onPressed: _openConnectionStatus,
        icon: Stack(
          clipBehavior: Clip.none,
          children: [
            Icon(
              Icons.cloud_outlined,
              color: _connected == false ? _danger : _ink,
            ),
            if (_connected != null)
              Positioned(
                right: -2,
                bottom: -1,
                child: Container(
                  width: 8,
                  height: 8,
                  decoration: BoxDecoration(
                    color: _connected == true ? _green : _danger,
                    shape: BoxShape.circle,
                    border: Border.all(color: Colors.white, width: 1.5),
                  ),
                ),
              ),
          ],
        ),
      ),
      IconButton(
        key: const Key('open-settings-button'),
        tooltip: '설정',
        constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
        onPressed: widget.onOpenSettings == null
            ? null
            : () {
                FocusManager.instance.primaryFocus?.unfocus();
                widget.onOpenSettings!();
              },
        icon: const Icon(
          Icons.settings_outlined,
          color: _ink,
          semanticLabel: '설정',
        ),
      ),
    ],
  );

  String _contextSummary() {
    final active = <String>[];
    if (_situationEnabled && _situationController.text.trim().isNotEmpty) {
      active.add(_situationController.text.trim());
    }
    if (_recipientEnabled && _recipientController.text.trim().isNotEmpty) {
      active.add(_recipientController.text.trim());
    }
    if (_purposeEnabled && _purposeController.text.trim().isNotEmpty) {
      active.add(_purposeController.text.trim());
    }
    if (_toneEnabled && _toneController.text.trim().isNotEmpty) {
      active.add(_toneController.text.trim());
    }
    return active.isEmpty ? '선택한 항목 없음' : active.join(' · ');
  }

  Widget _messageCard() => Padding(
    padding: const EdgeInsets.fromLTRB(20, 4, 20, 20),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            const Expanded(
              child: Text(
                '내 문장',
                style: TextStyle(
                  color: _ink,
                  fontSize: 15,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            TextButton(
              key: const Key('clear-correction'),
              onPressed: _analyzing || _evaluating || _submitting || _refining
                  ? null
                  : _clearCorrection,
              style: TextButton.styleFrom(
                foregroundColor: _muted,
                minimumSize: const Size(48, 48),
                padding: const EdgeInsets.symmetric(horizontal: 8),
              ),
              child: const Text('초기화'),
            ),
          ],
        ),
        const SizedBox(height: 4),
        Stack(
          alignment: Alignment.bottomRight,
          children: [
            TextField(
              controller: _messageController,
              maxLength: 1000,
              minLines: 4,
              maxLines: 6,
              textAlignVertical: TextAlignVertical.top,
              onChanged: (_) {
                _textEditRevision++;
                _resetAnalysis();
              },
              decoration: const InputDecoration(
                hintText: '예: 교수님 저 내일까지 못할 것 같은데 하루만 미뤄주시면 안돼요?',
                counterText: '',
                contentPadding: EdgeInsets.fromLTRB(16, 16, 56, 48),
              ),
            ),
            Padding(
              padding: const EdgeInsets.only(right: 4, bottom: 4),
              child: IconButton(
                tooltip: _listening ? '음성 입력 완료' : '한국어 음성으로 입력',
                constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
                onPressed:
                    !widget.voiceEnabled ||
                        _analyzing ||
                        _submitting ||
                        _evaluating ||
                        _refining ||
                        _startingRecording ||
                        _stoppingRecording ||
                        _transcribing
                    ? null
                    : _toggleListening,
                icon: _startingRecording || _stoppingRecording || _transcribing
                    ? const SizedBox.square(
                        dimension: 18,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: _green,
                        ),
                      )
                    : Icon(
                        _listening ? Icons.stop_rounded : Icons.mic_none_rounded,
                        color: _listening
                            ? _danger
                            : (widget.voiceEnabled ? _ink : _muted),
                      ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            Expanded(
              child: Text(
                (_transcribing
                    ? '서버에서 음성을 텍스트로 변환하고 있어요…'
                    : _stoppingRecording
                    ? '녹음을 마무리하고 있어요…'
                    : _startingRecording
                    ? '마이크를 준비하고 있어요…'
                    : _listening
                    ? ((_activeRecordSession?.interrupted ?? false)
                          ? '오디오 포커스 전환으로 녹음이 중단됐어요 · 완료나 취소로 정리해 주세요'
                          : '녹음 중 ($_recordSeconds/20초) · 완료 후 서버에서 전사해요')
                    : '직접 입력하거나 마이크로 녹음해 주세요. (서버 전사)'),
                style: TextStyle(
                  color:
                      _listening && (_activeRecordSession?.interrupted ?? false)
                      ? _danger
                      : _startingRecording ||
                            _listening ||
                            _stoppingRecording ||
                            _transcribing
                      ? _green
                      : _muted,
                  fontSize: 12,
                ),
              ),
            ),
            if (_startingRecording || _listening)
              TextButton(
                key: const Key('cancel-voice-input'),
                onPressed: () => unawaited(_cancelRecording('')),
                style: TextButton.styleFrom(
                  foregroundColor: _muted,
                  minimumSize: const Size(48, 36),
                  padding: const EdgeInsets.symmetric(horizontal: 8),
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                child: const Text('취소'),
              ),
            Text(
              '${_messageController.text.characters.length} / 1000',
              key: const Key('message-char-count'),
              style: const TextStyle(color: _muted, fontSize: 12),
            ),
          ],
        ),
        const SizedBox(height: 16),
        const Divider(height: 1, color: _line),
        _contextSettings(),
        const Divider(height: 1, color: _line),
        const SizedBox(height: 16),
        SizedBox(
          width: double.infinity,
          child: ElevatedButton(
            key: const Key('start-correction'),
            onPressed:
                _analyzing ||
                    _startingRecording ||
                    _listening ||
                    _stoppingRecording ||
                    _transcribing ||
                    _evaluating ||
                    _submitting ||
                    _refining
                ? null
                : _evaluate,
            style: ElevatedButton.styleFrom(
              minimumSize: const Size.fromHeight(50),
              backgroundColor: _green,
              foregroundColor: Colors.white,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(10),
              ),
            ),
            child: _evaluating
                ? const SizedBox.square(
                    dimension: 20,
                    child: CircularProgressIndicator(
                      strokeWidth: 2,
                      color: Colors.white,
                    ),
                  )
                : Text(_evaluation == null ? '문장 교정 시작하기' : '문장 다시 확인하기'),
          ),
        ),
        const SizedBox(height: 10),
        const Center(
          child: Text(
            '원래 뜻을 유지하며 표현을 다듬어요.',
            style: TextStyle(color: _muted, fontSize: 12, height: 1.5),
          ),
        ),
      ],
    ),
  );

  void _updateContext(VoidCallback update) {
    setState(() {
      update();
      _analysisRevision++;
      _invalidateEvaluation();
    });
  }

  Widget _contextSettings() => ExpansionTile(
    key: const Key('context-settings'),
    tilePadding: EdgeInsets.zero,
    childrenPadding: EdgeInsets.zero,
    shape: const Border(),
    collapsedShape: const Border(),
    maintainState: true,
    title: const Text(
      '상황·상대방·목적·말투',
      style: TextStyle(
        color: _ink,
        fontSize: 15,
        fontWeight: FontWeight.w600,
      ),
    ),
    subtitle: Text(
      _contextSummary(),
      key: const Key('context-summary'),
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      style: const TextStyle(color: _muted, fontSize: 12),
    ),
    children: [
      _contextOption(
        id: 'situation',
        label: '상황 설명',
        enabled: _situationEnabled,
        controller: _situationController,
        maxLength: 500,
        lines: 3,
        hint: '예: 과제 제출 기한을 하루 미뤄달라고 부탁해야 해요.',
        onToggle: (v) => _updateContext(() => _situationEnabled = v),
      ),
      _contextOption(
        id: 'recipient',
        label: '상대방',
        enabled: _recipientEnabled,
        controller: _recipientController,
        suggestions: _recipients,
        hint: '예: 교수님, 친구, 처음 보는 사람',
        onToggle: (v) => _updateContext(() => _recipientEnabled = v),
      ),
      _contextOption(
        id: 'purpose',
        label: '목적',
        enabled: _purposeEnabled,
        controller: _purposeController,
        suggestions: _purposes,
        hint: '예: 기한 연장 부탁, 일정 조율',
        onToggle: (v) => _updateContext(() => _purposeEnabled = v),
      ),
      _contextOption(
        id: 'tone',
        label: '말투',
        enabled: _toneEnabled,
        controller: _toneController,
        suggestions: _tones,
        hint: '예: 정중하게, 부드럽게, 단호하게',
        onToggle: (v) => _updateContext(() => _toneEnabled = v),
      ),
      const SizedBox(height: 8),
      OutlinedButton(
        key: const Key('optional-context'),
        onPressed:
            _analyzing ||
                _evaluating ||
                _submitting ||
                _refining ||
                _listening ||
                !(_recipientEnabled || _purposeEnabled || _toneEnabled)
            ? null
            : _analyze,
        child: Text(_analyzing ? '추천 중…' : '켜진 항목을 AI로 채우기'),
      ),
      const SizedBox(height: 12),
    ],
  );

  Widget _contextOption({
    required String id,
    required String label,
    required bool enabled,
    required TextEditingController controller,
    required String hint,
    required ValueChanged<bool> onToggle,
    List<String> suggestions = const [],
    int maxLength = 50,
    int lines = 1,
  }) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      SwitchListTile.adaptive(
        key: ValueKey('context-$id-switch'),
        contentPadding: EdgeInsets.zero,
        value: enabled,
        activeThumbColor: _green,
        title: Text(label, style: const TextStyle(fontWeight: FontWeight.w700)),
        subtitle: Text(
          enabled ? 'ON · 교정에 반영' : 'OFF · 교정에 반영하지 않음',
          style: const TextStyle(color: _muted, fontSize: 12),
        ),
        onChanged: onToggle,
      ),
      if (enabled)
        TextField(
          key: ValueKey('context-$id-input'),
          controller: controller,
          enabled: enabled,
          maxLength: maxLength,
          minLines: lines,
          maxLines: lines,
          onChanged: (_) => _updateContext(() {}),
          decoration: InputDecoration(hintText: hint, counterText: ''),
        ),
      if (enabled && suggestions.isNotEmpty)
        Wrap(
          spacing: 8,
          children: suggestions
              .map(
                (item) => ChoiceChip(
                  label: Text(item),
                  selected: enabled && controller.text == item,
                  onSelected: enabled
                      ? (_) => _updateContext(() => controller.text = item)
                      : null,
                  selectedColor: _lime,
                ),
              )
              .toList(),
        ),
      const SizedBox(height: 12),
    ],
  );

  Widget _rewriteButton() => ElevatedButton(
    onPressed:
        _submitting || _analyzing || _listening || _refining || _evaluating
        ? null
        : _rewrite,
    child: _submitting
        ? const SizedBox.square(
            dimension: 22,
            child: CircularProgressIndicator(
              strokeWidth: 2,
              color: Colors.white,
            ),
          )
        : const Text('수정해서 보여줘요'),
  );

  Widget _errorMessage() => Padding(
    padding: const EdgeInsets.fromLTRB(20, 12, 20, 0),
    child: Text(_error, style: const TextStyle(color: _danger, height: 1.45)),
  );

  Widget _evaluationCard() => Padding(
    padding: const EdgeInsets.fromLTRB(20, 18, 20, 20),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const _Eyebrow('02 · 문장 확인'),
        const SizedBox(height: 8),
        if (_keptOriginal) ...[
          const Text(
            '이미 좋은 문장이에요. 원문 그대로 사용해도 좋아요.',
            key: Key('kept-original'),
            style: TextStyle(color: _green, height: 1.5),
          ),
          const SizedBox(height: 10),
          SelectableText(_messageController.text.trim()),
        ] else if (_result == null) ...[
          const Text('충분히 좋은 문장이에요. 그래도 수정해 볼까요?'),
        ],
        if (_result == null) ...[
          const SizedBox(height: 10),
          _rewriteButton(),
          TextButton(
            onPressed: _submitting
                ? null
                : () => setState(() {
                    _keptOriginal = true;
                    _error = '';
                  }),
            child: const Text('수정하지 않고 그대로 쓸게요'),
          ),
        ],
      ],
    ),
  );

  Widget _resultCard() => Padding(
    padding: const EdgeInsets.fromLTRB(20, 18, 20, 24),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            const Expanded(
              child: Text(
                '교정 결과',
                style: TextStyle(
                  color: _ink,
                  fontSize: 16,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            IconButton(
              tooltip: _speaking ? '읽기 중지' : '결과 읽어주기',
              constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
              onPressed: _speakResult,
              icon: Icon(
                _speaking ? Icons.stop_rounded : Icons.volume_up_rounded,
              ),
              color: _ink,
            ),
            IconButton(
              tooltip: '결과 복사',
              constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
              onPressed: () async {
                await Clipboard.setData(
                  ClipboardData(text: _result!.corrected),
                );
                if (!mounted) return;
                ScaffoldMessenger.of(
                  context,
                ).showSnackBar(const SnackBar(content: Text('교정된 문장을 복사했어요.')));
              },
              icon: const Icon(Icons.copy_rounded),
              color: _ink,
            ),
          ],
        ),
        const SizedBox(height: 10),
        TextChangeComparison(
          original: _messageController.text.trim(),
          corrected: _result!.corrected,
        ),
        const SizedBox(height: 16),
        const _Eyebrow('수정 포인트'),
        const SizedBox(height: 6),
        Text(
          _result!.reason,
          style: const TextStyle(color: _muted, height: 1.55),
        ),
        const SizedBox(height: 16),
        OutlinedButton.icon(
          onPressed: widget.voiceEnabled ? _openVoicePractice : null,
          icon: const Icon(Icons.mic_none_rounded),
          label: const Text('원문과 교정 문장 녹음 비교'),
        ),
        const Divider(height: 30, color: _line),
        const _Eyebrow('추가 수정 요청 · 텍스트 전용'),
        const SizedBox(height: 8),
        TextField(
          key: const Key('refinement-input'),
          controller: _refinementController,
          enabled: !_refining,
          maxLength: 500,
          minLines: 2,
          maxLines: 4,
          decoration: const InputDecoration(
            hintText: '예: 더 짧게 해줘. 마지막은 부드러운 질문으로 바꿔줘.',
          ),
        ),
        const SizedBox(height: 10),
        OutlinedButton.icon(
          onPressed: _refining ? null : _refine,
          icon: _refining
              ? const SizedBox.square(
                  dimension: 18,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
              : const Icon(Icons.edit_outlined),
          label: Text(_refining ? '추가 수정 중…' : '요청 반영해서 다시 수정'),
        ),
      ],
    ),
  );
}

class UpsistHome extends StatefulWidget {
  const UpsistHome({super.key});
  @override
  State<UpsistHome> createState() => _UpsistHomeState();
}

typedef _VoiceSettingsState = ({bool disabled, bool saving, String error});

class _UpsistHomeState extends State<UpsistHome> {
  bool _settingsOpen = false;
  bool _voiceDisabled = true, _loadingVoice = true, _savingVoice = false;
  String _voiceSettingError = '';
  final _settingsNotifier = ValueNotifier<_VoiceSettingsState>((
    disabled: true,
    saving: false,
    error: '',
  ));

  @override
  void initState() {
    super.initState();
    _loadVoiceSetting();
  }

  @override
  void dispose() {
    _settingsNotifier.dispose();
    super.dispose();
  }

  void _syncSettingsNotifier() {
    _settingsNotifier.value = (
      disabled: _voiceDisabled,
      saving: _savingVoice,
      error: _voiceSettingError,
    );
  }

  Future<void> _loadVoiceSetting() async {
    try {
      final disabled = await VoiceFeatureSettings.loadDisabled();
      if (mounted) {
        setState(() => _voiceDisabled = disabled);
        _syncSettingsNotifier();
      }
    } catch (_) {
      if (mounted) {
        setState(
          () => _voiceSettingError = '음성 기능 설정을 읽지 못했어요. 설정에서 다시 설정해 주세요.',
        );
        _syncSettingsNotifier();
      }
    } finally {
      if (mounted) setState(() => _loadingVoice = false);
    }
  }

  Future<void> _setVoiceDisabled(bool? value) async {
    if (value == null || _savingVoice) return;
    setState(() {
      _savingVoice = true;
      _voiceSettingError = '';
    });
    _syncSettingsNotifier();
    try {
      await VoiceFeatureSettings.saveDisabled(value);
      if (mounted) {
        setState(() => _voiceDisabled = value);
        _syncSettingsNotifier();
      }
    } catch (_) {
      if (mounted) {
        setState(
          () => _voiceSettingError = '음성 기능 설정을 저장하지 못했어요. 다시 시도해 주세요.',
        );
        _syncSettingsNotifier();
      }
    } finally {
      if (mounted) {
        setState(() => _savingVoice = false);
        _syncSettingsNotifier();
      }
    }
  }

  Future<void> _openSettingsSheet() async {
    FocusManager.instance.primaryFocus?.unfocus();
    if (_settingsOpen || !mounted) return;
    setState(() => _settingsOpen = true);
    try {
      await showModalBottomSheet<void>(
        context: context,
        isScrollControlled: true,
        useSafeArea: true,
        isDismissible: true,
        enableDrag: false,
        barrierColor: Colors.black54,
        backgroundColor: Colors.transparent,
        builder: (sheetContext) => _SettingsBottomSheet(
          stateListenable: _settingsNotifier,
          onToggleVoiceDisabled: _setVoiceDisabled,
          onOpenHistory: () => Navigator.of(sheetContext).push(
            MaterialPageRoute<void>(
              builder: (_) => const CorrectionHistoryPage(),
            ),
          ),
        ),
      );
    } finally {
      if (mounted) setState(() => _settingsOpen = false);
    }
  }

  @override
  Widget build(BuildContext context) => _loadingVoice
      ? const Scaffold(body: Center(child: CircularProgressIndicator()))
      : RewritePage(
          key: const ValueKey('rewrite-page'),
          active: !_settingsOpen,
          voiceEnabled: !_voiceDisabled,
          onOpenSettings: _openSettingsSheet,
        );
}

class _SettingsBottomSheet extends StatefulWidget {
  const _SettingsBottomSheet({
    required this.stateListenable,
    required this.onToggleVoiceDisabled,
    required this.onOpenHistory,
  });

  final ValueNotifier<_VoiceSettingsState> stateListenable;
  final Future<void> Function(bool?) onToggleVoiceDisabled;
  final VoidCallback onOpenHistory;

  @override
  State<_SettingsBottomSheet> createState() => _SettingsBottomSheetState();
}

class _SettingsBottomSheetState extends State<_SettingsBottomSheet>
    with SingleTickerProviderStateMixin {
  late final AnimationController _springController;
  Animation<double>? _springAnimation;
  double _dragOffset = 0;
  double _dragStartY = 0;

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
    final sheetHeight = context.size?.height ?? 320.0;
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

  @override
  Widget build(BuildContext context) {
    final maxHeight = MediaQuery.sizeOf(context).height * 0.85;
    return ConstrainedBox(
      constraints: BoxConstraints(maxHeight: maxHeight),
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
                key: const Key('settings-drag-header'),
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
                        key: const Key('settings-drag-handle'),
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
                      child: Row(
                        children: [
                          Text(
                            '설정',
                            style: TextStyle(
                              color: _ink,
                              fontSize: 20,
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                        ],
                      ),
                    ),
                    const Divider(height: 1, color: _line),
                  ],
                ),
              ),
              Flexible(
                child: SafeArea(
                  top: false,
                  child: ValueListenableBuilder<_VoiceSettingsState>(
                    valueListenable: widget.stateListenable,
                    builder: (context, state, _) => SingleChildScrollView(
                      padding: const EdgeInsets.fromLTRB(20, 8, 20, 16),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          VoiceFeatureOption(
                            disabled: state.disabled,
                            onChanged: state.saving
                                ? null
                                : widget.onToggleVoiceDisabled,
                          ),
                          if (state.error.isNotEmpty)
                            Padding(
                              padding: const EdgeInsets.only(top: 6),
                              child: Text(
                                state.error,
                                style: const TextStyle(color: _danger),
                              ),
                            ),
                          const Divider(height: 20, color: _line),
                          ListTile(
                            contentPadding: EdgeInsets.zero,
                            leading: const Icon(
                              Icons.history_rounded,
                              color: _ink,
                            ),
                            title: const Text(
                              '교정 로그',
                              style: TextStyle(
                                fontWeight: FontWeight.w600,
                                color: _ink,
                              ),
                            ),
                            subtitle: const Text(
                              '이 기기에 저장한 교정 기록',
                              style: TextStyle(color: _muted, fontSize: 13),
                            ),
                            trailing: const Icon(
                              Icons.chevron_right,
                              color: _muted,
                            ),
                            onTap: widget.onOpenHistory,
                          ),
                          const SizedBox(height: 12),
                          const Text(
                            'UPsist $upsistAppVersion',
                            key: Key('settings-app-version'),
                            style: TextStyle(color: _muted, fontSize: 12),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _Eyebrow extends StatelessWidget {
  const _Eyebrow(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => Text(
    text,
    style: const TextStyle(
      color: _ink,
      fontSize: 12,
      fontWeight: FontWeight.w600,
    ),
  );
}

const _sectionHeading = TextStyle(
  color: _ink,
  fontSize: 22,
  fontWeight: FontWeight.w700,
  height: 1.3,
);
