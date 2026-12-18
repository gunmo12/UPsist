import 'dart:async';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:http/http.dart' as http;

const upsistApiOrigin = String.fromEnvironment(
  'UPSIST_API_URL',
  defaultValue: 'https://api.example.com',
);

abstract interface class AppTokenProvider {
  Future<String> token({bool forceRefresh = false});
}

class AppAuthenticationException implements Exception {
  const AppAuthenticationException();
  @override
  String toString() => '자동 인증에 연결하지 못했어요. 인터넷을 확인하고 다시 시도해 주세요.';
}

class FirebaseIdentity implements AppTokenProvider {
  FirebaseIdentity._();
  static final instance = FirebaseIdentity._();
  Future<void>? _preparing;

  Future<void> _prepare() async {
    if (Firebase.apps.isEmpty) await Firebase.initializeApp();
    final auth = FirebaseAuth.instance;
    if (auth.currentUser == null) await auth.signInAnonymously();
  }

  @override
  Future<String> token({bool forceRefresh = false}) async {
    try {
      // Concurrent text/audio requests share one anonymous sign-in operation.
      _preparing ??= _prepare();
      try {
        await _preparing;
      } catch (_) {
        _preparing = null;
        rethrow;
      }
      if (FirebaseAuth.instance.currentUser == null) {
        _preparing = null;
        await _prepare();
      }
      final user = FirebaseAuth.instance.currentUser;
      if (user == null) throw const AppAuthenticationException();
      final value = await user.getIdToken(forceRefresh);
      if (value == null || value.isEmpty)
        throw const AppAuthenticationException();
      return value;
    } catch (_) {
      // Never log tokens, provider errors or account details in the product UI.
      throw const AppAuthenticationException();
    }
  }
}

/// Runtime-issued ID tokens only. No shared APP token, login UI or model endpoint.
class FirebaseAuthClient extends http.BaseClient {
  FirebaseAuthClient({
    http.Client? inner,
    AppTokenProvider? identity,
    Uri? origin,
  }) : _inner = inner ?? http.Client(),
       _identity = identity ?? FirebaseIdentity.instance,
       _origin = origin ?? Uri.parse(upsistApiOrigin);
  final http.Client _inner;
  final AppTokenProvider _identity;
  final Uri _origin;
  bool _closed = false;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    if (_closed) throw http.ClientException('Client closed');
    if (request.url.origin != _origin.origin ||
        request.url.scheme != 'https' ||
        request.url.userInfo.isNotEmpty) {
      throw http.ClientException(
        'Authentication destination is not the fixed API',
      );
    }
    final body = await request.finalize().toBytes();
    for (var attempt = 0; attempt < 2; attempt++) {
      final token = await _identity.token(forceRefresh: attempt == 1);
      if (_closed) throw http.ClientException('Client closed');
      final headers = Map<String, String>.from(request.headers)
        ..removeWhere((name, _) => name.toLowerCase() == 'authorization');
      final copy = http.Request(request.method, request.url)
        ..headers.addAll(headers)
        ..headers['Authorization'] = 'Bearer $token'
        ..bodyBytes = body
        ..followRedirects = false;
      final response = await _inner.send(copy);
      if (response.statusCode != 401 || attempt == 1) return response;
      await response.stream.drain<void>();
    }
    throw const AppAuthenticationException();
  }

  @override
  void close() {
    _closed = true;
    _inner.close();
  }
}
