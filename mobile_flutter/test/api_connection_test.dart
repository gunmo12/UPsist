import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:upsist_mobile/main.dart';
import 'package:upsist_mobile/app_auth.dart';

void main() {
  test(
    'API accepts Cloud Run origin but rejects paths, credentials and queries',
    () {
      expect(validateServerUrl('https://api.example.com/'), isNull);
      expect(validateServerUrl('http://10.0.2.2:8080'), isNull);
      for (final url in [
        'https://user:pass@api.example.com',
        'https://api.example.com/path',
        'https://api.example.com?token=value',
        'https://api.example.com#fragment',
        'http://api.example.com',
      ]) {
        expect(validateServerUrl(url), isNotNull);
      }
    },
  );

  test(
    'App sends application credential to API, not model configuration',
    () async {
      final api = UpsistApi(
        client: FirebaseAuthClient(
          origin: Uri.parse('https://api.example.com'),
          identity: _TestIdentity(),
          inner: MockClient((request) async {
            expect(
              request.url.toString(),
              'https://api.example.com/health',
            );
            expect(request.headers['Authorization'], 'Bearer runtime-id-token');
            expect(request.url.toString(), isNot(contains('trycloudflare')));
            return http.Response(
              '{"status":"ok","model":"Qwen/Qwen3.5-4B"}',
              200,
            );
          }),
        ),
      );
      await api.checkHealth(
        const ServerSettings(
          serverUrl: 'https://api.example.com',
        ),
      );
      api.close();
    },
  );

  test('An identity failure keeps the automatic authentication message', () async {
    const failure = AppAuthenticationException();
    final api = UpsistApi(client: MockClient((_) async => throw failure));
    addTearDown(api.close);
    await expectLater(
      api.checkHealth(const ServerSettings()),
      throwsA(
        isA<UpsistApiException>().having(
          (error) => error.message,
          'message',
          failure.toString(),
        ),
      ),
    );
  });

  test('Offline model error is shown safely', () async {
    final api = UpsistApi(
      client: MockClient(
        (_) async => http.Response('{"detail":"Model offline"}', 503),
      ),
    );
    expect(
      api.checkHealth(
        const ServerSettings(serverUrl: 'https://api.example.com'),
      ),
      throwsA(
        isA<UpsistApiException>().having(
          (error) => error.message,
          'message',
          'Model offline',
        ),
      ),
    );
    api.close();
  });
}

class _TestIdentity implements AppTokenProvider {
  @override
  Future<String> token({bool forceRefresh = false}) async => 'runtime-id-token';
}
