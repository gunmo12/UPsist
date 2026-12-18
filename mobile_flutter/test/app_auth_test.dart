import 'dart:async';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:upsist_mobile/app_auth.dart';

class _Identity implements AppTokenProvider {
  final calls = <bool>[];
  Completer<String>? pending;
  @override
  Future<String> token({bool forceRefresh = false}) async {
    calls.add(forceRefresh);
    return pending?.future ??
        (forceRefresh ? 'renewed-id-token' : 'runtime-id-token');
  }
}

void main() {
  test(
    'every endpoint uses runtime identity and repeats a 401 once with same body',
    () async {
      final identity = _Identity();
      final bodies = <String>[];
      final client = FirebaseAuthClient(
        identity: identity,
        inner: MockClient((request) async {
          bodies.add(request.body);
          expect(request.followRedirects, isFalse);
          expect(
            request.headers['Authorization'],
            bodies.length == 1
                ? 'Bearer runtime-id-token'
                : 'Bearer renewed-id-token',
          );
          return http.Response('{}', bodies.length == 1 ? 401 : 200);
        }),
      );
      final response = await client.post(
        Uri.parse('$upsistApiOrigin/voice/prosody/v2/analyze'),
        body: '{"audio":"bounded-test"}',
        headers: {'Authorization': 'Bearer retired-secret'},
      );
      expect(response.statusCode, 200);
      expect(bodies, ['{"audio":"bounded-test"}', '{"audio":"bounded-test"}']);
      expect(identity.calls, [false, true]);
      client.close();
    },
  );

  test(
    'permanent rejection never loops or falls back to a shared token',
    () async {
      final identity = _Identity();
      var requests = 0;
      final client = FirebaseAuthClient(
        identity: identity,
        inner: MockClient((request) async {
          requests++;
          expect(request.headers['Authorization'], isNot(contains('shared')));
          return http.Response('{}', 401);
        }),
      );
      expect(
        (await client.get(Uri.parse('$upsistApiOrigin/health'))).statusCode,
        401,
      );
      expect(requests, 2);
      client.close();
    },
  );

  test('tokens are never obtained or sent for another origin', () async {
    final identity = _Identity();
    final client = FirebaseAuthClient(
      identity: identity,
      inner: MockClient((_) async => throw StateError('must not send')),
    );
    for (final url in [
      'https://other.run.app/health',
      'https://test.trycloudflare.com/health',
      'http://api.example.com/health',
    ]) {
      await expectLater(
        client.get(Uri.parse(url)),
        throwsA(isA<http.ClientException>()),
      );
    }
    expect(identity.calls, isEmpty);
    client.close();
  });

  test(
    'closing while authentication is pending prevents an outgoing request',
    () async {
      final identity = _Identity()..pending = Completer<String>();
      var requests = 0;
      final client = FirebaseAuthClient(
        identity: identity,
        inner: MockClient((_) async {
          requests++;
          return http.Response('{}', 200);
        }),
      );
      final result = client.get(Uri.parse('$upsistApiOrigin/health'));
      final check = expectLater(result, throwsA(isA<http.ClientException>()));
      await Future<void>.delayed(Duration.zero);
      client.close();
      identity.pending!.complete('runtime-id-token');
      await check;
      expect(requests, 0);
    },
  );
}
