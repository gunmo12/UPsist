import 'dart:convert';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:upsist_mobile/main.dart';

void main() {
  for (final recipient in [
    '陌生인',
    '친구友',
    'stranger',
    '친구\u200b',
    '후보1',
    'HR 담당자',
  ]) {
    test('recommendation language validation: $recipient', () async {
      final api = UpsistApi(
        client: MockClient(
          (_) async => http.Response(
            jsonEncode({
              'recipients': [recipient, '교수님', '친구'],
              'purposes': ['부탁', '사과', '안내'],
              'tones': ['정중하게', '부드럽게', '간단하게'],
            }),
            200,
            headers: {'content-type': 'application/json; charset=utf-8'},
          ),
        ),
      );
      final result = api.analyze(
        const ServerSettings(
          serverUrl: 'https://test.run.app',
        ),
        situation: '',
        message: '안녕하세요',
      );
      if (recipient == 'HR 담당자') {
        expect((await result).recipients.first, recipient);
      } else {
        await expectLater(result, throwsA(isA<UpsistApiException>()));
      }
    });
  }
}
