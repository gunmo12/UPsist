import 'package:flutter/material.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'dart:convert';
import 'dart:async';
import 'package:upsist_mobile/main.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('fresh installation uses fixed API without bundled secret', () {
    const settings = ServerSettings();
    expect(
      settings.serverUrl,
      'https://api.example.com',
    );
  });

  testWidgets('fresh app opens correction page without server setup dialog', (
    tester,
  ) async {
    FlutterSecureStorage.setMockInitialValues({});
    await tester.pumpWidget(const MaterialApp(home: RewritePage()));
    await tester.pumpAndSettle();
    expect(find.text('UPsist API 서버를 연결해 주세요.'), findsNothing);
    expect(find.byKey(const Key('start-correction')), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
  });

  testWidgets('authentication failure never asks for manual connection', (
    tester,
  ) async {
    FlutterSecureStorage.setMockInitialValues({
      'upsist.accessToken': 'legacy-app-token',
    });
    final api = UpsistApi(
      client: MockClient(
        (_) async => http.Response('{"detail":"invalid credential"}', 401),
      ),
    );
    await tester.pumpWidget(MaterialApp(home: RewritePage(api: api)));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField).first, '하루만 연장해 주세요.');
    await tester.ensureVisible(find.byKey(const Key('start-correction')));
    await tester.tap(find.byKey(const Key('start-correction')));
    await tester.pumpAndSettle();
    expect(find.textContaining('최신 설치 파일'), findsOneWidget);
    expect(find.byType(BottomSheet), findsNothing);
    expect(find.text('앱 접근 토큰'), findsNothing);
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
  });

  testWidgets('closing connection status ignores a late health response', (
    tester,
  ) async {
    FlutterSecureStorage.setMockInitialValues({
      'upsist.accessToken': 'legacy-app-token',
    });
    final response = Completer<http.Response>();
    final api = UpsistApi(client: MockClient((_) => response.future));
    await tester.pumpWidget(MaterialApp(home: RewritePage(api: api)));
    await tester.pumpAndSettle();
    await tester.tap(find.byTooltip('연결 상태'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('연결 다시 확인'));
    await tester.pump();
    await tester.tap(find.text('닫기'));
    await tester.pumpAndSettle();
    response.complete(http.Response('{"status":"ok"}', 200));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
    expect(find.byType(BottomSheet), findsNothing);
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
  });

  testWidgets('connection failure and retry never expose credential fields', (
    tester,
  ) async {
    FlutterSecureStorage.setMockInitialValues({
      'upsist.accessToken': 'legacy-app-token',
    });
    var requests = 0;
    final api = UpsistApi(
      client: MockClient((request) async {
        expect(
          request.url.host,
          Uri.parse(const ServerSettings().serverUrl).host,
        );
        requests++;
        return http.Response(
          jsonEncode(
            requests == 1 ? {'detail': '잠시 후 다시 시도해 주세요.'} : {'status': 'ok'},
          ),
          requests == 1 ? 503 : 200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }),
    );
    await tester.pumpWidget(MaterialApp(home: RewritePage(api: api)));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField).first, '하루만 연장해 주세요.');
    await tester.tap(find.byTooltip('연결 상태'));
    await tester.pumpAndSettle();
    final sheet = find.byType(BottomSheet);
    expect(
      find.descendant(of: sheet, matching: find.byType(EditableText)),
      findsNothing,
    );
    expect(find.text('서버 주소'), findsNothing);
    expect(find.text('앱 접근 토큰'), findsNothing);
    await tester.tap(find.text('연결 다시 확인'));
    await tester.pumpAndSettle();
    expect(find.text('잠시 후 다시 시도해 주세요.'), findsOneWidget);
    expect(
      find.descendant(of: sheet, matching: find.byType(EditableText)),
      findsNothing,
    );
    await tester.tap(find.text('연결 다시 확인'));
    await tester.pumpAndSettle();
    expect(find.text('연결됐어요.'), findsOneWidget);
    await tester.tap(find.text('닫기'));
    await tester.pumpAndSettle();
    expect(
      tester.widget<TextField>(find.byType(TextField).first).controller!.text,
      '하루만 연장해 주세요.',
    );
    expect(requests, 2);
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
  });

  testWidgets('missing connection information never opens input settings', (
    tester,
  ) async {
    FlutterSecureStorage.setMockInitialValues({});
    var requests = 0;
    final api = UpsistApi(
      client: MockClient((request) async {
        requests++;
        return http.Response('{"status":"ok"}', 200);
      }),
    );
    await tester.pumpWidget(MaterialApp(home: RewritePage(api: api)));
    await tester.pumpAndSettle();
    await tester.tap(find.byTooltip('연결 상태'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('연결 다시 확인'));
    await tester.pumpAndSettle();
    expect(
      find.descendant(
        of: find.byType(BottomSheet),
        matching: find.byType(EditableText),
      ),
      findsNothing,
    );
    expect(requests, 1);
    await tester.pumpWidget(const SizedBox());
    await tester.pumpAndSettle();
  });
}
