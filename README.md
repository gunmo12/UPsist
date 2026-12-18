# UPsist

발표를 준비할 때 쓴 문장을 다듬고, 녹음한 목소리를 다시 들으며 말하기를 연습하는 캡스톤 프로젝트입니다. Android 에뮬레이터에서 앱을 실행해 확인했습니다.

## 개발 과정과 테스트 기록

[개발 과정](DEVELOPMENT.md) · [날짜별 변경 이력](CHANGELOG.md) · [문제와 해결 과정](TROUBLESHOOTING.md) · [테스트 결과](TESTING.md) · [남은 과제](LIMITATIONS.md)

## 주요 기능

- 발표 원고를 입력하고 교정 전후의 문장을 비교할 수 있습니다.
- 녹음하거나 음성 파일을 불러와 말하는 속도와 높낮이를 확인할 수 있습니다.
- 인식한 어절을 선택해 음성을 조절하고 결과를 들어 볼 수 있습니다.

## 소스 살펴보기

| 구성 | 위치 |
| --- | --- |
| Flutter 앱과 화면 | [mobile_flutter/lib](mobile_flutter/lib) |
| 문장 교정과 음성 처리 | [colab-server/app](colab-server/app) |
| Colab 실행 방법 | [서버 안내](colab-server/README.md) |
| 웹 문장 교정 화면 | [src/app](src/app) |

## Android 앱 실행

제출용 소스에는 실제 서버 주소와 Firebase 설정을 포함하지 않았습니다. 앱에서 교정 기능을 사용하려면 별도로 API 서버와 Firebase 인증을 설정해야 합니다.

1. Flutter SDK와 Android SDK를 설치하고 Android 에뮬레이터를 시작합니다.
2. Firebase에서 패키지 이름 `com.upsist.mobile`로 Android 앱을 등록하고 Authentication에서 익명 로그인을 활성화합니다. 설정 파일을 `mobile_flutter/android/app/google-services.json`에 저장합니다.
3. `mobile_flutter` 폴더에서 아래 명령을 실행합니다. 예시 주소는 직접 준비한 HTTPS API 주소로 바꿔 주세요.

```sh
flutter pub get
flutter run --dart-define=UPSIST_API_URL=https://api.example.com
```

## 웹 화면 실행

저장소 최상위 폴더에서 `.env.example`을 `.env.local`로 복사하고 본인의 DeepSeek API 키를 설정합니다. `npm ci`와 `npm run dev`를 차례로 실행한 뒤 http://localhost:3000 에서 확인할 수 있습니다. 외부 API 사용 시 요금이 발생할 수 있습니다.
