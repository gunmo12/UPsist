import 'package:flutter_test/flutter_test.dart';
import 'package:upsist_mobile/text_changes.dart';
import 'package:upsist_mobile/speaking_feedback.dart';

void main() {
  test('comparison preserves Korean, repeated words, spacing and emoji', () {
    for (final pair in [
      ['교수님 하루만 미뤄줘요', '교수님 하루만 연장해 주실까요?'],
      ['말 말  😊', '말 다른 말 😊'],
      ['', '안녕하세요'],
      ['안녕하세요', ''],
      ['같은 문장', '같은 문장'],
    ]) {
      final changes = TextChanges(pair[0], pair[1]);
      expect(changes.before.join(), pair[0]);
      expect(changes.after.join(), pair[1]);
      final unchangedBefore = [
        for (var i = 0; i < changes.before.length; i++)
          if (!changes.removed[i]) changes.before[i],
      ];
      final unchangedAfter = [
        for (var i = 0; i < changes.after.length; i++)
          if (!changes.added[i]) changes.after[i],
      ];
      expect(unchangedBefore, unchangedAfter);
      if (pair[0] == pair[1]) expect(changes.added.any((v) => v), isFalse);
    }
    final diff = TextChanges('교수님 하루만 미뤄줘요', '교수님 하루만 연장해 주실까요?');
    expect(
      [
        for (var i = 0; i < diff.before.length; i++)
          if (diff.removed[i]) diff.before[i],
      ].join(),
      '미뤄줘요',
    );
  });
  test('large comparisons use bounded fallback without changing text', () {
    final original = List.filled(600, '말 ').join();
    final corrected = '${original}끝';
    final changes = TextChanges(original, corrected);
    expect(changes.before.join(), original);
    expect(changes.after.join(), corrected);
    expect(changes.after.last, '끝');
    expect(changes.added.last, isTrue);
  });
  test('filler candidates do not match parts of meaningful words', () {
    expect(fillerCandidates('음, 어... 음. 음악 어머니 다음 처음'), {'음': 2, '어': 1});
    expect(fillerCandidates('저기 있는 음악을 틀어 주세요'), isEmpty);
  });
  test(
    'speaking metrics reject invalid values rather than showing false numbers',
    () {
      final json = <String, dynamic>{
        'duration_seconds': 3,
        'syllables_per_second': 4.2,
        'pause_count': 1,
        'quiet_ratio': 0.2,
      };
      expect(SpeakingMetrics.fromJson(json).pauses, 1);
      expect(
        SpeakingMetrics.fromJson({...json, 'syllables_per_second': null}).speed,
        isNull,
      );
      for (final bad in [
        {...json, 'syllables_per_second': double.nan},
        {...json, 'quiet_ratio': 2},
        {...json, 'pause_count': 0.5},
        {...json, 'duration_seconds': -1},
      ]) {
        expect(() => SpeakingMetrics.fromJson(bad), throwsFormatException);
      }
    },
  );
}
