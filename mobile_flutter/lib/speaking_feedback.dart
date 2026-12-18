import 'package:flutter/material.dart';

Map<String, int> fillerCandidates(String transcript) {
  final counts = <String, int>{};
  for (final match in RegExp(
    r'(?<![가-힣a-zA-Z0-9])(?:으?음+|어+)(?![가-힣a-zA-Z0-9])',
  ).allMatches(transcript)) {
    final word = match.group(0)!;
    counts[word] = (counts[word] ?? 0) + 1;
  }
  return counts;
}

class SpeakingMetrics {
  const SpeakingMetrics(
    this.duration,
    this.speed,
    this.pauses,
    this.quietRatio,
  );
  final double duration;
  final double? speed;
  final int pauses;
  final double quietRatio;
  factory SpeakingMetrics.fromJson(Map<String, dynamic> json) {
    double number(String key, double min, double max) {
      final n = json[key];
      if (n is! num || !n.isFinite || n < min || n > max) {
        throw const FormatException('말하기 분석 응답을 확인하지 못했어요.');
      }
      return n.toDouble();
    }

    final duration = number('duration_seconds', 1, 20);
    final speed = json['syllables_per_second'] == null
        ? null
        : number('syllables_per_second', 0, 1000);
    final pauses = number('pause_count', 0, 1000);
    if (pauses != pauses.roundToDouble()) {
      throw const FormatException('쉼 횟수 응답을 확인하지 못했어요.');
    }
    return SpeakingMetrics(
      duration,
      speed,
      pauses.toInt(),
      number('quiet_ratio', 0, 1),
    );
  }
}

class SpeakingFeedback extends StatelessWidget {
  const SpeakingFeedback({
    super.key,
    required this.transcript,
    this.metrics,
    required this.onAnalyze,
    this.error = '',
  });
  final String transcript, error;
  final SpeakingMetrics? metrics;
  final VoidCallback? onAnalyze;

  @override
  Widget build(BuildContext context) {
    final fillers = fillerCandidates(transcript);
    final data = metrics;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text(
          '말하기 피드백',
          style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
        ),
        const SizedBox(height: 8),
        Text(
          fillers.isEmpty
              ? '받아쓰기에서 추임새 후보를 찾지 못했어요.'
              : '추임새 후보: ${fillers.entries.map((e) => '“${e.key}” ${e.value}회').join(' · ')}',
        ),
        const Text(
          '받아쓰기에서 빠지거나 의미 있는 단어일 수 있어요. 원본을 들으며 확인해 주세요.',
          style: TextStyle(fontSize: 12),
        ),
        if (data != null) ...[
          const SizedBox(height: 12),
          Text('녹음 길이: ${data.duration.toStringAsFixed(1)}초'),
          Text(
            '말 빠르기 추정: ${data.speed == null ? '측정 불가' : '${data.speed!.toStringAsFixed(1)} 음절/초'}',
          ),
          Text(
            '쉼 추정: ${data.pauses}회 · 내부 저음량 ${(data.quietRatio * 100).toStringAsFixed(0)}%',
          ),
          const SizedBox(height: 6),
          const Text(
            '속도는 받아쓴 한국어 음절 수 ÷ 전체 녹음 길이예요. 쉼은 앞뒤 무음을 제외한 0.3초 이상 저음량 구간으로, 실제 쉼과 다를 수 있어요.',
            style: TextStyle(fontSize: 12),
          ),
          const SizedBox(height: 6),
          const Text(
            '원본을 듣고 문장 끝이나 의미가 바뀌는 곳에서 잠깐 쉬어 보세요. 다시 녹음해 편하게 전달되는지 비교해 보세요.',
          ),
        ],
        OutlinedButton.icon(
          onPressed: onAnalyze,
          icon: const Icon(Icons.speed),
          label: Text(data == null ? '말 빠르기·쉼 분석하기' : '말하기 다시 분석하기'),
        ),
        if (error.isNotEmpty)
          Text(error, style: const TextStyle(color: Colors.red)),
      ],
    );
  }
}
