import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';

class CorrectionHistory {
  static const storageKey = 'upsist.correctionHistory';
  static const _storage = FlutterSecureStorage();
  static Future<void>? _pending;

  static Future<List<Map<String, dynamic>>> load() async {
    final raw = await _storage.read(key: storageKey);
    if (raw == null || raw.trim().isEmpty) return [];
    final decoded = jsonDecode(raw);
    if (decoded is! List) return [];
    return [
      for (final item in decoded)
        if (item is Map &&
            item['original'] is String &&
            item['corrected'] is String &&
            item['mode'] is String &&
            item['createdAt'] is String)
          <String, dynamic>{
            'original': item['original'] as String,
            'corrected': item['corrected'] as String,
            'mode': item['mode'] as String,
            'instruction': item['instruction'] is String
                ? item['instruction'] as String
                : '',
            'createdAt': item['createdAt'] as String,
          },
    ];
  }

  static Future<void> add({
    required String original,
    required String corrected,
    required bool voiceMode,
    String instruction = '',
  }) {
    final entry = <String, dynamic>{
      'original': original,
      'corrected': corrected,
      'mode': voiceMode ? '음성' : '텍스트',
      'instruction': instruction,
      'createdAt': DateTime.now().toUtc().toIso8601String(),
    };
    Future<void> write() async {
      List<Map<String, dynamic>> entries;
      try {
        entries = await load();
      } on FormatException {
        entries = [];
      }
      entries.insert(0, entry);
      await _storage.write(
        key: storageKey,
        value: jsonEncode(entries.take(100).toList()),
      );
    }

    final previous = _pending;
    final operation = previous == null
        ? write()
        : previous.then(
            (_) => write(),
            onError: (Object _, StackTrace __) => write(),
          );
    _pending = operation;
    return operation.whenComplete(() {
      if (identical(_pending, operation)) _pending = null;
    });
  }
}

class CorrectionHistoryPage extends StatefulWidget {
  const CorrectionHistoryPage({super.key});
  @override
  State<CorrectionHistoryPage> createState() => _CorrectionHistoryPageState();
}

class _CorrectionHistoryPageState extends State<CorrectionHistoryPage> {
  late final _entries = CorrectionHistory.load();

  String _date(String value) {
    final parsed = DateTime.tryParse(value);
    if (parsed == null) return value;
    final date = parsed.toLocal();
    String two(int n) => n.toString().padLeft(2, '0');
    return '${date.year}.${two(date.month)}.${two(date.day)} ${two(date.hour)}:${two(date.minute)}';
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('교정 로그')),
    body: FutureBuilder<List<Map<String, dynamic>>>(
      future: _entries,
      builder: (context, snapshot) {
        if (snapshot.hasError)
          return const Center(child: Text('교정 로그를 불러오지 못했어요.'));
        if (!snapshot.hasData)
          return const Center(child: CircularProgressIndicator());
        final entries = snapshot.data!;
        if (entries.isEmpty)
          return const Center(child: Text('아직 저장된 교정 로그가 없어요.'));
        return ListView.builder(
          padding: const EdgeInsets.all(16),
          itemCount: entries.length,
          itemBuilder: (context, index) {
            final entry = entries[index];
            return Card(
              child: ExpansionTile(
                title: Text(
                  entry['corrected'] as String,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                ),
                subtitle: Text(
                  '${entry['mode']} · ${_date(entry['createdAt'] as String)}',
                ),
                childrenPadding: const EdgeInsets.all(16),
                expandedCrossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    '원문',
                    style: TextStyle(fontWeight: FontWeight.bold),
                  ),
                  SelectableText(entry['original'] as String),
                  const SizedBox(height: 12),
                  const Text(
                    '교정 결과',
                    style: TextStyle(fontWeight: FontWeight.bold),
                  ),
                  SelectableText(entry['corrected'] as String),
                  if ((entry['instruction'] as String).isNotEmpty) ...[
                    const SizedBox(height: 12),
                    const Text(
                      '추가 수정 요청',
                      style: TextStyle(fontWeight: FontWeight.bold),
                    ),
                    SelectableText(entry['instruction'] as String),
                  ],
                ],
              ),
            );
          },
        );
      },
    ),
  );
}
