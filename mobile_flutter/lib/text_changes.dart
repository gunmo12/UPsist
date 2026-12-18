import 'dart:typed_data';
import 'package:flutter/material.dart';

class TextChanges {
  TextChanges(String original, String corrected)
    : before = _tokens(original),
      after = _tokens(corrected) {
    removed = List.filled(before.length, true);
    added = List.filled(after.length, true);
    // Bound work for unusual whitespace-heavy input as well as normal sentences.
    if (before.length * after.length > 250000) {
      var i = 0;
      while (i < before.length && i < after.length && before[i] == after[i]) {
        removed[i] = added[i] = false;
        i++;
      }
      var a = before.length - 1, b = after.length - 1;
      while (a >= i && b >= i && before[a] == after[b]) {
        removed[a--] = added[b--] = false;
      }
      return;
    }
    final widths = after.length + 1;
    final lengths = Uint16List((before.length + 1) * widths);
    for (var i = before.length - 1; i >= 0; i--) {
      for (var j = after.length - 1; j >= 0; j--) {
        final down = lengths[(i + 1) * widths + j];
        final right = lengths[i * widths + j + 1];
        lengths[i * widths + j] = before[i] == after[j]
            ? lengths[(i + 1) * widths + j + 1] + 1
            : (down > right ? down : right);
      }
    }
    var i = 0, j = 0;
    while (i < before.length && j < after.length) {
      if (before[i] == after[j]) {
        removed[i++] = added[j++] = false;
      } else if (lengths[(i + 1) * widths + j] >= lengths[i * widths + j + 1]) {
        i++;
      } else {
        j++;
      }
    }
  }
  final List<String> before, after;
  late final List<bool> removed, added;
  static List<String> _tokens(String text) =>
      RegExp(r'\s+|[^\s]+').allMatches(text).map((m) => m.group(0)!).toList();
}

class TextChangeComparison extends StatelessWidget {
  const TextChangeComparison({
    super.key,
    required this.original,
    required this.corrected,
  });
  final String original, corrected;

  @override
  Widget build(BuildContext context) {
    final diff = TextChanges(original, corrected);
    Widget sentence(List<String> tokens, List<bool> changes, bool before) =>
        SelectableText.rich(
          TextSpan(
            children: [
              for (var i = 0; i < tokens.length; i++)
                TextSpan(
                  text: tokens[i],
                  style: changes[i] && tokens[i].trim().isNotEmpty
                      ? TextStyle(
                          color: before
                              ? const Color(0xFF982F30)
                              : const Color(0xFF176B3A),
                          backgroundColor: before
                              ? const Color(0xFFFFECEC)
                              : const Color(0xFFDDF7E6),
                          decoration: before
                              ? TextDecoration.lineThrough
                              : TextDecoration.underline,
                          fontWeight: FontWeight.w600,
                        )
                      : null,
                ),
            ],
          ),
          style: const TextStyle(fontSize: 16, height: 1.7),
        );
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text('교정 전', style: TextStyle(fontWeight: FontWeight.bold)),
        const SizedBox(height: 6),
        sentence(diff.before, diff.removed, true),
        const SizedBox(height: 16),
        const Text('교정 후', style: TextStyle(fontWeight: FontWeight.bold)),
        const SizedBox(height: 6),
        sentence(diff.after, diff.added, false),
        const SizedBox(height: 8),
        Text(
          original == corrected
              ? '변경된 표현이 없어요.'
              : '취소선: 삭제·변경된 표현 · 밑줄: 추가·변경된 표현',
          style: Theme.of(context).textTheme.bodySmall,
        ),
      ],
    );
  }
}
