import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'voice_pitch.dart' show wavToPcm;

typedef ProsodyWordDiagnostic = ({
  String wordId,
  String text,
  String alignmentStatus,
  double? start,
  double? end,
  double? outputStart,
  double? outputEnd,
  String action,
  bool applied,
  double targetSemitones,
  double? measuredSemitones,
  double? sourceMeanHz,
  double? targetMeanHz,
  double? outputMeanHz,
  String? planReason,
});

typedef ProsodyTimeMapSegment = ({
  double sourceStart,
  double sourceEnd,
  double outputStart,
  double outputEnd,
  String kind,
  double rate,
});

typedef ProsodyFrameDiagnostic = ({
  double time,
  double? hz,
  double? targetHz,
  double? outputHz,
});

typedef ProsodyWordDiagnosis = ({
  String wordId,
  String text,
  String alignmentStatus,
  double? alignmentConfidence,
  double? localSimilarity,
  double? phoneticLocalSimilarity,
  double? start,
  double? end,
  int? durationMs,
  double? rawStart,
  double? rawEnd,
  int? rawDurationMs,
  String? boundaryNote,
  double? outputStart,
  double? outputEnd,
  int? outputDurationMs,
  bool f0Measured,
  int? totalF0Frames,
  int? voicedFrames,
  int? validF0Frames,
  int? excludedLowEnergy,
  int? excludedUnvoiced,
  int? excludedLowConfidence,
  int? excludedJump,
  bool pitchAnalyzable,
  bool pitchAdjustable,
  bool tempoAdjustable,
  String plannedAction,
  String outcome,
  String reasonCode,
  String reasonDetail,
  double tempoRate,
  bool tempoApplied,
});

typedef ProsodySentenceDiagnosis = ({
  int totalWordCount,
  int alignedWordCount,
  int f0AnalyzableWordCount,
  int pitchAdjustableWordCount,
  int appliedWordCount,
  int revertedWordCount,
  int denominatorWordCount,
  int passedWordCount,
  int requiredWordCount,
  int excludedShortWordCount,
  double sourceDurationSeconds,
  double outputDurationSeconds,
  int pausesShortened,
  int totalPauseRemovedMs,
  int tempoAdjustedWords,
  double? alignmentGlobalSimilarity,
  double? alignmentPhoneticSimilarity,
  String? alignmentGateCode,
  int rawBoundaryGuardedWordCount,
  String? rawBoundaryGuardNote,
  String decisionCode,
  String decisionSummary,
  List<ProsodyWordDiagnosis> words,
});

class ProsodyDiagnostics {
  const ProsodyDiagnostics(
    this.reason,
    this.duration,
    this.words,
    this.frames, {
    this.status = 'uncertain',
    this.audioChanged = false,
    this.synthesizedWav,
    this.sentenceDiagnosis,
    this.outputDurationSeconds,
    this.timeMap = const [],
    this.outputFrames = const [],
  });

  final String status;
  final bool audioChanged;
  final String reason;
  final double duration;
  final Uint8List? synthesizedWav;
  final List<ProsodyWordDiagnostic> words;
  final List<ProsodyFrameDiagnostic> frames;
  final ProsodySentenceDiagnosis? sentenceDiagnosis;
  final double? outputDurationSeconds;
  final List<ProsodyTimeMapSegment> timeMap;
  final List<({double time, double? hz})> outputFrames;

  double get outputDuration => outputDurationSeconds ?? duration;

  bool get hasTimeChange =>
      timeMap.any(
        (s) => s.kind == 'pause_shortened' || s.kind == 'tempo_adjusted',
      ) ||
      (outputDuration - duration).abs() > 0.015;

  double mapSourceToOutput(double sourceTime) {
    if (timeMap.isEmpty) return sourceTime;
    if (sourceTime <= timeMap.first.sourceStart) return timeMap.first.outputStart;
    for (final seg in timeMap) {
      if (sourceTime <= seg.sourceEnd + 1e-6) {
        final span = seg.sourceEnd - seg.sourceStart;
        if (span <= 1e-9) return seg.outputStart;
        final frac = ((sourceTime - seg.sourceStart) / span).clamp(0.0, 1.0);
        return seg.outputStart + frac * (seg.outputEnd - seg.outputStart);
      }
    }
    return timeMap.last.outputEnd;
  }

  static double _number(dynamic value, double min, double max) {
    if (value is! num || !value.isFinite || value < min || value > max) {
      throw const FormatException('음정 분석 수치가 올바르지 않아요.');
    }
    return value.toDouble();
  }

  static int _int(dynamic value, int min, int max) {
    if (value is! int || value < min || value > max) {
      throw const FormatException('음정 분석 정수 수치가 올바르지 않아요.');
    }
    return value;
  }

  static String _actionLabel(String action) => switch (action) {
    'emphasize' => '강조',
    'soften' => '완화',
    'rise_end' => '말끝 올림',
    'fall_end' => '말끝 내림',
    _ => '유지',
  };

  static String _outcomeLabel(
    String outcome, {
    String plannedAction = 'keep',
    bool tempoApplied = false,
    double tempoRate = 1.0,
  }) => switch (outcome) {
    'adjusted' =>
      plannedAction != 'keep' && tempoApplied
          ? '억양(${_actionLabel(plannedAction)}) · 말 빠르기 ${tempoRate.toStringAsFixed(2)}배 조절'
          : tempoApplied
          ? '말 빠르기 ${tempoRate.toStringAsFixed(2)}배 조절'
          : plannedAction != 'keep'
          ? '억양(${_actionLabel(plannedAction)}) 적용'
          : '조정 적용',
    'kept_natural' => '원본 유지',
    'reverted_verification_failed' => tempoApplied
        ? '억양 원래대로 유지 · 말 빠르기 ${tempoRate.toStringAsFixed(2)}배 조절'
        : '억양 원래대로 유지',
    _ => '원본 유지',
  };

  factory ProsodyDiagnostics.fromJson(
    Map<String, dynamic> json, {
    required String transcript,
    required double duration,
  }) {
    const mismatch = FormatException(
      '앱과 서버의 음정 분석 버전 또는 응답이 달라요. 함께 업데이트해 주세요.',
    );
    final status = json['status'];
    final audioChanged = json['audio_changed'];
    if (json['schema_version'] != 2 ||
        audioChanged is! bool ||
        ![
          'applied',
          'partial',
          'kept',
          'uncertain',
          'unavailable',
          'failed',
        ].contains(status) ||
        json['f0_method'] != 'pyin-10ms-v1') {
      throw mismatch;
    }
    if (audioChanged != (status == 'applied' || status == 'partial')) {
      throw mismatch;
    }
    if (!audioChanged && json.containsKey('wav_base64')) {
      throw mismatch;
    }
    final reason = json['reason'];
    final alignment = json['alignment'];
    final rawFrames = json['source_f0'];
    if (reason is! String ||
        reason.isEmpty ||
        reason.length > 500 ||
        alignment is! Map ||
        alignment['schema_version'] != 2 ||
        alignment['transcript'] != transcript ||
        alignment['language'] != 'ko' ||
        ![
          'candidate',
          'partial',
          'unavailable',
          'uncertain',
          'failed',
        ].contains(alignment['status']) ||
        rawFrames is! List ||
        rawFrames.isEmpty ||
        rawFrames.length > 2001) {
      throw mismatch;
    }
    if (status == 'applied' && alignment['status'] != 'candidate') {
      throw mismatch;
    }
    if (status == 'partial' && alignment['status'] != 'partial') {
      throw mismatch;
    }
    final reportedDuration = _number(alignment['duration_seconds'], 1, 20);
    if ((reportedDuration - duration).abs() > 0.000001) throw mismatch;
    final expectedFrames = (duration * 16000).round() ~/ 160 + 1;
    if (rawFrames.length != expectedFrames) {
      throw mismatch;
    }
    final rawOutDur = json['output_duration_seconds'];
    final outDuration = rawOutDur == null
        ? reportedDuration
        : _number(rawOutDur, 1, 20);
    final expectedOutFrames = (outDuration * 16000).round() ~/ 160 + 1;

    final timeMap = <ProsodyTimeMapSegment>[];
    final rawTimeMap = json['time_map'];
    if (rawTimeMap != null) {
      if (rawTimeMap is! List || rawTimeMap.isEmpty || rawTimeMap.length > 1000) {
        throw mismatch;
      }
      var prevSrc = 0.0;
      var prevOut = 0.0;
      for (final seg in rawTimeMap) {
        if (seg is! Map ||
            ![
              'preserved',
              'pause_shortened',
              'tempo_adjusted',
              'protected_uncertain',
            ].contains(seg['kind'])) {
          throw mismatch;
        }
        final ss = _number(seg['source_start'], 0, duration);
        final se = _number(seg['source_end'], 0, duration);
        final os = _number(seg['output_start'], 0, outDuration);
        final oe = _number(seg['output_end'], 0, outDuration);
        final rate = _number(seg['rate'], 0.01, 100.0);
        if (se < ss ||
            oe < os ||
            (ss - prevSrc).abs() > 0.001 ||
            (os - prevOut).abs() > 0.001) {
          throw mismatch;
        }
        prevSrc = se;
        prevOut = oe;
        timeMap.add((
          sourceStart: ss,
          sourceEnd: se,
          outputStart: os,
          outputEnd: oe,
          kind: seg['kind'] as String,
          rate: rate,
        ));
      }
      if ((prevSrc - duration).abs() > 0.001 ||
          (prevOut - outDuration).abs() > 0.001) {
        throw mismatch;
      }
    }

    final rawWords = alignment['words'];
    final hasWordList =
        alignment['status'] == 'candidate' || alignment['status'] == 'partial';
    if (rawWords is! List ||
        rawWords.length > 500 ||
        hasWordList != rawWords.isNotEmpty) {
      throw mismatch;
    }
    final rawPlans = json['word_plans'];
    if (rawPlans != null &&
        (rawPlans is! List || rawPlans.length != rawWords.length)) {
      throw mismatch;
    }
    final words = <ProsodyWordDiagnostic>[];
    final ids = <String>{};
    var previous = 0.0;
    var alignedWordCount = 0;
    var uncertainWordCount = 0;
    for (var i = 0; i < rawWords.length; i++) {
      final word = rawWords[i];
      if (word is! Map ||
          word['id'] is! String ||
          word['text'] is! String ||
          (word['text'] as String).isEmpty ||
          !ids.add(word['id'] as String)) {
        throw mismatch;
      }
      final wordStatusRaw = word['status'] ?? 'aligned';
      if (wordStatusRaw is! String ||
          (wordStatusRaw != 'aligned' && wordStatusRaw != 'uncertain')) {
        throw mismatch;
      }
      if (wordStatusRaw == 'aligned') {
        alignedWordCount++;
      } else {
        uncertainWordCount++;
      }

      double? start;
      double? end;
      if (wordStatusRaw == 'aligned') {
        if (word['start'] == null || word['end'] == null) throw mismatch;
        start = _number(word['start'], 0, duration);
        end = _number(word['end'], 0, duration);
        if (end <= start || start < previous) throw mismatch;
        previous = end;
      } else {
        if ((word['start'] == null) != (word['end'] == null)) throw mismatch;
        if (word['start'] != null && word['end'] != null) {
          start = _number(word['start'], 0, duration);
          end = _number(word['end'], 0, duration);
          if (end <= start || start < previous) throw mismatch;
          previous = end;
        }
      }
      _number(word['confidence'], 0, 1);

      var action = 'keep';
      var applied = false;
      var targetSt = 0.0;
      double? measuredSt;
      double? sourceMeanHz;
      double? targetMeanHz;
      double? outputMeanHz;
      double? outputStart;
      double? outputEnd;
      String? planReason;

      if (rawPlans is List) {
        final plan = rawPlans[i];
        if (plan is! Map ||
            plan['word_id'] != word['id'] ||
            plan['text'] != word['text'] ||
            plan['applied'] is! bool ||
            plan['reason'] is! String ||
            ![
              'keep',
              'emphasize',
              'soften',
              'rise_end',
              'fall_end',
            ].contains(plan['action'])) {
          throw mismatch;
        }
        action = plan['action'] as String;
        applied = plan['applied'] as bool;
        targetSt = _number(plan['target_semitones'] ?? 0.0, -3.5, 3.5);
        if (action == 'keep' && applied) throw mismatch;
        if (wordStatusRaw == 'uncertain' && (action != 'keep' || applied)) {
          throw mismatch;
        }
        if (plan['source_mean_hz'] != null) {
          sourceMeanHz = _number(plan['source_mean_hz'], 60, 500);
        }
        if (plan['target_mean_hz'] != null) {
          targetMeanHz = _number(plan['target_mean_hz'], 60, 500);
        }
        if (plan['output_mean_hz'] != null) {
          outputMeanHz = _number(plan['output_mean_hz'], 60, 500);
        }
        if (plan['measured_semitones'] != null) {
          measuredSt = _number(plan['measured_semitones'], -6.0, 6.0);
        }
        if ((plan['output_start'] == null) != (plan['output_end'] == null)) {
          throw mismatch;
        }
        if (plan['output_start'] != null && plan['output_end'] != null) {
          outputStart = _number(plan['output_start'], 0, outDuration);
          outputEnd = _number(plan['output_end'], 0, outDuration);
          if (outputEnd <= outputStart) throw mismatch;
        }
        if (applied &&
            (sourceMeanHz == null ||
                targetMeanHz == null ||
                outputMeanHz == null ||
                measuredSt == null)) {
          throw mismatch;
        }
        planReason = plan['reason'] as String;
      }

      words.add((
        wordId: word['id'] as String,
        text: word['text'] as String,
        alignmentStatus: wordStatusRaw,
        start: start,
        end: end,
        outputStart: outputStart,
        outputEnd: outputEnd,
        action: action,
        applied: applied,
        targetSemitones: targetSt,
        measuredSemitones: measuredSt,
        sourceMeanHz: sourceMeanHz,
        targetMeanHz: targetMeanHz,
        outputMeanHz: outputMeanHz,
        planReason: planReason,
      ));
    }
    if (alignment['status'] == 'candidate' && uncertainWordCount > 0) {
      throw mismatch;
    }
    if (alignment['status'] == 'partial' &&
        (alignedWordCount == 0 || uncertainWordCount == 0)) {
      throw mismatch;
    }
    if (words.isNotEmpty &&
        words.map((w) => w.text).join(' ') !=
            transcript.trim().split(RegExp(r'\s+')).join(' ')) {
      throw mismatch;
    }

    final rawTarget = json['target_f0'];
    if (rawTarget != null &&
        (rawTarget is! List || rawTarget.length != expectedFrames)) {
      throw mismatch;
    }
    final rawOutput = json['output_f0'];
    if (rawOutput != null &&
        (rawOutput is! List || rawOutput.length != expectedOutFrames)) {
      throw mismatch;
    }

    final frames = <ProsodyFrameDiagnostic>[];
    previous = -1;
    for (var i = 0; i < rawFrames.length; i++) {
      final frame = rawFrames[i];
      if (frame is! Map || frame['voiced'] is! bool) throw mismatch;
      final time = _number(frame['time'], 0, duration);
      _number(frame['confidence'], 0, 1);
      if (time <= previous || (time - frames.length * 0.01).abs() > 0.000001) {
        throw mismatch;
      }
      previous = time;
      final voiced = frame['voiced'] as bool;
      final hz = frame['f0_hz'];
      if (voiced != (hz != null) || (voiced && frame['issue'] != null)) {
        throw mismatch;
      }
      double? targetHz;
      if (rawTarget is List) {
        final tgt = rawTarget[i];
        if (voiced != (tgt != null)) throw mismatch;
        if (tgt != null) targetHz = _number(tgt, 60, 500);
      }
      double? sameIdxOutputHz;
      if (rawOutput is List && rawOutput.length == rawFrames.length) {
        final outFrame = rawOutput[i];
        if (outFrame is! Map || outFrame['voiced'] is! bool) throw mismatch;
        final outTime = _number(outFrame['time'], 0, outDuration);
        if ((outTime - time).abs() > 0.000001) throw mismatch;
        final outVoiced = outFrame['voiced'] as bool;
        final outHz = outFrame['f0_hz'];
        if (outVoiced != (outHz != null)) throw mismatch;
        if (outVoiced) sameIdxOutputHz = _number(outHz, 60, 500);
      }
      frames.add((
        time: time,
        hz: voiced ? _number(hz, 60, 500) : null,
        targetHz: targetHz,
        outputHz: sameIdxOutputHz,
      ));
    }

    final outputFrames = <({double time, double? hz})>[];
    if (rawOutput is List) {
      var prevOutTime = -1.0;
      for (var i = 0; i < rawOutput.length; i++) {
        final outFrame = rawOutput[i];
        if (outFrame is! Map || outFrame['voiced'] is! bool) throw mismatch;
        final outTime = _number(outFrame['time'], 0, outDuration);
        if (outTime <= prevOutTime || (outTime - i * 0.01).abs() > 0.000001) {
          throw mismatch;
        }
        prevOutTime = outTime;
        final outVoiced = outFrame['voiced'] as bool;
        final outHz = outFrame['f0_hz'];
        if (outVoiced != (outHz != null)) throw mismatch;
        outputFrames.add((
          time: outTime,
          hz: outVoiced ? _number(outHz, 60, 500) : null,
        ));
      }
    }

    final hasTimeChangeInMap = timeMap.any(
      (s) => s.kind == 'pause_shortened' || s.kind == 'tempo_adjusted',
    );
    Uint8List? synthesizedWav;
    if (audioChanged) {
      if ((alignment['status'] != 'candidate' &&
              alignment['status'] != 'partial') ||
          words.isEmpty ||
          (!words.any((w) => w.applied) && !hasTimeChangeInMap) ||
          rawTarget == null ||
          rawOutput == null ||
          ![
            'td-psola-continuous-v1',
            'td-psola-tsm-v1',
            'pause-trim-v1',
          ].contains(json['resynthesis_method']) ||
          json['wav_base64'] is! String) {
        throw mismatch;
      }
      final encoded = json['wav_base64'] as String;
      if (encoded.isEmpty || encoded.length > 853392) throw mismatch;
      try {
        synthesizedWav = base64Decode(encoded);
        final pcm = wavToPcm(synthesizedWav);
        if ((pcm.length / 32000 - outDuration).abs() > 0.002) {
          throw mismatch;
        }
      } catch (_) {
        throw mismatch;
      }
    }

    ProsodySentenceDiagnosis? sentenceDiagnosis;
    final rawDiag = json['diagnostics'];
    if (rawDiag != null) {
      if (rawDiag is! Map || rawDiag['words'] is! List) throw mismatch;
      final diagWords = <ProsodyWordDiagnosis>[];
      for (final rawW in rawDiag['words'] as List) {
        if (rawW is! Map ||
            rawW['word_id'] is! String ||
            rawW['text'] is! String ||
            !['aligned', 'uncertain'].contains(rawW['alignment_status']) ||
            rawW['pitch_analyzable'] is! bool ||
            rawW['pitch_adjustable'] is! bool ||
            rawW['tempo_adjustable'] is! bool ||
            rawW['planned_action'] is! String ||
            ![
              'adjusted',
              'kept_natural',
              'kept_uncertain',
              'reverted_verification_failed',
            ].contains(rawW['outcome']) ||
            rawW['reason_code'] is! String ||
            rawW['reason_detail'] is! String ||
            rawW['tempo_applied'] is! bool) {
          throw mismatch;
        }
        final rawF0Measured = rawW['f0_measured'];
        if (rawF0Measured != null && rawF0Measured is! bool) throw mismatch;
        final f0Measured = rawF0Measured is bool
            ? rawF0Measured
            : rawW['total_f0_frames'] != null;
        final countKeys = [
          'total_f0_frames',
          'voiced_frames',
          'valid_f0_frames',
          'excluded_low_energy',
          'excluded_unvoiced',
          'excluded_low_confidence',
          'excluded_jump',
        ];
        if (!f0Measured) {
          if (countKeys.any((k) => rawW[k] != null)) throw mismatch;
        } else {
          if (countKeys.any((k) => rawW[k] == null)) throw mismatch;
        }
        diagWords.add((
          wordId: rawW['word_id'] as String,
          text: rawW['text'] as String,
          alignmentStatus: rawW['alignment_status'] as String,
          alignmentConfidence: rawW['alignment_confidence'] == null
              ? null
              : _number(rawW['alignment_confidence'], 0, 1),
          localSimilarity: rawW['local_similarity'] == null
              ? null
              : _number(rawW['local_similarity'], 0, 1),
          phoneticLocalSimilarity: rawW['phonetic_local_similarity'] == null
              ? null
              : _number(rawW['phonetic_local_similarity'], 0, 1),
          start: rawW['start'] == null ? null : _number(rawW['start'], 0, 20),
          end: rawW['end'] == null ? null : _number(rawW['end'], 0, 20),
          durationMs: rawW['duration_ms'] == null
              ? null
              : _int(rawW['duration_ms'], 0, 20000),
          rawStart: rawW['raw_start'] == null
              ? null
              : _number(rawW['raw_start'], 0, 20),
          rawEnd: rawW['raw_end'] == null
              ? null
              : _number(rawW['raw_end'], 0, 20),
          rawDurationMs: rawW['raw_duration_ms'] == null
              ? null
              : _int(rawW['raw_duration_ms'], 0, 20000),
          boundaryNote: rawW['boundary_note'] is String
              ? rawW['boundary_note'] as String
              : null,
          outputStart: rawW['output_start'] == null
              ? null
              : _number(rawW['output_start'], 0, 20),
          outputEnd: rawW['output_end'] == null
              ? null
              : _number(rawW['output_end'], 0, 20),
          outputDurationMs: rawW['output_duration_ms'] == null
              ? null
              : _int(rawW['output_duration_ms'], 0, 20000),
          f0Measured: f0Measured,
          totalF0Frames: f0Measured
              ? _int(rawW['total_f0_frames'], 0, 2001)
              : null,
          voicedFrames: f0Measured ? _int(rawW['voiced_frames'], 0, 2001) : null,
          validF0Frames: f0Measured
              ? _int(rawW['valid_f0_frames'], 0, 2001)
              : null,
          excludedLowEnergy: f0Measured
              ? _int(rawW['excluded_low_energy'], 0, 2001)
              : null,
          excludedUnvoiced: f0Measured
              ? _int(rawW['excluded_unvoiced'], 0, 2001)
              : null,
          excludedLowConfidence: f0Measured
              ? _int(rawW['excluded_low_confidence'], 0, 2001)
              : null,
          excludedJump: f0Measured
              ? _int(rawW['excluded_jump'], 0, 2001)
              : null,
          pitchAnalyzable: rawW['pitch_analyzable'] as bool,
          pitchAdjustable: rawW['pitch_adjustable'] as bool,
          tempoAdjustable: rawW['tempo_adjustable'] as bool,
          plannedAction: rawW['planned_action'] as String,
          outcome: rawW['outcome'] as String,
          reasonCode: rawW['reason_code'] as String,
          reasonDetail: rawW['reason_detail'] as String,
          tempoRate: _number(rawW['tempo_rate'] ?? 1.0, 0.5, 2.0),
          tempoApplied: rawW['tempo_applied'] as bool,
        ));
      }
      if (rawDiag['decision_code'] is! String ||
          rawDiag['decision_summary'] is! String) {
        throw mismatch;
      }
      final fallbackAnalyzable = diagWords
          .where((w) => w.pitchAnalyzable)
          .length;
      final fallbackAdjustable = diagWords
          .where((w) => w.pitchAdjustable)
          .length;
      final fallbackApplied = diagWords
          .where((w) => w.outcome == 'adjusted' || w.tempoApplied)
          .length;
      final fallbackReverted = diagWords
          .where((w) => w.outcome == 'reverted_verification_failed')
          .length;
      final fallbackRawGuarded = diagWords
          .where((w) => w.reasonCode == 'raw_boundary_missing_guard')
          .length;
      final rawGuardNote = rawDiag['raw_boundary_guard_note'];
      if (rawGuardNote != null && rawGuardNote is! String) throw mismatch;
      sentenceDiagnosis = (
        totalWordCount: _int(rawDiag['total_word_count'], 0, 500),
        alignedWordCount: _int(rawDiag['aligned_word_count'], 0, 500),
        f0AnalyzableWordCount: rawDiag['f0_analyzable_word_count'] == null
            ? fallbackAnalyzable
            : _int(rawDiag['f0_analyzable_word_count'], 0, 500),
        pitchAdjustableWordCount: rawDiag['pitch_adjustable_word_count'] == null
            ? fallbackAdjustable
            : _int(rawDiag['pitch_adjustable_word_count'], 0, 500),
        appliedWordCount: rawDiag['applied_word_count'] == null
            ? fallbackApplied
            : _int(rawDiag['applied_word_count'], 0, 500),
        revertedWordCount: rawDiag['reverted_word_count'] == null
            ? fallbackReverted
            : _int(rawDiag['reverted_word_count'], 0, 500),
        denominatorWordCount: _int(rawDiag['denominator_word_count'], 0, 500),
        passedWordCount: _int(rawDiag['passed_word_count'], 0, 500),
        requiredWordCount: _int(rawDiag['required_word_count'], 0, 500),
        excludedShortWordCount: _int(
          rawDiag['excluded_short_word_count'],
          0,
          500,
        ),
        sourceDurationSeconds: _number(rawDiag['source_duration_seconds'], 1, 20),
        outputDurationSeconds: _number(rawDiag['output_duration_seconds'], 1, 20),
        pausesShortened: _int(rawDiag['pauses_shortened'] ?? 0, 0, 500),
        totalPauseRemovedMs: _int(
          rawDiag['total_pause_removed_ms'] ?? 0,
          0,
          20000,
        ),
        tempoAdjustedWords: _int(rawDiag['tempo_adjusted_words'] ?? 0, 0, 500),
        alignmentGlobalSimilarity: rawDiag['alignment_global_similarity'] == null
            ? null
            : _number(rawDiag['alignment_global_similarity'], 0, 1),
        alignmentPhoneticSimilarity:
            rawDiag['alignment_phonetic_similarity'] == null
            ? null
            : _number(rawDiag['alignment_phonetic_similarity'], 0, 1),
        alignmentGateCode: rawDiag['alignment_gate_code'] is String
            ? rawDiag['alignment_gate_code'] as String
            : null,
        rawBoundaryGuardedWordCount:
            rawDiag['raw_boundary_guarded_word_count'] == null
            ? fallbackRawGuarded
            : _int(rawDiag['raw_boundary_guarded_word_count'], 0, 500),
        rawBoundaryGuardNote: rawGuardNote as String?,
        decisionCode: rawDiag['decision_code'] as String,
        decisionSummary: rawDiag['decision_summary'] as String,
        words: diagWords,
      );
    }

    return ProsodyDiagnostics(
      reason,
      reportedDuration,
      words,
      frames,
      status: status as String,
      audioChanged: audioChanged,
      synthesizedWav: synthesizedWav,
      sentenceDiagnosis: sentenceDiagnosis,
      outputDurationSeconds: rawOutDur == null ? null : outDuration,
      timeMap: timeMap,
      outputFrames: outputFrames,
    );
  }
}

class ProsodyDiagnosticsView extends StatelessWidget {
  const ProsodyDiagnosticsView({
    super.key,
    required this.analysis,
    this.onPlaySourceSegment,
    this.onPlayOutputSegment,
  });

  final ProsodyDiagnostics analysis;
  final void Function(double start, double end, String label)? onPlaySourceSegment;
  final void Function(double start, double end, String label)? onPlayOutputSegment;

  static String _signedSemitones(double value) =>
      '${value >= 0 ? '+' : ''}${value.toStringAsFixed(1)}반음';

  static String _statusHeader(String status) => switch (status) {
    'applied' => '목소리 조정이 완료됐어요.',
    'partial' => '조정할 수 있는 부분을 다듬었어요.',
    'kept' => '원본 목소리를 유지했어요.',
    'uncertain' => '일부 낱말을 정확히 확인하기 어려웠어요.',
    'unavailable' || 'failed' => '지금은 목소리를 조정하지 못했어요.',
    _ => '지금은 목소리를 조정하지 못했어요.',
  };

  static String _statusSummary({
    required ProsodyDiagnostics analysis,
    required ProsodySentenceDiagnosis? diag,
    required bool hasAnyPitchApplied,
  }) {
    final guardedCount = diag?.rawBoundaryGuardedWordCount ?? 0;
    final revertedCount = diag?.revertedWordCount ?? 0;
    final decisionCode = diag?.decisionCode;
    final hasUncertainWord =
        analysis.words.any((w) => w.alignmentStatus == 'uncertain') ||
        (diag?.words.any((w) => w.alignmentStatus == 'uncertain') ?? false);
    return switch (analysis.status) {
      'applied' =>
        hasAnyPitchApplied && analysis.hasTimeChange
            ? '억양과 말 빠르기·쉼을 자연스럽게 다듬었어요. 아래에서 조정된 목소리를 들어볼 수 있어요.'
            : hasAnyPitchApplied
            ? '억양을 자연스럽게 다듬었어요. 아래에서 조정된 목소리를 들어볼 수 있어요.'
            : analysis.hasTimeChange
            ? '원래 억양은 유지하고 말 빠르기나 쉼을 다듬었어요. 아래에서 조정된 목소리를 들어볼 수 있어요.'
            : '원래 목소리를 바탕으로 자연스럽게 다듬었어요. 아래에서 조정된 목소리를 들어볼 수 있어요.',
      'partial' =>
        guardedCount > 0 || hasUncertainWord
            ? '정확한 위치를 확인하기 어려운 낱말과 그 주변은 원래 목소리로 남겨뒀어요.'
            : revertedCount > 0
            ? '조정할 수 있는 부분만 다듬고, 억양을 유지해야 하는 낱말은 원래 목소리로 남겨뒀어요.'
            : '조정할 수 있는 부분만 다듬고 나머지는 원래 목소리로 남겨뒀어요.',
      'kept' =>
        revertedCount > 0
            ? '억양은 원래 목소리로 유지했어요. 원본을 듣거나 아래에서 음정을 직접 조절할 수 있어요.'
            : guardedCount > 0 || decisionCode == 'raw_boundary_missing_guard'
            ? '정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요. 원본을 듣거나 아래에서 음정을 직접 조절할 수 있어요.'
            : decisionCode == 'kept_natural'
            ? '지금의 억양이 자연스러워 원래 목소리를 그대로 유지했어요. 필요하면 아래에서 음정을 직접 조절할 수 있어요.'
            : '이번에는 원본 목소리를 유지했어요. 원본을 듣거나 아래에서 음정을 직접 조절할 수 있어요.',
      'uncertain' =>
        guardedCount > 0 || decisionCode == 'raw_boundary_missing_guard'
            ? '정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요. 조용한 곳에서 다시 녹음하거나 원본을 그대로 사용할 수 있어요.'
            : decisionCode == 'global_f0_insufficient' ||
                  decisionCode == 'f0_insufficient_words' ||
                  decisionCode == 'f0_insufficient_frames' ||
                  decisionCode == 'insufficient_reliable_words' ||
                  decisionCode == 'partial_baseline_f0_insufficient' ||
                  decisionCode == 'partial_baseline_words_insufficient' ||
                  decisionCode == 'alignment_and_f0_insufficient'
            ? '목소리의 높낮이를 충분히 확인하기 어려워 원본을 그대로 유지했어요. 또렷하게 다시 녹음하거나 아래에서 음정을 직접 조절할 수 있어요.'
            : '원본 목소리는 그대로 유지했어요. 받아쓴 내용이 맞는지 확인하거나 다시 녹음해 보세요.',
      _ => '원본 목소리는 그대로 유지했어요. 잠시 후 다시 시도하거나 아래에서 음정을 직접 조절할 수 있어요.',
    };
  }

  static String _wordReasonText(ProsodyWordDiagnosis wd) {
    if (wd.outcome == 'adjusted') {
      if (wd.plannedAction != 'keep' && wd.tempoApplied) {
        return '억양과 말 빠르기를 자연스럽게 다듬었어요.';
      }
      if (wd.tempoApplied) {
        return '억양은 그대로 두고 말 빠르기만 조절했어요.';
      }
      return '억양을 자연스럽게 다듬었어요.';
    }
    if (wd.outcome == 'reverted_verification_failed') {
      if (wd.tempoApplied) {
        return '억양은 원래 목소리로 유지했고, 말 빠르기만 조절했어요.';
      }
      return '억양은 원래 목소리로 유지했어요.';
    }
    if (wd.outcome == 'kept_natural') {
      return '지금의 억양을 그대로 유지했어요.';
    }
    if (wd.outcome == 'kept_uncertain') {
      return switch (wd.reasonCode) {
        'raw_boundary_missing_guard' ||
        'align_uncertain' ||
        'align_low_confidence' ||
        'alignment_low_confidence' ||
        'align_short_span' ||
        'align_silent_span' ||
        'align_invalid_span' ||
        'align_punctuation_only' ||
        'align_end_bound_overlap' ||
        'align_transcript_mismatch' ||
        'align_asr_reference_missing' ||
        'align_silent_audio' ||
        'sentence_alignment_uncertain' ||
        'alignment_coverage_low' =>
          '정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요.',
        'kept_short_unadjustable_f0' ||
        'f0_insufficient_after_guard' ||
        'f0_insufficient_span' ||
        'f0_insufficient_frames' ||
        'f0_insufficient_words' ||
        'global_f0_insufficient' ||
        'f0_unvoiced' ||
        'f0_low_energy' ||
        'f0_low_confidence' ||
        'f0_jump' ||
        'insufficient_reliable_words' ||
        'partial_baseline_f0_insufficient' ||
        'partial_baseline_words_insufficient' ||
        'alignment_and_f0_insufficient' =>
          '목소리의 높낮이를 충분히 확인하기 어려웠어요.',
        'alignment_dependency_missing' ||
        'alignment_model_error' ||
        'alignment_unavailable' ||
        'model_execution_error' ||
        'model_unavailable' =>
          '지금은 이 낱말의 위치를 확인하지 못해 원래 목소리로 남겨뒀어요.',
        _ =>
          wd.alignmentStatus == 'uncertain'
              ? '정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요.'
              : !wd.f0Measured || !wd.pitchAnalyzable
              ? '목소리의 높낮이를 충분히 확인하기 어려웠어요.'
              : '이 낱말은 원래 목소리로 남겨뒀어요.',
      };
    }
    return '이 낱말은 원래 목소리로 남겨뒀어요.';
  }

  static String _wordChipLabel(
    ProsodyWordDiagnostic w,
    ProsodyWordDiagnosis? wd,
  ) {
    final tempoApplied = wd?.tempoApplied ?? false;
    final tempoRate = wd?.tempoRate ?? 1.0;
    final isReverted = wd?.outcome == 'reverted_verification_failed';
    final measuredPart = w.measuredSemitones != null
        ? ' / 조정 후 ${_signedSemitones(w.measuredSemitones!)}'
        : '';
    if (w.applied && tempoApplied) {
      return '${w.text} (${ProsodyDiagnostics._actionLabel(w.action)} · 목표 ${_signedSemitones(w.targetSemitones)}$measuredPart · 말 빠르기 ${tempoRate.toStringAsFixed(2)}배)';
    }
    if (w.applied) {
      return '${w.text} (${ProsodyDiagnostics._actionLabel(w.action)} · 목표 ${_signedSemitones(w.targetSemitones)}$measuredPart)';
    }
    if (w.alignmentStatus == 'uncertain') {
      return '${w.text} (위치 미확인 · 원본 유지)';
    }
    if (isReverted && tempoApplied) {
      return '${w.text} (억양 원래대로 유지 · 말 빠르기 ${tempoRate.toStringAsFixed(2)}배)';
    }
    if (isReverted) {
      return '${w.text} (억양 원래대로 유지)';
    }
    if (tempoApplied) {
      return '${w.text} (말 빠르기 ${tempoRate.toStringAsFixed(2)}배 조절)';
    }
    return '${w.text} (원본 유지)';
  }

  @override
  Widget build(BuildContext context) {
    final diag = analysis.sentenceDiagnosis;
    final diagById = <String, ProsodyWordDiagnosis>{
      if (diag != null)
        for (final wd in diag.words) wd.wordId: wd,
    };
    final hasAnyPitchApplied = analysis.words.any((w) => w.applied);
    final hasAnyTempoApplied = analysis.words.any(
      (w) => diagById[w.wordId]?.tempoApplied ?? false,
    );
    final headerText = _statusHeader(analysis.status);
    final summaryText = _statusSummary(
      analysis: analysis,
      diag: diag,
      hasAnyPitchApplied: hasAnyPitchApplied,
    );
    final hasTargetOrOutput =
        analysis.frames.any((f) => f.targetHz != null || f.outputHz != null) ||
        analysis.outputFrames.any((f) => f.hz != null);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(headerText, style: const TextStyle(fontWeight: FontWeight.bold)),
        Text(summaryText),
        if (analysis.hasTimeChange) ...[
          const SizedBox(height: 4),
          Text(
            '길이 변화: 원본 ${analysis.duration.toStringAsFixed(2)}초 → 조정 후 ${analysis.outputDuration.toStringAsFixed(2)}초'
            '${diag != null && diag.pausesShortened > 0 ? ' · 긴 쉼 ${diag.pausesShortened}곳(${diag.totalPauseRemovedMs}ms) 줄임' : ''}'
            '${diag != null && diag.tempoAdjustedWords > 0 ? ' · 말 빠르기 ${diag.tempoAdjustedWords}개 낱말 조절' : ''}',
            style: const TextStyle(fontSize: 12, color: Color(0xff196b40)),
          ),
        ],
        if (hasAnyPitchApplied || hasAnyTempoApplied) ...[
          const SizedBox(height: 6),
          Text(
            hasAnyPitchApplied && hasAnyTempoApplied
                ? '낱말별 조정 결과 (억양 · 말 빠르기)'
                : hasAnyPitchApplied
                ? '낱말별 억양 조정 결과'
                : '낱말별 말 빠르기 조정 결과',
            style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 13),
          ),
          const SizedBox(height: 4),
          Wrap(
            spacing: 6,
            runSpacing: 6,
            children: [
              for (final w in analysis.words)
                Builder(
                  builder: (context) {
                    final wd = diagById[w.wordId];
                    final tempoApplied = wd?.tempoApplied ?? false;
                    final isReverted =
                        wd?.outcome == 'reverted_verification_failed';
                    final bgColor = w.applied
                        ? const Color(0xffe6f4ea)
                        : w.alignmentStatus == 'uncertain'
                        ? const Color(0xfff3f4f6)
                        : tempoApplied && isReverted
                        ? const Color(0xfffff7ed)
                        : tempoApplied
                        ? const Color(0xffe6f4ea)
                        : const Color(0xfff3f4f6);
                    return Chip(
                      backgroundColor: bgColor,
                      label: Text(_wordChipLabel(w, wd)),
                    );
                  },
                ),
            ],
          ),
        ],
        ExpansionTile(
          title: const Text('목소리 높낮이·낱말별 상세 보기'),
          subtitle: Text(
            hasTargetOrOutput
                ? '원본(초록) · 조정 목표(주황) · 조정 후(파랑) 높낮이 비교'
                : '원본 목소리 높낮이 그래프 · 조정 목표나 조정 후 결과가 아니에요.',
          ),
          children: [
            const Text(
              '원본 목소리 높낮이 (Hz) · 끊긴 구간은 소리가 작거나 높낮이를 확인하기 어려운 부분이에요.',
            ),
            if (hasTargetOrOutput)
              const Text(
                '조정 목표(주황)와 조정 후 실제 목소리에서 측정한 높낮이(파랑)를 함께 보여드려요.',
              ),
            Semantics(
              label:
                  '목소리 높낮이 그래프, 60에서 500 헤르츠, ${analysis.duration.toStringAsFixed(2)}초',
              child: SizedBox(
                height: 140,
                width: double.infinity,
                child: CustomPaint(painter: _SourcePitchPainter(analysis)),
              ),
            ),
            if (analysis.words.isEmpty)
              const Text('낱말 위치를 확인하지 못해 원본 목소리를 그대로 유지했어요.')
            else ...[
              const Text('낱말을 누르면 해당 구간을 들어볼 수 있어요.'),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: [
                  for (final word in analysis.words)
                    ActionChip(
                      onPressed: word.alignmentStatus == 'aligned' &&
                              word.start != null &&
                              word.end != null &&
                              (onPlayOutputSegment != null ||
                                  onPlaySourceSegment != null)
                          ? () {
                              if (analysis.synthesizedWav != null &&
                                  onPlayOutputSegment != null) {
                                final os = word.outputStart ??
                                    analysis.mapSourceToOutput(word.start!);
                                final oe = word.outputEnd ??
                                    analysis.mapSourceToOutput(word.end!);
                                onPlayOutputSegment!(os, oe, word.text);
                              } else if (onPlaySourceSegment != null) {
                                onPlaySourceSegment!(
                                  word.start!,
                                  word.end!,
                                  word.text,
                                );
                              }
                            }
                          : null,
                      avatar: word.alignmentStatus == 'aligned' &&
                              word.start != null &&
                              word.end != null &&
                              (onPlayOutputSegment != null ||
                                  onPlaySourceSegment != null)
                          ? const Icon(Icons.volume_up_outlined, size: 16)
                          : null,
                      label: Text(
                        word.alignmentStatus == 'uncertain' ||
                                word.start == null ||
                                word.end == null
                            ? '${word.text}  위치 미확인 · 원본 유지'
                            : word.applied &&
                                  word.sourceMeanHz != null &&
                                  word.targetMeanHz != null &&
                                  word.outputMeanHz != null
                            ? '${word.text}  ${word.start!.toStringAsFixed(2)}–${word.end!.toStringAsFixed(2)}초'
                                '${analysis.hasTimeChange && word.outputStart != null && word.outputEnd != null ? '→${word.outputStart!.toStringAsFixed(2)}–${word.outputEnd!.toStringAsFixed(2)}초' : ''} '
                                '(원본 ${word.sourceMeanHz!.round()} → 목표 ${word.targetMeanHz!.round()} / 조정 후 ${word.outputMeanHz!.round()}Hz)'
                            : analysis.hasTimeChange &&
                                  word.outputStart != null &&
                                  word.outputEnd != null
                            ? '${word.text}  ${word.start!.toStringAsFixed(2)}–${word.end!.toStringAsFixed(2)}초 → 조정 후 ${word.outputStart!.toStringAsFixed(2)}–${word.outputEnd!.toStringAsFixed(2)}초'
                            : '${word.text}  ${word.start!.toStringAsFixed(2)}–${word.end!.toStringAsFixed(2)}초',
                      ),
                    ),
                ],
              ),
            ],
            if (!analysis.audioChanged)
              const Text(
                '이번에는 자동 조정을 적용하지 않았어요. 원본 목소리를 듣거나 아래에서 음정을 직접 조절할 수 있어요.',
              ),
            if (analysis.sentenceDiagnosis != null) ...[
              const SizedBox(height: 10),
              const Divider(height: 16),
              Builder(
                builder: (context) {
                  final diag = analysis.sentenceDiagnosis!;
                  final revertedWithTempoCount = diag.words
                      .where(
                        (w) =>
                            w.outcome == 'reverted_verification_failed' &&
                            w.tempoApplied,
                      )
                      .length;
                  final uncertainCount = diag.words
                      .where((w) => w.alignmentStatus == 'uncertain')
                      .length;
                  final summaryDetails = <String>[
                    if (diag.pausesShortened > 0)
                      '긴 쉼 ${diag.pausesShortened}곳(${diag.totalPauseRemovedMs}ms) 줄임',
                    if (diag.tempoAdjustedWords > 0)
                      '말 빠르기 ${diag.tempoAdjustedWords}개 조절',
                    if (diag.revertedWordCount > 0)
                      revertedWithTempoCount > 0
                          ? '억양 원래대로 유지 ${diag.revertedWordCount}개(그중 말 빠르기 조절 $revertedWithTempoCount개)'
                          : '억양 원래대로 유지 ${diag.revertedWordCount}개',
                    if (uncertainCount > 0) '위치 미확인 $uncertainCount개',
                    if (diag.rawBoundaryGuardedWordCount > 0)
                      '주변 보호 유지 ${diag.rawBoundaryGuardedWordCount}개',
                  ];
                  final countSummary = diag.totalWordCount == 0
                      ? '확인된 낱말이 없어요.'
                      : diag.appliedWordCount > 0
                      ? '전체 ${diag.totalWordCount}개 중 ${diag.appliedWordCount}개 낱말을 조정했어요.'
                      : '전체 ${diag.totalWordCount}개 낱말 모두 원래 목소리를 유지했어요.';
                  return Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        '낱말별 조정 결과',
                        style: TextStyle(
                          fontWeight: FontWeight.w600,
                          fontSize: 13,
                        ),
                      ),
                      const SizedBox(height: 3),
                      Text(
                        countSummary,
                        style: const TextStyle(fontSize: 12),
                      ),
                      if (summaryDetails.isNotEmpty) ...[
                        const SizedBox(height: 2),
                        Text(
                          summaryDetails.join(' · '),
                          style: const TextStyle(
                            fontSize: 11,
                            color: Color(0xff4b5563),
                          ),
                        ),
                      ],
                      if (diag.rawBoundaryGuardedWordCount > 0 ||
                          (diag.rawBoundaryGuardNote?.isNotEmpty ?? false)) ...[
                        const SizedBox(height: 4),
                        Container(
                          width: double.infinity,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 8,
                            vertical: 6,
                          ),
                          decoration: BoxDecoration(
                            color: const Color(0xfffffbeb),
                            borderRadius: BorderRadius.circular(6),
                            border: Border.all(color: const Color(0xfffde68a)),
                          ),
                          child: const Text(
                            '정확한 위치를 확인하기 어려운 낱말과 그 주변은 그대로 남겨뒀어요.',
                            style: TextStyle(
                              fontSize: 11,
                              color: Color(0xff92400e),
                            ),
                          ),
                        ),
                      ],
                      const SizedBox(height: 6),
                      for (final wd in diag.words)
                        Padding(
                          padding: const EdgeInsets.only(bottom: 6),
                          child: Container(
                            width: double.infinity,
                            padding: const EdgeInsets.all(8),
                            decoration: BoxDecoration(
                              color: const Color(0xfff9fafb),
                              borderRadius: BorderRadius.circular(8),
                              border: Border.all(
                                color: const Color(0xffe5e7eb),
                              ),
                            ),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  '${wd.text} · ${wd.alignmentStatus == 'aligned' ? '위치 확인' : '위치 미확인'}'
                                  '${wd.start != null && wd.end != null && wd.durationMs != null ? ' · ${wd.start!.toStringAsFixed(2)}–${wd.end!.toStringAsFixed(2)}초 (${wd.durationMs}ms)' : ' · 구간 미확인'}',
                                  style: const TextStyle(
                                    fontWeight: FontWeight.w600,
                                    fontSize: 12,
                                  ),
                                ),
                                const SizedBox(height: 2),
                                Text(
                                  ProsodyDiagnostics._outcomeLabel(
                                    wd.outcome,
                                    plannedAction: wd.plannedAction,
                                    tempoApplied: wd.tempoApplied,
                                    tempoRate: wd.tempoRate,
                                  ),
                                  style: const TextStyle(
                                    fontSize: 11,
                                    color: Color(0xff4b5563),
                                  ),
                                ),
                                const SizedBox(height: 2),
                                Text(
                                  _wordReasonText(wd),
                                  style: const TextStyle(
                                    fontSize: 11,
                                    color: Color(0xff374151),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                    ],
                  );
                },
              ),
            ],
          ],
        ),
      ],
    );
  }
}

class _SourcePitchPainter extends CustomPainter {
  _SourcePitchPainter(this.analysis);
  final ProsodyDiagnostics analysis;

  void _drawCurve(
    Canvas canvas,
    Size size,
    double totalDur,
    double? Function(ProsodyFrameDiagnostic) selector,
    Color color,
    double strokeWidth, {
    required bool mapTime,
  }) {
    final paint = Paint()
      ..color = color
      ..strokeWidth = strokeWidth;
    Offset? previous;
    for (final frame in analysis.frames) {
      final hz = selector(frame);
      if (hz == null) {
        previous = null;
        continue;
      }
      final t = mapTime ? analysis.mapSourceToOutput(frame.time) : frame.time;
      final point = Offset(
        (t / totalDur).clamp(0.0, 1.0) * size.width,
        size.height * (1 - (hz - 60) / 440),
      );
      if (previous != null) canvas.drawLine(previous, point, paint);
      previous = point;
    }
  }

  void _drawOutputCurve(Canvas canvas, Size size, double totalDur) {
    final paint = Paint()
      ..color = const Color(0xff1d4ed8)
      ..strokeWidth = 1.5;
    Offset? previous;
    if (analysis.outputFrames.isNotEmpty) {
      for (final frame in analysis.outputFrames) {
        final hz = frame.hz;
        if (hz == null) {
          previous = null;
          continue;
        }
        final point = Offset(
          (frame.time / totalDur).clamp(0.0, 1.0) * size.width,
          size.height * (1 - (hz - 60) / 440),
        );
        if (previous != null) canvas.drawLine(previous, point, paint);
        previous = point;
      }
      return;
    }
    _drawCurve(
      canvas,
      size,
      totalDur,
      (f) => f.outputHz,
      const Color(0xff1d4ed8),
      1.5,
      mapTime: false,
    );
  }

  @override
  void paint(Canvas canvas, Size size) {
    final mapTime = analysis.hasTimeChange;
    final totalDur = mapTime ? analysis.outputDuration : analysis.duration;
    _drawCurve(
      canvas,
      size,
      totalDur,
      (f) => f.hz,
      const Color(0xff196b40),
      1.6,
      mapTime: mapTime,
    );
    _drawCurve(
      canvas,
      size,
      totalDur,
      (f) => f.targetHz,
      const Color(0xffd97706),
      1.3,
      mapTime: mapTime,
    );
    _drawOutputCurve(canvas, size, totalDur);
  }

  @override
  bool shouldRepaint(_SourcePitchPainter oldDelegate) =>
      oldDelegate.analysis != analysis;
}
