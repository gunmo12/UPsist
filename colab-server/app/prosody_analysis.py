"""Continuous F0 diagnostics, context-aware target curve generation, and TD-PSOLA resynthesis."""
from __future__ import annotations

import base64
import io
import math
import re
import wave
from collections import Counter

import numpy as np

from .schemas import (
    AlignedWord,
    AlignmentAnalysis,
    PitchFrame,
    ProsodyAnalysis,
    ProsodySentenceDiagnostics,
    WordDiagnostic,
    WordProsodyPlan,
)
from .time_scale import validated_anchored_word_bounds, validated_guarded_word_bounds
from .voice import VoiceError, read_wav

SAMPLE_RATE = 16000
HOP_LENGTH = 160
FRAME_STEP_SEC = 0.01
F0_MIN_HZ = 60.0
F0_MAX_HZ = 500.0
HPF_CUTOFF_HZ = 60.0
MIN_VOICED_PROB = 0.15
MAX_FRAME_STEP_ST = 0.18  # Max 18 st/s between 10ms frames to prevent boundary jumps

_FOCUS_KEYWORDS = (
    "하루만",
    "조금만",
    "잠깐만",
    "내일까지",
    "오늘까지",
    "이번만",
    "제발",
    "부탁",
    "연장",
    "미뤄",
    "꼭",
    "정말",
    "중요",
    "먼저",
)
_SOFTEN_KEYWORDS = (
    "교수님",
    "선생님",
    "팀장님",
    "사장님",
    "선배님",
    "혹시",
    "죄송",
    "미안",
    "실례",
    "저기",
)
_QUESTION_REQUEST_ENDINGS = (
    "까요",
    "인가요",
    "있나요",
    "없나요",
    "될까요",
    "할까요",
    "실까요",
    "시겠어요",
    "주실래요",
    "줄래요",
    "미뤄줘",
    "해줘",
    "주세요",
    "주시면",
)
_DECLARATIVE_ENDINGS = (
    "습니다",
    "입니다",
    "ㅂ니다",
    "네요",
    "군요",
    "거예요",
    "게요",
    "다",
)
_GREETING_OR_EXCLAMATION_STEMS = (
    "안녕하세",
    "안녕하십",
    "반갑습",
    "반가워",
    "감사합",
    "고맙습",
    "고마워",
    "수고하세",
    "수고하셨",
    "화이팅",
    "파이팅",
    "축하",
    "환영",
)


def _is_greeting_or_exclamation(transcript: str) -> bool:
    stripped = transcript.strip()
    if stripped.endswith(("!", "！")):
        return True
    return any(stem in stripped for stem in _GREETING_OR_EXCLAMATION_STEMS)


def _pcm_to_wav_bytes(samples: np.ndarray) -> bytes:
    # read_wav divides PCM16 by 32768: use the exact inverse on unchanged samples.
    clipped = np.clip(np.round(samples * 32768.0), -32768, 32767).astype("<i2")
    with io.BytesIO() as output:
        with wave.open(output, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(clipped.tobytes())
        return output.getvalue()


def _prepare_pitch_signal(y: np.ndarray) -> np.ndarray:
    """Remove DC offset and sub-speech AC hum/rumble for pitch tracking only."""
    from scipy.signal import butter, sosfiltfilt

    y_clean = y.astype(np.float64) - float(np.mean(y))
    if len(y_clean) >= 32:
        sos = butter(4, HPF_CUTOFF_HZ / (SAMPLE_RATE / 2), btype="highpass", output="sos")
        y_clean = sosfiltfilt(sos, y_clean)
    return y_clean.astype(np.float32)


def _periodicity_at_pitch(y: np.ndarray, index: int, hz: float) -> float:
    """Independent waveform support for pYIN's low-probability voiced frames.

    This never invents F0 for an unvoiced frame. pYIN must already have selected
    a finite voiced pitch. Its prior-dependent probability is not accuracy.
    """
    center = index * HOP_LENGTH
    segment = y[max(0, center - 512):min(len(y), center + 512)].astype(np.float64)
    lag = int(round(SAMPLE_RATE / hz))
    if len(segment) < lag + 96:
        return 0.0
    best = 0.0
    for shift in range(max(1, lag - 2), lag + 3):
        a, b = segment[:-shift], segment[shift:]
        a, b = a - np.mean(a), b - np.mean(b)
        denominator = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
        if denominator > 1e-12:
            best = max(best, float(np.dot(a, b)) / denominator)
    return best


def source_pitch(data: bytes, *, diagnostics: dict | None = None) -> list[PitchFrame]:
    import librosa

    y = read_wav(data)
    y_pitch = _prepare_pitch_signal(y)
    tracking_rms = float(np.sqrt(np.mean(y_pitch * y_pitch)))
    # Tracking only: bounded gain does not change the synthesized source audio.
    gain = min(3.0, 0.05 / max(tracking_rms, 1e-9),
               0.95 / max(float(np.max(np.abs(y_pitch))), 1e-9))
    if gain > 1.0:
        y_pitch = y_pitch * gain
    if float(np.sqrt(np.mean(y_pitch * y_pitch))) < 0.005:
        raise VoiceError("말소리가 너무 작습니다. 원본을 유지합니다.")
    f0, voiced, probability = librosa.pyin(
        y_pitch,
        sr=SAMPLE_RATE,
        fmin=F0_MIN_HZ,
        fmax=F0_MAX_HZ,
        frame_length=1024,
        hop_length=HOP_LENGTH,
    )
    rms = librosa.feature.rms(y=y_pitch, frame_length=1024, hop_length=HOP_LENGTH)[0]
    frame_rms_floor = min(0.005, max(0.0015, float(np.percentile(rms, 90)) * 0.10))
    frames: list[PitchFrame] = []
    duration = len(y) / SAMPLE_RATE
    for i, (hz, flag, confidence) in enumerate(zip(f0, voiced, probability)):
        time = round(i * FRAME_STEP_SEC, 6)
        if time > duration + 1e-9:
            break
        conf = float(np.clip(confidence, 0.0, 1.0)) if np.isfinite(confidence) else 0.0
        issue = None
        if rms[i] < frame_rms_floor:
            issue = "low_energy"
        elif not flag or not np.isfinite(hz) or not (F0_MIN_HZ <= float(hz) <= F0_MAX_HZ):
            issue = "unvoiced"
        elif conf < MIN_VOICED_PROB and _periodicity_at_pitch(y_pitch, i, float(hz)) < 0.65:
            issue = "low_confidence"
        frames.append(
            PitchFrame(
                time=time,
                f0_hz=float(hz) if issue is None else None,
                voiced=issue is None,
                confidence=conf,
                issue=issue,
            )
        )
    # Mask both sides of isolated jumps/octave errors; do not invent replacement F0.
    suspect: set[int] = set()
    for i in range(1, len(frames)):
        a, b = frames[i - 1], frames[i]
        if a.voiced and b.voiced and a.f0_hz is not None and b.f0_hz is not None:
            if abs(12.0 * math.log2(b.f0_hz / a.f0_hz)) > 4.0:
                suspect.update((i - 1, i))
    for i in suspect:
        frames[i] = frames[i].model_copy(
            update={"f0_hz": None, "voiced": False, "issue": "jump"}
        )
    if diagnostics is not None:
        raw_probability = np.asarray(probability)[np.asarray(voiced, dtype=bool)]
        raw_probability = raw_probability[np.isfinite(raw_probability)]
        diagnostics.update({
            "duration_seconds": duration,
            "tracking_gain": max(1.0, gain),
            "raw_voiced_frames": int(np.count_nonzero(voiced)),
            "raw_voiced_mask": [bool(v) for v in voiced[:len(frames)]],
            "raw_voiced_probability_percentiles": (
                np.percentile(raw_probability, [10, 50, 90]).tolist()
                if raw_probability.size else []),
            "final_frame_counts": dict(Counter(f.issue or "accepted" for f in frames)),
        })
    return frames


def _span_frame_indices(
    start: float | None, end: float | None, frames: list[PitchFrame]
) -> list[int]:
    if start is None or end is None or end <= start:
        return []
    return [
        idx
        for idx, frame in enumerate(frames)
        if start - 1e-6 <= frame.time <= end + 1e-6
    ]


def _compute_word_f0_breakdown(
    start: float | None,
    end: float | None,
    frames: list[PitchFrame],
    raw_voiced_mask: list[bool] | None = None,
) -> dict[str, int]:
    span_idx = _span_frame_indices(start, end, frames)
    if not span_idx:
        return {
            "total_f0_frames": 0,
            "voiced_frames": 0,
            "valid_f0_frames": 0,
            "excluded_low_energy": 0,
            "excluded_unvoiced": 0,
            "excluded_low_confidence": 0,
            "excluded_jump": 0,
        }
    total = len(span_idx)
    valid = 0
    raw_voiced = 0
    low_energy = 0
    unvoiced = 0
    low_confidence = 0
    jump = 0
    for idx in span_idx:
        frame = frames[idx]
        if raw_voiced_mask is not None and idx < len(raw_voiced_mask):
            if raw_voiced_mask[idx]:
                raw_voiced += 1
        elif frame.voiced or frame.issue in {"low_confidence", "jump"}:
            raw_voiced += 1
        if frame.voiced and frame.f0_hz is not None:
            valid += 1
        elif frame.issue == "low_energy":
            low_energy += 1
        elif frame.issue == "low_confidence":
            low_confidence += 1
        elif frame.issue == "jump":
            jump += 1
        else:
            unvoiced += 1
    return {
        "total_f0_frames": total,
        "voiced_frames": raw_voiced,
        "valid_f0_frames": valid,
        "excluded_low_energy": low_energy,
        "excluded_unvoiced": unvoiced,
        "excluded_low_confidence": low_confidence,
        "excluded_jump": jump,
    }


def _word_frame_indices(
    word: AlignedWord, frames: list[PitchFrame]
) -> list[int]:
    if word.status != "aligned" or word.start is None or word.end is None:
        return []
    return [
        idx
        for idx, frame in enumerate(frames)
        if word.start - 1e-6 <= frame.time <= word.end + 1e-6
        and frame.voiced
        and frame.f0_hz is not None
    ]


def _pitch_stats_for_indices(
    voiced_idx: list[int], frames: list[PitchFrame]
) -> tuple[float | None, float]:
    if len(voiced_idx) < 3:
        return None, 0.0
    times = np.array([frames[i].time for i in voiced_idx], dtype=np.float64)
    hz = np.array([float(frames[i].f0_hz) for i in voiced_idx], dtype=np.float64)
    mean_hz = float(np.clip(np.mean(hz), F0_MIN_HZ, F0_MAX_HZ))
    span = float(times[-1] - times[0])
    if len(voiced_idx) < 5 or span < 0.04:
        return mean_hz, 0.0
    semitones = 12.0 * np.log2(hz / hz[0])
    slope = float(np.polyfit(times - times[0], semitones, 1)[0])
    return mean_hz, float(np.clip(slope, -40.0, 40.0))


def _word_pitch_stats(
    word: AlignedWord, frames: list[PitchFrame]
) -> tuple[float | None, float]:
    return _pitch_stats_for_indices(_word_frame_indices(word, frames), frames)


def _guarded_word_pitch_stats(
    idx: int, alignment: AlignmentAnalysis, frames: list[PitchFrame]
) -> tuple[float | None, float]:
    return _pitch_stats_for_indices(_guarded_word_frame_indices(idx, alignment, frames), frames)


def _effective_guarded_bounds(
    start: float,
    end: float,
    raw_start: float | None,
    raw_end: float | None,
    left_uncertain: bool,
    right_uncertain: bool,
    duration: float | None = None,
) -> tuple[float, float]:
    """Validate and anchor 40ms uncertain-neighbor guard to raw CTC bounds; fail closed when missing/invalid."""
    if end <= start:
        return end, start
    if left_uncertain or right_uncertain:
        if raw_start is None or raw_end is None:
            return end, start
        if (
            raw_start < 0.0
            or raw_end <= raw_start
            or (duration is not None and raw_end > duration + 1e-6)
            or raw_start >= end
            or raw_end <= start
            or (left_uncertain and raw_start < start - 1e-4)
            or (right_uncertain and raw_end > end + 1e-4)
        ):
            return end, start
        g_start = (max(start, raw_start) if left_uncertain else start) + (
            0.04 if left_uncertain else 0.0
        )
        g_end = (min(end, raw_end) if right_uncertain else end) - (
            0.04 if right_uncertain else 0.0
        )
        if g_end <= g_start:
            return end, start
        return g_start, g_end
    return start, end


def _alignment_guarded_bounds(alignment: AlignmentAnalysis) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for idx, word in enumerate(alignment.words):
        if word.status != "aligned" or word.start is None or word.end is None:
            continue
        guarded = validated_guarded_word_bounds(idx, alignment)
        bounds[word.id] = guarded if guarded is not None else (float(word.end), float(word.start))
    return bounds


def _guarded_word_frame_indices(
    idx: int, alignment: AlignmentAnalysis, frames: list[PitchFrame]
) -> list[int]:
    guarded = validated_guarded_word_bounds(idx, alignment)
    if guarded is None:
        return []
    start, end = guarded
    return [
        i
        for i, frame in enumerate(frames)
        if start - 1e-6 <= frame.time <= end + 1e-6
        and frame.voiced
        and frame.f0_hz is not None
    ]


def _is_raw_boundary_missing_or_invalid(idx: int, alignment: AlignmentAnalysis) -> bool:
    words = alignment.words
    if idx < 0 or idx >= len(words):
        return False
    word = words[idx]
    if word.status != "aligned" or word.start is None or word.end is None or word.end <= word.start:
        return False
    left_unc = idx > 0 and words[idx - 1].status == "uncertain"
    right_unc = idx + 1 < len(words) and words[idx + 1].status == "uncertain"
    if not (left_unc or right_unc):
        return False
    return validated_anchored_word_bounds(idx, alignment) is None


def _raw_boundary_guard_notice(raw_guarded_count: int) -> str | None:
    if raw_guarded_count <= 0:
        return None
    return (
        f"미확인 어절 인접 {raw_guarded_count}어절은 원시 경계(raw_start/raw_end) 누락·무효로 "
        "안전 보류(원본 유지)했습니다. 이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요."
    )


def _append_raw_boundary_guard_notice(
    base_text: str, guard_note: str | None, max_len: int
) -> str:
    if not guard_note:
        return base_text[:max_len]
    if "원시 경계" in base_text:
        if "워커" in base_text:
            return base_text[:max_len]
        addition = "이전 정렬 워커를 사용 중이면 최신 워커로 갱신해 주세요."
    else:
        addition = guard_note
    if len(base_text) + 1 + len(addition) <= max_len:
        return f"{base_text} {addition}"
    if len(addition) + 2 >= max_len:
        return addition[:max_len]
    head_budget = max_len - len(addition) - 2
    return f"{base_text[:head_budget].rstrip()}… {addition}"


def _summarize_word_list(
    words: list[str],
    *,
    max_items: int = 3,
    max_item_chars: int = 16,
    max_total_chars: int = 44,
) -> str:
    if not words:
        return ""
    joined = ", ".join(words)
    if len(words) <= max_items and len(joined) <= max_total_chars:
        return joined
    clipped = [
        (w[: max_item_chars - 1] + "…") if len(w) > max_item_chars else w
        for w in words[:max_items]
    ]
    shown_items: list[str] = []
    for item in clipped:
        candidate_list = shown_items + [item]
        rem = len(words) - len(candidate_list)
        suffix = f" 외 {rem}어절" if rem > 0 else ""
        candidate = ", ".join(candidate_list) + suffix
        if len(candidate) <= max_total_chars or not shown_items:
            shown_items = candidate_list
        else:
            break
    rem = len(words) - len(shown_items)
    suffix = f" 외 {rem}어절" if rem > 0 else ""
    result = ", ".join(shown_items) + suffix
    if len(result) > max_total_chars and len(shown_items) == 1:
        max_w = max(4, max_total_chars - len(suffix) - 1)
        first_w = words[0]
        trimmed_w = (first_w[:max_w] + "…") if len(first_w) > max_w else first_w
        result = trimmed_w + suffix
    return result


def _format_pitch_reverted_with_tempo_detail(
    base_detail: str, tempo_rate: float, max_len: int = 250
) -> str:
    """Replace full-original phrasing with pitch-rollback + tempo detail."""
    suffix = f"억양만 원본으로 복귀했고 말 빠르기 조절({tempo_rate:.2f}x)을 적용했습니다."
    prefix = base_detail.strip()
    for original_phrase in ("원본 음성을 유지했습니다.", "원본을 유지했습니다."):
        if prefix.endswith(original_phrase):
            prefix = prefix[: -len(original_phrase)].strip()
    if not prefix:
        return suffix[:max_len]
    combined = f"{prefix} {suffix}"
    if len(combined) <= max_len:
        return combined
    prefix_budget = max(0, max_len - len(suffix) - 2)
    if prefix_budget <= 0:
        return suffix[:max_len]
    return f"{prefix[:prefix_budget].rstrip()}… {suffix}"


def _append_tempo_detail(base_detail: str, tempo_rate: float, max_len: int = 250) -> str:
    """Append applied tempo scaling detail to an existing word diagnostic reason idempotently."""
    suffix = f"말 빠르기 조절({tempo_rate:.2f}x)도 적용했습니다."
    prefix = base_detail.strip()
    if f"말 빠르기 조절({tempo_rate:.2f}x)" in prefix:
        return prefix[:max_len]
    if not prefix:
        return suffix[:max_len]
    combined = f"{prefix} {suffix}"
    if len(combined) <= max_len:
        return combined
    prefix_budget = max(0, max_len - len(suffix) - 2)
    if prefix_budget <= 0:
        return suffix[:max_len]
    return f"{prefix[:prefix_budget].rstrip()}… {suffix}"


def _compose_outcome_summary(
    *,
    is_partial: bool,
    has_uncertain_english: bool,
    adjusted_words_list: list[str],
    pauses_shortened: int,
    total_pause_removed_ms: int,
    tempo_words_list: list[str],
    reverted_words_list: list[str],
    raw_guard_note: str | None,
    max_len: int,
    reverted_with_tempo_words_list: list[str] | None = None,
) -> str:
    reverted_with_tempo = list(reverted_with_tempo_words_list or [])
    total_tempo = len(tempo_words_list) + len(reverted_with_tempo)
    total_reverted = len(reverted_words_list) + len(reverted_with_tempo)
    adj_preview = _summarize_word_list(
        adjusted_words_list, max_items=3, max_item_chars=16, max_total_chars=52
    )
    tempo_preview = _summarize_word_list(
        tempo_words_list, max_items=2, max_item_chars=14, max_total_chars=34
    )
    reverted_only_preview = _summarize_word_list(
        reverted_words_list, max_items=2, max_item_chars=14, max_total_chars=34
    )
    reverted_tempo_preview = _summarize_word_list(
        reverted_with_tempo, max_items=2, max_item_chars=14, max_total_chars=34
    )
    pause_note = (
        f" 긴 쉼 {pauses_shortened}곳(총 {total_pause_removed_ms}ms)을 줄였습니다."
        if pauses_shortened > 0
        else ""
    )
    tempo_note = (
        f" 말 빠르기({tempo_preview})를 음높이 유지 상태로 다듬었습니다."
        if tempo_words_list
        else ""
    )
    reverted_tempo_note = (
        f" 억양 검증 기준 미달 어절({reverted_tempo_preview})은 억양만 원본으로 복귀하고 말 빠르기만 다듬었습니다."
        if reverted_with_tempo
        else ""
    )
    reverted_only_note = (
        f" 억양 검증 기준 미달 어절({reverted_only_preview})은 원본을 유지했습니다."
        if reverted_words_list
        else ""
    )
    if is_partial:
        base = (
            f"일부 영문 발음을 확인하지 못해 해당 구간은 원본을 유지했어요. 확인된 구간({adj_preview})만 억양을 조정했습니다."
            if (has_uncertain_english and adj_preview)
            else (
                "일부 영문 발음을 확인하지 못해 해당 구간은 원본을 유지했어요."
                if has_uncertain_english
                else (
                    f"일부 구간의 발음 위치를 확인하지 못해 해당 구간은 원본을 유지했어요. 확인된 구간({adj_preview})만 억양을 조정했습니다."
                    if adj_preview
                    else "일부 구간의 발음 위치를 확인하지 못해 해당 구간은 원본을 유지했어요."
                )
            )
        )
        tier1 = base + pause_note + tempo_note + reverted_tempo_note + reverted_only_note
    elif adjusted_words_list:
        if total_tempo > 0:
            tier1 = (
                f"조정 대상 어절({adj_preview})에 연속 F0 억양 곡선을 적용하고 출력 음정을 확인했습니다."
                + pause_note
                + tempo_note
                + reverted_tempo_note
                + " 억양·속도 미조정 어절과 무성음은 원본을 보존했습니다."
                + reverted_only_note
            )
        else:
            tier1 = (
                f"조정 대상 어절({adj_preview})에 연속 F0 억양 곡선을 적용하고 출력 음정을 확인했습니다."
                + pause_note
                + " 비대상 어절과 무성음은 원본을 보존했습니다."
                + reverted_only_note
            )
    else:
        pitch_kept_lead = (
            "억양 조정은 원본으로 복귀했고,"
            if total_reverted > 0
            else "음정 곡선은 자연스러워 원본을 유지했고,"
        )
        tier1 = (
            f"{pitch_kept_lead}{pause_note}{tempo_note}{reverted_tempo_note} 다른 발음·무성음 구간은 원본을 보존했습니다."
            + reverted_only_note
        )

    if raw_guard_note is None:
        if len(tier1) <= max_len:
            return tier1
    elif len(tier1) + 1 + len(raw_guard_note) <= max_len:
        return f"{tier1} {raw_guard_note}"

    # Tier 2 compact truthful summary so trailing outcomes (pause/tempo/rollback/guard) never truncate.
    parts: list[str] = []
    if is_partial:
        parts.append("일부 영문 미확인 구간 원본 유지." if has_uncertain_english else "일부 미확인 구간 원본 유지.")
    elif adjusted_words_list:
        parts.append("미조정 어절·무성음 원본 보존." if total_tempo > 0 else "비대상·무성음 원본 보존.")
    elif total_reverted > 0:
        parts.append("억양 원본 복귀.")
    else:
        parts.append("음정 원본 유지.")
    if adjusted_words_list:
        compact_adj = _summarize_word_list(
            adjusted_words_list, max_items=1, max_item_chars=12, max_total_chars=24
        )
        parts.append(f"억양 {len(adjusted_words_list)}어절({compact_adj}) 조정.")
    if pauses_shortened > 0:
        parts.append(f"쉼 {pauses_shortened}곳({total_pause_removed_ms}ms) 단축.")
    if total_tempo > 0:
        parts.append(f"속도 {total_tempo}어절 조정.")
    if total_reverted > 0:
        if reverted_with_tempo:
            parts.append(f"억양 검증 원복 {total_reverted}어절(중 {len(reverted_with_tempo)}어절 속도 적용).")
        else:
            parts.append(f"억양 검증 원복 {total_reverted}어절.")
    compact_base = " ".join(parts)
    return _append_raw_boundary_guard_notice(compact_base, raw_guard_note, max_len)


def _is_pitch_adjustable(word: AlignedWord, frames: list[PitchFrame]) -> bool:
    if (
        word.status != "aligned"
        or word.confidence < 0.65
        or word.start is None
        or word.end is None
    ):
        return False
    voiced_idx = _word_frame_indices(word, frames)
    if len(voiced_idx) < 5:
        return False
    return (frames[voiced_idx[-1]].time - frames[voiced_idx[0]].time) >= 0.04


def _is_guarded_pitch_adjustable(
    idx: int, alignment: AlignmentAnalysis, frames: list[PitchFrame]
) -> bool:
    word = alignment.words[idx]
    if not _is_pitch_adjustable(word, frames):
        return False
    if alignment.status != "partial":
        return True
    guarded_idx = _guarded_word_frame_indices(idx, alignment, frames)
    if len(guarded_idx) < 5:
        return False
    return (frames[guarded_idx[-1]].time - frames[guarded_idx[0]].time) >= 0.04


def _is_short_f0_exempt_word(word: AlignedWord, frames: list[PitchFrame]) -> bool:
    if (
        word.status != "aligned"
        or word.confidence < 0.65
        or word.start is None
        or word.end is None
    ):
        return False
    if word.local_similarity is not None and word.local_similarity < 0.62:
        return False
    if _is_pitch_adjustable(word, frames):
        return False
    dur = word.end - word.start
    valid_f0 = len(_word_frame_indices(word, frames))
    clean = word.text.strip(".,?!~ ")
    hangul_count = len(re.findall(r"[가-힣]", clean))
    has_multi_alpha = bool(re.search(r"[A-Za-z]{2,}", clean))
    has_long_digits = bool(re.search(r"\d{3,}", clean))
    if has_multi_alpha or has_long_digits:
        return False
    if hangul_count == 1:
        if dur <= 0.025 and valid_f0 == 0:
            return False
        return dur < 0.16
    if hangul_count == 2:
        return dur < 0.09
    if hangul_count == 0 and len(clean) <= 1:
        return dur < 0.09
    return False


def _is_alignment_short_f0_exempt(
    idx: int, alignment: AlignmentAnalysis, frames: list[PitchFrame]
) -> bool:
    """Apply short-word F0 exemption only when uncertain-adjacent boundaries are raw-verified."""
    if _is_raw_boundary_missing_or_invalid(idx, alignment):
        return False
    anchored = validated_anchored_word_bounds(idx, alignment)
    if anchored is None:
        return False
    word = alignment.words[idx]
    if (
        abs(anchored[0] - float(word.start or 0.0)) > 1e-6
        or abs(anchored[1] - float(word.end or 0.0)) > 1e-6
    ):
        word = word.model_copy(update={"start": anchored[0], "end": anchored[1]})
    return _is_short_f0_exempt_word(word, frames)


def _sentence_eligibility(
    alignment: AlignmentAnalysis, source_f0: list[PitchFrame]
) -> tuple[list[int], list[int], int, int]:
    aligned_indices = [
        i for i, w in enumerate(alignment.words) if w.status == "aligned"
    ]
    exempt_indices = {
        i
        for i in aligned_indices
        if _is_alignment_short_f0_exempt(i, alignment, source_f0)
    }
    denominator_indices = [i for i in aligned_indices if i not in exempt_indices]
    if not denominator_indices:
        denominator_indices = aligned_indices
        excluded_short = 0
    else:
        excluded_short = len(exempt_indices)
    passed_indices = [
        i for i in denominator_indices if _is_guarded_pitch_adjustable(i, alignment, source_f0)
    ]
    n_denom = len(denominator_indices)
    required_count = n_denom if n_denom <= 2 else max(2, math.ceil(n_denom * 0.6))
    return denominator_indices, passed_indices, required_count, excluded_short


def _is_question_or_request(transcript: str, tone: str, purpose: str) -> bool:
    stripped = transcript.strip()
    if stripped.endswith(("?", "？")):
        return True
    cleaned = stripped.rstrip(".!~ ")
    if any(cleaned.endswith(ending) for ending in _QUESTION_REQUEST_ENDINGS):
        if not any(cleaned.endswith(dec) for dec in ("습니다", "입니다")):
            return True
    if any(keyword in purpose for keyword in ("부탁", "요청", "질문", "문의", "양해")):
        return True
    if any(keyword in tone for keyword in ("부드럽", "공손", "친절")):
        if any(k in cleaned for k in ("미뤄", "연장", "가능", "안돼", "될까", "줄래")):
            return True
    return False


def _partial_baseline_f0_values(
    alignment: AlignmentAnalysis, source_f0: list[PitchFrame]
) -> list[float]:
    """Collect unique valid F0 values inside reliable, raw-anchored guarded bounds."""
    seen: set[int] = set()
    for idx, word in enumerate(alignment.words):
        if (
            word.status != "aligned"
            or word.confidence < 0.65
            or word.start is None
            or word.end is None
        ):
            continue
        seen.update(_guarded_word_frame_indices(idx, alignment, source_f0))
    return [float(source_f0[i].f0_hz) for i in sorted(seen) if source_f0[i].f0_hz is not None]


def _partial_baseline_status(
    alignment: AlignmentAnalysis, source_f0: list[PitchFrame], reliable_count: int
) -> tuple[bool, int, int, bool]:
    if alignment.status != "partial":
        return False, 0, 0, False
    guarded_vals = _partial_baseline_f0_values(alignment, source_f0)
    guarded_frames = len(guarded_vals)
    aligned_count = sum(1 for w in alignment.words if w.status == "aligned")
    low_cov = aligned_count < max(1, math.ceil(len(alignment.words) * 0.5))
    required_frames = 25 if low_cov else 10
    blocked = guarded_frames < required_frames or (low_cov and reliable_count < 2)
    return blocked, guarded_frames, required_frames, low_cov


def _is_partial_baseline_insufficient(
    alignment: AlignmentAnalysis, source_f0: list[PitchFrame], reliable_count: int
) -> bool:
    return _partial_baseline_status(alignment, source_f0, reliable_count)[0]


def plan_word_prosody(
    alignment: AlignmentAnalysis,
    source_f0: list[PitchFrame],
    tone: str = "자연스럽게",
    purpose: str = "원래 의도 유지",
) -> list[WordProsodyPlan]:
    """Derive context-aware per-word prosody plans without LLM 4-chunk guessing."""
    if alignment.status not in {"candidate", "partial"} or not alignment.words:
        return []
    voiced_all = [float(f.f0_hz) for f in source_f0 if f.voiced and f.f0_hz is not None]
    if len(voiced_all) < 10:
        return [
            WordProsodyPlan(
                word_id=w.id,
                text=w.text,
                action="keep",
                reason="유성 음정 구간이 부족하여 원본을 유지합니다.",
            )
            for w in alignment.words
        ]
    if alignment.status == "partial":
        _denom, reliable_idx, _req, _exc = _sentence_eligibility(alignment, source_f0)
        if _is_partial_baseline_insufficient(alignment, source_f0, len(reliable_idx)):
            return [
                WordProsodyPlan(
                    word_id=w.id,
                    text=w.text,
                    action="keep",
                    reason="문장 기준선 확보에 필요한 보호 구간의 유효 음정 프레임이 부족해 원본을 유지합니다.",
                )
                for w in alignment.words
            ]
        baseline_hz = float(np.median(_partial_baseline_f0_values(alignment, source_f0)))
    else:
        baseline_hz = float(np.median(voiced_all))
    question_or_request = _is_question_or_request(alignment.transcript, tone, purpose)
    calm_tone = any(k in tone for k in ("차분", "정중", "격식", "단호"))
    plans: list[WordProsodyPlan] = []
    num_words = len(alignment.words)

    for idx, word in enumerate(alignment.words):
        if word.status != "aligned" or word.start is None or word.end is None:
            plans.append(
                WordProsodyPlan(
                    word_id=word.id,
                    text=word.text,
                    action="keep",
                    reason="발음 위치를 확인하지 못해 원본을 유지합니다.",
                )
            )
            continue
        mean_hz, slope_st = _guarded_word_pitch_stats(idx, alignment, source_f0)
        if not _is_guarded_pitch_adjustable(idx, alignment, source_f0) or mean_hz is None:
            if word.confidence < 0.65:
                keep_reason = f"어절 정렬 음향 점수({word.confidence:.2f})가 부족해 원본을 유지합니다."
            elif _is_raw_boundary_missing_or_invalid(idx, alignment):
                keep_reason = "인접 미확인 어절의 원시 경계 정보가 없거나 유효하지 않아 안전을 위해 원본을 유지합니다."
            elif _is_alignment_short_f0_exempt(idx, alignment, source_f0):
                keep_reason = "짧은 어절이라 발음 위치는 확인됐지만 억양 곡선 조정 대상에서 제외하고 원본을 유지합니다."
            elif _is_pitch_adjustable(word, source_f0):
                keep_reason = "인접 미확인 어절 보호 구간 제외 후 유효 F0 프레임이 부족해 원본을 유지합니다."
            else:
                keep_reason = "유효 F0 프레임이 부족해 억양을 변경하지 않고 원본을 유지합니다."
            plans.append(
                WordProsodyPlan(
                    word_id=word.id,
                    text=word.text,
                    action="keep",
                    source_mean_hz=mean_hz,
                    reason=keep_reason,
                )
            )
            continue

        rel_st = 12.0 * math.log2(mean_hz / baseline_hz)
        clean_word = word.text.strip(".,?!~ ")
        is_last = idx == num_words - 1

        if is_last:
            if question_or_request and slope_st < 2.2 and rel_st < 2.2:
                plans.append(
                    WordProsodyPlan(
                        word_id=word.id,
                        text=word.text,
                        action="rise_end",
                        target_semitones=1.6,
                        target_slope_st_per_sec=4.0,
                        source_mean_hz=mean_hz,
                        reason="부탁·질문 의도가 자연스럽게 전달되도록 말끝 억양을 완만하게 올립니다.",
                    )
                )
                continue
            if (not question_or_request or calm_tone) and (slope_st > 2.5 or rel_st > 1.8):
                plans.append(
                    WordProsodyPlan(
                        word_id=word.id,
                        text=word.text,
                        action="fall_end",
                        target_semitones=-1.5,
                        target_slope_st_per_sec=-3.5,
                        source_mean_hz=mean_hz,
                        reason="차분하고 안정적인 마무리를 위해 말끝 음정을 부드럽게 낮춥니다.",
                    )
                )
                continue

        if any(k in clean_word for k in _SOFTEN_KEYWORDS) and rel_st > 1.5:
            plans.append(
                WordProsodyPlan(
                    word_id=word.id,
                    text=word.text,
                    action="soften",
                    target_semitones=-1.5,
                    target_slope_st_per_sec=-1.2,
                    source_mean_hz=mean_hz,
                    reason="호칭·완화 표현이 과하게 들리지 않도록 음정을 부드럽게 낮춥니다.",
                )
            )
            continue

        if any(k in clean_word for k in _FOCUS_KEYWORDS) and rel_st < 1.0:
            plans.append(
                WordProsodyPlan(
                    word_id=word.id,
                    text=word.text,
                    action="emphasize",
                    target_semitones=1.6,
                    target_slope_st_per_sec=1.2,
                    source_mean_hz=mean_hz,
                    reason="핵심 요청 낱말의 의미가 분명히 들리도록 완만한 강조 곡선을 적용합니다.",
                )
            )
            continue

        if rel_st > 2.8 and calm_tone:
            plans.append(
                WordProsodyPlan(
                    word_id=word.id,
                    text=word.text,
                    action="soften",
                    target_semitones=-1.5,
                    target_slope_st_per_sec=-1.0,
                    source_mean_hz=mean_hz,
                    reason="전체 문장 흐름에서 급격히 높은 어절을 완만하게 다듬습니다.",
                )
            )
            continue

        plans.append(
            WordProsodyPlan(
                word_id=word.id,
                text=word.text,
                action="keep",
                source_mean_hz=mean_hz,
                reason="현재 실험 규칙에서 조정할 근거가 없어 원본을 유지합니다.",
            )
        )

    if all(p.action == "keep" for p in plans) and plans:
        denominator_indices, reliable_indices, min_reliable, _excluded = _sentence_eligibility(
            alignment, source_f0
        )
        if denominator_indices and len(reliable_indices) >= min_reliable:
            stats_by_idx = {
                i: _guarded_word_pitch_stats(i, alignment, source_f0)
                for i in reliable_indices
            }
            rel_sts_by_idx = {
                i: 12.0 * math.log2(float(stats_by_idx[i][0]) / baseline_hz)
                for i in reliable_indices
            }
            slopes_by_idx = {i: stats_by_idx[i][1] for i in reliable_indices}
            pitch_span_st = max(rel_sts_by_idx.values()) - min(rel_sts_by_idx.values())
            max_abs_slope = max(abs(s) for s in slopes_by_idx.values())
            is_monotone = pitch_span_st < 1.2 and max_abs_slope < 2.2
            greeting_or_excl = _is_greeting_or_exclamation(alignment.transcript)
            if num_words >= 2:
                if is_monotone:
                    non_final = [i for i in reliable_indices if i < num_words - 1]
                    if non_final:
                        focus_idx = next(
                            (
                                i for i in non_final
                                if len(alignment.words[i].text.strip(".,?!~ ")) >= 2
                                and alignment.words[i].text.strip(".,?!~ ")
                                not in {"제", "내", "저", "그", "이", "더", "좀"}
                            ),
                            non_final[0],
                        )
                        if rel_sts_by_idx[focus_idx] < 0.8:
                            w = alignment.words[focus_idx]
                            plans[focus_idx] = WordProsodyPlan(
                                word_id=w.id,
                                text=w.text,
                                action="emphasize",
                                target_semitones=1.5,
                                target_slope_st_per_sec=1.2,
                                source_mean_hz=stats_by_idx[focus_idx][0],
                                reason="단조로운 발화 흐름에서 핵심 어절이 또렷하게 들리도록 완만한 강조 곡선을 적용합니다.",
                            )
                last_idx = num_words - 1
                if (
                    last_idx in reliable_indices
                    and not question_or_request
                    and not greeting_or_excl
                    and (is_monotone or slopes_by_idx[last_idx] > 1.2)
                ):
                    if plans[last_idx].action == "keep":
                        w = alignment.words[last_idx]
                        cleaned_last = w.text.strip(".,?!~ ")
                        is_explicit_decl = any(
                            cleaned_last.endswith(end) for end in _DECLARATIVE_ENDINGS
                        )
                        plans[last_idx] = WordProsodyPlan(
                            word_id=w.id,
                            text=w.text,
                            action="fall_end",
                            target_semitones=-1.5,
                            target_slope_st_per_sec=-3.5,
                            source_mean_hz=stats_by_idx[last_idx][0],
                            reason=(
                                "단조롭거나 끝이 올라간 평서문의 말끝을 차분하고 자연스럽게 마무리합니다."
                                if is_explicit_decl or is_monotone
                                else "평서문의 말끝 억양을 차분하고 자연스럽게 마무리합니다."
                            ),
                        )
            elif is_monotone and 0 in stats_by_idx:
                w = alignment.words[0]
                plans[0] = WordProsodyPlan(
                    word_id=w.id,
                    text=w.text,
                    action="rise_end" if question_or_request else "emphasize",
                    target_semitones=1.5,
                    target_slope_st_per_sec=3.0 if question_or_request else 1.2,
                    source_mean_hz=stats_by_idx[0][0],
                    reason="단조로운 단일 어절 발화에 자연스러운 억양 곡선을 적용합니다.",
                )

    return plans


def _tukey_arch(tau: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Smooth C1 arch that starts and ends at 0 with zero slope at boundaries."""
    w = np.ones_like(tau, dtype=np.float64)
    left = tau < alpha / 2.0
    right = tau > 1.0 - alpha / 2.0
    w[left] = 0.5 * (1.0 - np.cos(2.0 * np.pi * tau[left] / alpha))
    w[right] = 0.5 * (1.0 - np.cos(2.0 * np.pi * (1.0 - tau[right]) / alpha))
    return w


def _end_boundary_envelope(tau: np.ndarray) -> np.ndarray:
    """Smooth phrase-final contour envelope that ramps in smoothly and tapers at the tail."""
    env = np.zeros_like(tau, dtype=np.float64)
    onset = tau < 0.25
    core = (tau >= 0.25) & (tau <= 0.88)
    tail = tau > 0.88
    env[onset] = 0.5 * (1.0 - np.cos(np.pi * tau[onset] / 0.25)) * 0.65
    env[core] = 0.65 + 0.35 * ((tau[core] - 0.25) / 0.63)
    env[tail] = 0.5 * (1.0 + np.cos(np.pi * (tau[tail] - 0.88) / 0.12))
    return env


def build_target_f0_curve(
    source_f0: list[PitchFrame],
    words: list[AlignedWord],
    plans: list[WordProsodyPlan],
    *,
    guarded_bounds: dict[str, tuple[float, float]] | None = None,
) -> list[float | None]:
    """Build a continuous 10ms target F0 curve for voiced frames; None on unvoiced frames."""
    n_frames = len(source_f0)
    delta_st = np.zeros(n_frames, dtype=np.float64)
    keep_mask = np.ones(n_frames, dtype=bool)

    for word, plan in zip(words, plans):
        if (
            word.status != "aligned"
            or word.start is None
            or word.end is None
            or plan.action == "keep"
            or abs(plan.target_semitones) <= 1e-6
        ):
            continue
        if guarded_bounds and word.id in guarded_bounds:
            g_start, g_end = guarded_bounds[word.id]
            if g_end <= g_start:
                continue
            voiced_idx = [
                idx
                for idx, frame in enumerate(source_f0)
                if g_start - 1e-6 <= frame.time <= g_end + 1e-6
                and frame.voiced
                and frame.f0_hz is not None
            ]
        else:
            voiced_idx = _word_frame_indices(word, source_f0)
        if len(voiced_idx) < 5:
            continue
        idx_arr = np.array(voiced_idx, dtype=int)
        keep_mask[idx_arr] = False
        times = np.array([source_f0[i].time for i in voiced_idx], dtype=np.float64)
        span = max(float(times[-1] - times[0]), 0.04)
        tau = np.clip((times - times[0]) / span, 0.0, 1.0)

        if plan.action in ("emphasize", "soften"):
            arch = _tukey_arch(tau, alpha=0.45)
            slope_term = plan.target_slope_st_per_sec * (tau - 0.5) * min(span, 0.35) * 0.25
            word_delta = (plan.target_semitones + slope_term) * arch
        else:
            # rise_end or fall_end
            env = _end_boundary_envelope(tau)
            word_delta = plan.target_semitones * env

        delta_st[idx_arr] = np.clip(word_delta, -3.5, 3.5)

    # Smooth rate-of-change across consecutive voiced frames while preserving keep words at 0.0
    for i in range(1, n_frames):
        if not (source_f0[i - 1].voiced and source_f0[i].voiced):
            continue
        if keep_mask[i]:
            delta_st[i] = 0.0
            continue
        diff = delta_st[i] - delta_st[i - 1]
        if abs(diff) > MAX_FRAME_STEP_ST:
            delta_st[i] = delta_st[i - 1] + math.copysign(MAX_FRAME_STEP_ST, diff)

    for i in range(n_frames - 2, -1, -1):
        if not (source_f0[i].voiced and source_f0[i + 1].voiced):
            continue
        if keep_mask[i]:
            delta_st[i] = 0.0
            continue
        diff = delta_st[i] - delta_st[i + 1]
        if abs(diff) > MAX_FRAME_STEP_ST:
            delta_st[i] = delta_st[i + 1] + math.copysign(MAX_FRAME_STEP_ST, diff)

    target_f0: list[float | None] = []
    for i, frame in enumerate(source_f0):
        if not frame.voiced or frame.f0_hz is None:
            target_f0.append(None)
        else:
            hz = float(frame.f0_hz) * (2.0 ** (float(delta_st[i]) / 12.0))
            target_f0.append(float(np.clip(hz, F0_MIN_HZ, F0_MAX_HZ)))
    return target_f0


def _find_pitch_marks(y_seg: np.ndarray, period_samples: np.ndarray) -> list[int]:
    """Locate pitch-synchronous peak epochs across a voiced segment."""
    n = len(y_seg)
    if n < 64:
        return []
    first_p = int(np.clip(round(float(period_samples[0])), 32, 267))
    first_end = min(n, first_p)
    current = int(np.argmax(y_seg[:first_end]))
    marks = [current]

    while True:
        p = int(np.clip(round(float(period_samples[min(current, n - 1)])), 32, 267))
        expected = current + p
        if expected >= n:
            break
        search_min = max(current + max(16, int(round(0.72 * p))), current + 1)
        search_max = min(n, current + int(round(1.28 * p)) + 1)
        if search_min >= search_max:
            current = expected
            marks.append(current)
            continue
        window = y_seg[search_min:search_max]
        offsets = np.arange(search_min, search_max, dtype=np.float64)
        proximity = 1.0 - 0.15 * np.abs(offsets - expected) / max(1.0, 0.28 * p)
        peak_scale = max(float(np.max(np.abs(window))), 1e-6)
        score = (window / peak_scale) + 0.25 * proximity
        best = search_min + int(np.argmax(score))
        marks.append(best)
        current = best

    return marks


def _td_psola_segment(
    y_seg: np.ndarray,
    f0_src_sample: np.ndarray,
    f0_tgt_sample: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a voiced segment with continuous F0 contour via TD-PSOLA."""
    n = len(y_seg)
    period_src = np.clip(sr / np.clip(f0_src_sample, F0_MIN_HZ, F0_MAX_HZ), 32.0, 267.0)
    period_tgt = np.clip(sr / np.clip(f0_tgt_sample, F0_MIN_HZ, F0_MAX_HZ), 32.0, 267.0)
    marks = _find_pitch_marks(y_seg, period_src)
    if len(marks) < 4:
        return y_seg.copy()

    marks_arr = np.array(marks, dtype=np.float64)
    synth_out = np.zeros(n, dtype=np.float64)
    win_sum = np.zeros(n, dtype=np.float64)

    t_syn = float(marks[0])
    while t_syn < n - 16:
        idx_syn = int(np.clip(round(t_syn), 0, n - 1))
        p_syn = float(period_tgt[idx_syn])
        p_ana = float(period_src[idx_syn])
        # Find nearest analysis mark
        nearest_idx = int(np.argmin(np.abs(marks_arr - t_syn)))
        ana_center = marks[nearest_idx]
        # Half-window spans the larger of analysis/synthesis pitch period for smooth COLA
        half_len = int(np.clip(round(max(p_syn, p_ana)), 32, 267))

        ana_start = ana_center - half_len
        ana_end = ana_center + half_len + 1
        syn_start = idx_syn - half_len
        syn_end = idx_syn + half_len + 1

        left_trim = max(0, -ana_start, -syn_start)
        right_trim = max(0, ana_end - n, syn_end - n)
        full_len = 2 * half_len + 1
        if left_trim + right_trim < full_len:
            window = np.hanning(full_len)[left_trim : full_len - right_trim]
            grain = y_seg[ana_start + left_trim : ana_end - right_trim]
            synth_out[syn_start + left_trim : syn_end - right_trim] += grain * window
            win_sum[syn_start + left_trim : syn_end - right_trim] += window

        t_syn += p_syn

    valid = win_sum > 0.15
    result = y_seg.copy()
    result[valid] = synth_out[valid] / np.maximum(win_sum[valid], 0.35)

    # Preserve segment RMS envelope so pitch shifts do not alter perceived loudness
    src_rms = float(np.sqrt(np.mean(y_seg * y_seg)))
    out_rms = float(np.sqrt(np.mean(result * result)))
    if out_rms > 1e-5 and src_rms > 1e-5:
        result *= src_rms / out_rms

    # Smooth 15ms crossfade at segment boundaries
    fade_len = min(240, n // 4)
    if fade_len > 8:
        fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len) / fade_len))
        fade_out = 1.0 - fade_in
        result[:fade_len] = y_seg[:fade_len] * fade_out + result[:fade_len] * fade_in
        result[-fade_len:] = (
            result[-fade_len:] * fade_out + y_seg[-fade_len:] * fade_in
        )

    return np.clip(result, -0.98, 0.98).astype(np.float32)


def resynthesize_continuous_f0(
    y: np.ndarray,
    source_f0: list[PitchFrame],
    target_f0: list[float | None],
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Modify only active target voiced regions via TD-PSOLA; keep all other samples intact."""
    out = y.astype(np.float32, copy=True)
    n_samples = len(out)
    n_frames = len(source_f0)

    active = np.zeros(n_frames, dtype=bool)
    for i, (src, tgt) in enumerate(zip(source_f0, target_f0)):
        if src.voiced and src.f0_hz is not None and tgt is not None:
            if abs(12.0 * math.log2(tgt / src.f0_hz)) > 0.02:
                active[i] = True

    if not np.any(active):
        return out

    # Group contiguous active frame intervals, merging 1-2 frame gaps inside the same voiced run
    spans: list[tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if not active[i]:
            i += 1
            continue
        start_f = i
        end_f = i
        while end_f + 1 < n_frames and active[end_f + 1]:
            end_f += 1
        # Pad by 1 frame on each side if voiced (where delta_st == 0) for seamless transition
        if start_f > 0 and source_f0[start_f - 1].voiced and target_f0[start_f - 1] is not None:
            start_f -= 1
        if end_f + 1 < n_frames and source_f0[end_f + 1].voiced and target_f0[end_f + 1] is not None:
            end_f += 1
        if spans and start_f <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end_f))
        else:
            spans.append((start_f, end_f))
        i = end_f + 1

    for start_f, end_f in spans:
        s_start = max(0, int(round(source_f0[start_f].time * sr)))
        s_end = min(n_samples, int(round(source_f0[end_f].time * sr)) + HOP_LENGTH)
        if s_end - s_start < 640:
            continue
        frame_indices = [
            idx
            for idx in range(start_f, end_f + 1)
            if source_f0[idx].voiced
            and source_f0[idx].f0_hz is not None
            and target_f0[idx] is not None
        ]
        if len(frame_indices) < 4:
            continue
        f_times = np.array([source_f0[idx].time * sr for idx in frame_indices], dtype=np.float64)
        f_src = np.array([float(source_f0[idx].f0_hz) for idx in frame_indices], dtype=np.float64)
        f_tgt = np.array([float(target_f0[idx]) for idx in frame_indices], dtype=np.float64)
        sample_grid = np.arange(s_start, s_end, dtype=np.float64)
        f0_src_sample = np.interp(sample_grid, f_times, f_src)
        f0_tgt_sample = np.interp(sample_grid, f_times, f_tgt)
        out[s_start:s_end] = _td_psola_segment(
            out[s_start:s_end], f0_src_sample, f0_tgt_sample, sr=sr
        )

    return out


def shift_voiced_speech(data: bytes, semitones: int) -> np.ndarray:
    """Manual pitch change without phase-vocoder processing of consonants/pauses.

    Only stable, sufficiently confident voiced runs are resynthesized. This is
    deliberately stricter than F0 diagnostics: detecting a possible pitch does
    not mean it is reliable enough to synthesize natural speech from it.
    """
    y = read_wav(data)
    frames = source_pitch(data)
    target: list[float | None] = [None] * len(frames)
    ratio = 2.0 ** (semitones / 12.0)
    eligible = [
        f.voiced and f.f0_hz is not None
        and F0_MIN_HZ <= f.f0_hz * ratio <= F0_MAX_HZ
        for f in frames
    ]
    start = 0
    while start < len(frames):
        if not eligible[start]:
            start += 1
            continue
        end = start + 1
        while end < len(frames) and eligible[end]:
            end += 1
        # Avoid repeatedly chopping very short/uncertain voiced fragments.
        if end - start >= 8:
            for i in range(start, end):
                target[i] = float(frames[i].f0_hz) * ratio
        start = end
    if not any(value is not None for value in target):
        raise VoiceError("안정적인 말소리 음정을 찾지 못해 변환하지 않았어요. 원본을 듣거나 다시 녹음해 주세요.")
    output = resynthesize_continuous_f0(y, frames, target)
    measured = source_pitch(_pcm_to_wav_bytes(output))
    intended = [i for i, value in enumerate(target) if value is not None]
    matched = [i for i in intended if i < len(measured) and measured[i].voiced
               and measured[i].f0_hz is not None]
    if len(matched) < max(10, math.ceil(len(intended) * 0.75)):
        raise VoiceError("변환 후 음정이 불안정해 결과를 제공하지 않았어요. 원본은 그대로 유지돼요.")
    errors = [abs(12.0 * math.log2(float(measured[i].f0_hz) / float(frames[i].f0_hz))
                  - semitones) for i in matched]
    if float(np.median(errors)) > 0.9:
        raise VoiceError("요청한 음정으로 안정적으로 변환하지 못했어요. 원본은 그대로 유지돼요.")
    return output


def _build_sentence_diagnostics(
    *,
    alignment: AlignmentAnalysis,
    source_f0: list[PitchFrame],
    raw_voiced_mask: list[bool] | None,
    plans: list[WordProsodyPlan] | None,
    outcomes: dict[int, tuple[str, str, str]] | None,
    denominator_count: int,
    passed_count: int,
    required_count: int,
    excluded_short_count: int,
    decision_code: str,
    decision_summary: str,
    output_duration_seconds: float | None = None,
    word_output_bounds: dict[str, tuple[float, float]] | None = None,
    pauses_shortened: int = 0,
    total_pause_removed_ms: int = 0,
    tempo_rates: dict[str, tuple[float, bool]] | None = None,
    original_planned_actions: dict[int, str] | None = None,
    alignment_gate_code: str | None = None,
) -> ProsodySentenceDiagnostics:
    out_dur = (
        output_duration_seconds
        if output_duration_seconds is not None
        else alignment.duration_seconds
    )
    word_diags: list[WordDiagnostic] = []
    if alignment.words:
        for idx, word in enumerate(alignment.words):
            diag_src = (
                alignment.diagnostic_words[idx]
                if alignment.diagnostic_words and idx < len(alignment.diagnostic_words)
                else None
            )
            f0_start = word.start if word.start is not None else (diag_src.start if diag_src else None)
            f0_end = word.end if word.end is not None else (diag_src.end if diag_src else None)
            has_span = f0_start is not None and f0_end is not None and f0_end > f0_start
            bd = (
                _compute_word_f0_breakdown(f0_start, f0_end, source_f0, raw_voiced_mask)
                if has_span
                else None
            )
            if word.raw_confidence is not None:
                raw_conf: float | None = float(word.raw_confidence)
            elif diag_src is not None and diag_src.raw_confidence is not None:
                raw_conf = float(diag_src.raw_confidence)
            elif word.status == "aligned":
                raw_conf = float(word.confidence)
            else:
                raw_conf = None
            local_sim = (
                float(word.local_similarity)
                if word.local_similarity is not None
                else (float(diag_src.local_similarity) if diag_src and diag_src.local_similarity is not None else None)
            )
            phon_local_sim = (
                float(word.phonetic_local_similarity)
                if word.phonetic_local_similarity is not None
                else (
                    float(diag_src.phonetic_local_similarity)
                    if diag_src and diag_src.phonetic_local_similarity is not None
                    else None
                )
            )
            raw_start = diag_src.raw_start if diag_src else None
            raw_end = diag_src.raw_end if diag_src else None
            raw_dur_ms = (
                round((raw_end - raw_start) * 1000)
                if raw_start is not None and raw_end is not None and raw_end > raw_start
                else None
            )
            boundary_note = diag_src.boundary_note if diag_src else None
            dur_ms = (
                round((word.end - word.start) * 1000)
                if word.start is not None and word.end is not None
                else None
            )
            out_bounds = word_output_bounds.get(word.id) if word_output_bounds else None
            out_start = out_bounds[0] if out_bounds else word.start
            out_end = out_bounds[1] if out_bounds else word.end
            out_dur_ms = (
                round((out_end - out_start) * 1000)
                if out_start is not None and out_end is not None
                else None
            )
            plan = plans[idx] if plans and idx < len(plans) else None
            planned_action = (
                original_planned_actions[idx]
                if original_planned_actions and idx in original_planned_actions
                else (plan.action if plan else "keep")
            )
            valid_f0 = bd["valid_f0_frames"] if bd is not None else 0
            pitch_analyzable = has_span and word.status == "aligned" and valid_f0 >= 3
            pitch_adjustable = has_span and _is_guarded_pitch_adjustable(idx, alignment, source_f0)
            is_short_exempt = has_span and _is_alignment_short_f0_exempt(idx, alignment, source_f0)
            t_rate, t_applied = (
                tempo_rates.get(word.id, (1.0, False)) if tempo_rates else (1.0, False)
            )
            anchored_bounds = validated_anchored_word_bounds(idx, alignment)
            tempo_adj = bool(
                t_applied
                or (
                    anchored_bounds is not None
                    and word.status == "aligned"
                    and word.confidence >= 0.72
                    and (
                        round(max(0.0, anchored_bounds[1] - anchored_bounds[0]) * 1000) >= 350
                        and valid_f0 >= 12
                        or round(max(0.0, anchored_bounds[1] - anchored_bounds[0]) * 1000) >= 180
                    )
                )
            )

            if outcomes and idx in outcomes:
                outcome, reason_code, reason_detail = outcomes[idx]
                if outcome == "reverted_verification_failed" and t_applied:
                    reason_detail = _format_pitch_reverted_with_tempo_detail(
                        reason_detail, t_rate, max_len=250
                    )
            elif t_applied and (plan is None or not plan.applied):
                outcome = "adjusted"
                reason_code = "tempo_adjusted"
                reason_detail = f"말 빠르기 조절({t_rate:.2f}x)을 적용했습니다."
            elif word.status != "aligned" or word.start is None or word.end is None:
                outcome = "kept_uncertain"
                reason_code = word.diagnostic_code or (
                    diag_src.diagnostic_code if diag_src else "align_uncertain"
                )
                reason_detail = word.diagnostic_note or (
                    diag_src.diagnostic_note
                    if diag_src
                    else "발음 위치를 확정하지 못해 원본을 유지합니다."
                )
            elif word.confidence < 0.65:
                outcome = "kept_uncertain"
                reason_code = word.diagnostic_code or "align_low_confidence"
                reason_detail = word.diagnostic_note or (
                    f"정렬 음향 점수({word.confidence:.2f})가 기준(0.65) 미만이라 원본을 유지합니다."
                )
            elif _is_raw_boundary_missing_or_invalid(idx, alignment):
                outcome = "kept_uncertain"
                reason_code = "raw_boundary_missing_guard"
                reason_detail = (
                    "인접 미확인 어절 보호를 위한 원시 경계(raw_start/raw_end) 정보가 없거나 유효하지 않아 원본을 유지합니다."
                )
            elif is_short_exempt:
                outcome = "kept_uncertain"
                reason_code = "kept_short_unadjustable_f0"
                reason_detail = (
                    "짧은 어절이라 발음 위치는 확인됐지만 억양 곡선 조정 대상에서 제외하고 원본을 유지합니다."
                )
            elif not pitch_adjustable:
                outcome = "kept_uncertain"
                raw_pitch_adj = has_span and _is_pitch_adjustable(word, source_f0)
                if raw_pitch_adj:
                    guarded_idx = _guarded_word_frame_indices(idx, alignment, source_f0)
                    reason_code = "f0_insufficient_after_guard"
                    reason_detail = (
                        "인접 미확인 어절 40ms 보호 구간 제외 후 유효 F0가 부족해"
                        f"(보호 후 {len(guarded_idx)}프레임 · 전체 {valid_f0}프레임) 원본을 유지합니다."
                    )
                elif has_span and valid_f0 >= 5:
                    reason_code = "f0_insufficient_span"
                    reason_detail = (
                        f"발음 위치는 확인됐으나 유효 F0 시간 폭이 부족해(유효 {valid_f0}프레임 · 40ms 미만) 원본을 유지합니다."
                    )
                else:
                    reason_code = "f0_insufficient_frames"
                    reason_detail = (
                        f"발음 위치는 확인됐으나 유효 F0 프레임이 부족해({valid_f0}/5프레임 미만 · "
                        f"작음 {bd['excluded_low_energy']} · 무성 {bd['excluded_unvoiced']} · "
                        f"저신뢰 {bd['excluded_low_confidence']} · 급변 {bd['excluded_jump']}) 원본을 유지합니다."
                        if bd is not None
                        else "어절 경계가 확정되지 않아 유효 F0를 산출할 수 없어 원본을 유지합니다."
                    )
            elif plan is not None and plan.applied:
                outcome = "adjusted"
                reason_code = f"prosody_{plan.action}"
                reason_detail = (
                    _append_tempo_detail(plan.reason, t_rate, max_len=250)
                    if t_applied
                    else plan.reason[:250]
                )
            elif plan is not None and plan.action != "keep":
                outcome = "kept_natural"
                reason_code = f"prosody_{plan.action}"
                reason_detail = plan.reason[:250]
            else:
                outcome = "kept_natural"
                reason_code = "prosody_kept_natural"
                reason_detail = (
                    plan.reason[:250] if plan else "원본 억양이 자연스러워 유지했습니다."
                )

            word_diags.append(
                WordDiagnostic(
                    word_id=word.id,
                    text=word.text,
                    alignment_status=word.status,
                    alignment_confidence=raw_conf,
                    local_similarity=local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    start=word.start,
                    end=word.end,
                    duration_ms=dur_ms,
                    raw_start=raw_start,
                    raw_end=raw_end,
                    raw_duration_ms=raw_dur_ms,
                    boundary_note=boundary_note,
                    output_start=out_start,
                    output_end=out_end,
                    output_duration_ms=out_dur_ms,
                    f0_measured=has_span,
                    total_f0_frames=bd["total_f0_frames"] if bd is not None else None,
                    voiced_frames=bd["voiced_frames"] if bd is not None else None,
                    valid_f0_frames=bd["valid_f0_frames"] if bd is not None else None,
                    excluded_low_energy=bd["excluded_low_energy"] if bd is not None else None,
                    excluded_unvoiced=bd["excluded_unvoiced"] if bd is not None else None,
                    excluded_low_confidence=bd["excluded_low_confidence"] if bd is not None else None,
                    excluded_jump=bd["excluded_jump"] if bd is not None else None,
                    pitch_analyzable=pitch_analyzable,
                    pitch_adjustable=pitch_adjustable,
                    tempo_adjustable=tempo_adj,
                    planned_action=planned_action,  # type: ignore[arg-type]
                    outcome=outcome,  # type: ignore[arg-type]
                    reason_code=reason_code[:64],
                    reason_detail=reason_detail[:250],
                    tempo_rate=t_rate,
                    tempo_applied=t_applied,
                )
            )
        total_words = len(alignment.words)
        aligned_words = sum(1 for w in alignment.words if w.status == "aligned")
    elif alignment.diagnostic_words:
        diag_list = alignment.diagnostic_words
        for dw_idx, dw in enumerate(diag_list):
            has_span = dw.start is not None and dw.end is not None and dw.end > dw.start
            bd = (
                _compute_word_f0_breakdown(dw.start, dw.end, source_f0, raw_voiced_mask)
                if has_span
                else None
            )
            dur_ms = (
                round((dw.end - dw.start) * 1000)
                if dw.start is not None and dw.end is not None
                else None
            )
            raw_dur_ms = (
                round((dw.raw_end - dw.raw_start) * 1000)
                if dw.raw_start is not None and dw.raw_end is not None and dw.raw_end > dw.raw_start
                else None
            )
            valid_f0 = bd["valid_f0_frames"] if bd is not None else 0
            pitch_analyzable = bool(has_span and dw.status == "aligned" and valid_f0 >= 3)
            if has_span and dw.start is not None and dw.end is not None:
                left_unc = dw_idx > 0 and diag_list[dw_idx - 1].status != "aligned"
                right_unc = dw_idx + 1 < len(diag_list) and diag_list[dw_idx + 1].status != "aligned"
                g_start, g_end = _effective_guarded_bounds(
                    dw.start,
                    dw.end,
                    dw.raw_start,
                    dw.raw_end,
                    left_unc,
                    right_unc,
                    duration=alignment.duration_seconds,
                )
                voiced_span_idx = (
                    [
                        i
                        for i in _span_frame_indices(g_start, g_end, source_f0)
                        if source_f0[i].voiced and source_f0[i].f0_hz is not None
                    ]
                    if g_end > g_start
                    else []
                )
            else:
                voiced_span_idx = []
            pitch_adjustable = bool(
                has_span
                and dw.status == "aligned"
                and (dw.raw_confidence if dw.raw_confidence is not None else 0.0) >= 0.65
                and len(voiced_span_idx) >= 5
                and (source_f0[voiced_span_idx[-1]].time - source_f0[voiced_span_idx[0]].time) >= 0.04
            )
            if dw.status == "aligned":
                dw_reason_code = "sentence_alignment_uncertain"
                dw_reason_detail = "이 어절의 발음 위치는 확인됐으나 문장 전체 정렬 기준 미달로 원본을 유지했습니다."
            else:
                dw_reason_code = dw.diagnostic_code[:64]
                dw_reason_detail = dw.diagnostic_note[:250]
            word_diags.append(
                WordDiagnostic(
                    word_id=dw.word_id,
                    text=dw.text,
                    alignment_status=dw.status,
                    alignment_confidence=(
                        float(dw.raw_confidence) if dw.raw_confidence is not None else None
                    ),
                    local_similarity=dw.local_similarity,
                    phonetic_local_similarity=dw.phonetic_local_similarity,
                    start=dw.start,
                    end=dw.end,
                    duration_ms=dur_ms,
                    raw_start=dw.raw_start,
                    raw_end=dw.raw_end,
                    raw_duration_ms=raw_dur_ms,
                    boundary_note=dw.boundary_note,
                    output_start=dw.start,
                    output_end=dw.end,
                    output_duration_ms=dur_ms,
                    f0_measured=has_span,
                    total_f0_frames=bd["total_f0_frames"] if bd is not None else None,
                    voiced_frames=bd["voiced_frames"] if bd is not None else None,
                    valid_f0_frames=bd["valid_f0_frames"] if bd is not None else None,
                    excluded_low_energy=bd["excluded_low_energy"] if bd is not None else None,
                    excluded_unvoiced=bd["excluded_unvoiced"] if bd is not None else None,
                    excluded_low_confidence=bd["excluded_low_confidence"] if bd is not None else None,
                    excluded_jump=bd["excluded_jump"] if bd is not None else None,
                    pitch_analyzable=pitch_analyzable,
                    pitch_adjustable=pitch_adjustable,
                    tempo_adjustable=False,
                    planned_action="keep",
                    outcome="kept_uncertain",
                    reason_code=dw_reason_code,
                    reason_detail=dw_reason_detail,
                )
            )
        total_words = len(word_diags)
        aligned_words = sum(1 for w in word_diags if w.alignment_status == "aligned")
    else:
        tokens = alignment.transcript.split()
        fallback_code = decision_code or f"alignment_{alignment.status}"
        for idx, tok in enumerate(tokens):
            word_diags.append(
                WordDiagnostic(
                    word_id=f"w{idx}",
                    text=tok,
                    alignment_status="uncertain",
                    alignment_confidence=None,
                    f0_measured=False,
                    pitch_analyzable=False,
                    pitch_adjustable=False,
                    tempo_adjustable=False,
                    planned_action="keep",
                    outcome="kept_uncertain",
                    reason_code=fallback_code[:64],
                    reason_detail=alignment.reason[:250],
                )
            )
        total_words = len(tokens)
        aligned_words = 0

    raw_guarded_count = sum(1 for w in word_diags if w.reason_code == "raw_boundary_missing_guard")
    raw_guard_note = _raw_boundary_guard_notice(raw_guarded_count)
    final_summary = _append_raw_boundary_guard_notice(decision_summary, raw_guard_note, 300)
    return ProsodySentenceDiagnostics(
        total_word_count=total_words,
        aligned_word_count=aligned_words,
        f0_analyzable_word_count=sum(1 for w in word_diags if w.pitch_analyzable),
        pitch_adjustable_word_count=sum(1 for w in word_diags if w.pitch_adjustable),
        applied_word_count=sum(1 for w in word_diags if w.outcome == "adjusted" or w.tempo_applied),
        reverted_word_count=sum(1 for w in word_diags if w.outcome == "reverted_verification_failed"),
        denominator_word_count=denominator_count,
        passed_word_count=passed_count,
        required_word_count=required_count,
        excluded_short_word_count=excluded_short_count,
        source_duration_seconds=alignment.duration_seconds,
        output_duration_seconds=out_dur,
        pauses_shortened=pauses_shortened,
        total_pause_removed_ms=total_pause_removed_ms,
        tempo_adjusted_words=sum(1 for w in word_diags if w.tempo_applied),
        alignment_global_similarity=(
            alignment.global_diagnostics.raw_similarity
            if alignment.global_diagnostics is not None
            else alignment.global_similarity
        ),
        alignment_phonetic_similarity=(
            alignment.global_diagnostics.phonetic_similarity
            if alignment.global_diagnostics is not None
            else None
        ),
        alignment_gate_code=alignment_gate_code[:64] if alignment_gate_code else None,
        raw_boundary_guarded_word_count=raw_guarded_count,
        raw_boundary_guard_note=raw_guard_note[:200] if raw_guard_note else None,
        decision_code=decision_code[:64],
        decision_summary=final_summary,
        words=word_diags,
    )


def _run_pitch_synthesis_and_verify(
    y: np.ndarray,
    alignment: AlignmentAnalysis,
    source_f0: list[PitchFrame],
    initial_plans: list[WordProsodyPlan],
) -> tuple[
    bool,
    np.ndarray | None,
    list[float | None] | None,
    list[PitchFrame] | None,
    list[WordProsodyPlan] | None,
    str,
    str,
    dict[int, tuple[str, str, str]],
]:
    """Run continuous F0 resynthesis and per-word verification with single-retry partial rollback."""
    current_plans = [p.model_copy() for p in initial_plans]
    reverted_outcomes: dict[int, tuple[str, str, str]] = {}
    guarded_bounds = _alignment_guarded_bounds(alignment)

    for attempt in range(2):
        if all(p.action == "keep" for p in current_plans):
            return (
                False,
                None,
                None,
                None,
                None,
                "no_applied_words",
                "적용 가능한 억양 조정 어절이 확인되지 않아 원본 음성을 유지했습니다.",
                reverted_outcomes,
            )

        target_f0 = build_target_f0_curve(
            source_f0, alignment.words, current_plans, guarded_bounds=guarded_bounds
        )
        y_out = resynthesize_continuous_f0(y, source_f0, target_f0, sr=SAMPLE_RATE)

        # Synthesis padding must never alter keep words, uncertain segments, unvoiced bins, or pauses.
        allowed = np.zeros(len(y), dtype=bool)
        for idx, (word, plan) in enumerate(zip(alignment.words, current_plans)):
            if (
                plan.action == "keep"
                or word.status != "aligned"
                or word.start is None
                or word.end is None
            ):
                continue
            g_start, g_end = guarded_bounds.get(word.id, (word.start, word.end))
            word_start = int(math.ceil(g_start * SAMPLE_RATE))
            word_end = int(math.ceil(g_end * SAMPLE_RATE))
            if word_start >= word_end:
                continue
            for index in _guarded_word_frame_indices(idx, alignment, source_f0):
                frame_start = int(round(source_f0[index].time * SAMPLE_RATE))
                a = max(word_start, frame_start)
                b = min(word_end, frame_start + HOP_LENGTH, len(y))
                if a < b:
                    allowed[a:b] = True

        if len(y_out) == len(y):
            y_out[~allowed] = y[~allowed]
            edges = np.flatnonzero(np.diff(allowed, prepend=False, append=False))
            for start, end in zip(edges[::2], edges[1::2]):
                size = min(240, (end - start) // 2)
                if not size:
                    y_out[start:end] = y[start:end]
                    continue
                fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, size)))
                for region, weights in (
                    (slice(start, start + size), fade),
                    (slice(end - size, end), fade[::-1]),
                ):
                    y_out[region] = y[region] + weights * (y_out[region] - y[region])

        if (
            len(y_out) != len(y)
            or not np.all(np.isfinite(y_out))
            or float(np.max(np.abs(y_out))) > 0.999
        ):
            return (
                False,
                None,
                None,
                None,
                None,
                "resynthesis_safety_failed",
                "재합성 파형 안전성 검사를 통과하지 못해 원본 음성을 그대로 유지했습니다.",
                reverted_outcomes,
            )

        out_wav = _pcm_to_wav_bytes(y_out)
        try:
            output_f0 = source_pitch(out_wav)
        except VoiceError:
            return (
                False,
                None,
                None,
                None,
                None,
                "output_f0_measurement_failed",
                "합성 후 출력 음정을 안정적으로 측정하지 못해 원본 음성을 유지했습니다.",
                reverted_outcomes,
            )

        verified_plans: list[WordProsodyPlan] = []
        failed_targets: dict[int, tuple[str, str, str]] = {}
        surviving_targets = 0
        keep_drift_reason: tuple[int, str, str] | None = None

        for idx, (word, plan) in enumerate(zip(alignment.words, current_plans)):
            voiced_idx = (
                _guarded_word_frame_indices(idx, alignment, source_f0)
                if plan.action != "keep"
                else _word_frame_indices(word, source_f0)
            )
            if not voiced_idx:
                if plan.action != "keep":
                    msg = f"대상 어절({word.text})의 유성 구간이 부족해 원본을 유지했습니다."
                    failed_targets[idx] = (
                        "reverted_verification_failed",
                        "synth_verify_output_frames",
                        msg,
                    )
                verified_plans.append(
                    plan.model_copy(
                        update={
                            "action": "keep",
                            "target_semitones": 0.0,
                            "target_slope_st_per_sec": 0.0,
                            "applied": False,
                        }
                    )
                )
                continue

            matched = [
                i
                for i in voiced_idx
                if target_f0[i] is not None
                and i < len(output_f0)
                and output_f0[i].voiced
                and output_f0[i].f0_hz is not None
            ]
            if len(matched) < max(5, math.ceil(len(voiced_idx) * 0.75)):
                if plan.action != "keep":
                    msg = (
                        f"대상 어절({word.text})의 출력 유성 음정이 충분히 확인되지 않아"
                        f"({len(matched)}/{len(voiced_idx)}프레임) 원본 음성을 유지했습니다."
                    )
                    failed_targets[idx] = (
                        "reverted_verification_failed",
                        "synth_verify_output_frames",
                        msg,
                    )
                verified_plans.append(
                    plan.model_copy(
                        update={
                            "action": "keep",
                            "target_semitones": 0.0,
                            "target_slope_st_per_sec": 0.0,
                            "applied": False,
                        }
                    )
                )
                continue

            src_vals = np.array([float(source_f0[i].f0_hz) for i in matched])
            tgt_vals = np.array([float(target_f0[i]) for i in matched])
            out_vals = np.array([float(output_f0[i].f0_hz) for i in matched])
            src_mean = float(np.mean(src_vals))
            tgt_mean = float(np.mean(tgt_vals))
            out_mean = float(np.mean(out_vals))
            expected_st = 12.0 * math.log2(tgt_mean / src_mean)
            measured_st = 12.0 * math.log2(out_mean / src_mean)

            if plan.action == "keep":
                if abs(measured_st) > 0.25:
                    keep_drift_reason = (
                        idx,
                        "synth_verify_keep_drifted",
                        f"{word.text}: 유지 어절 실측 변화({measured_st:+.2f}반음) 초과로 원본 복귀.",
                    )
                    break
                verified_plans.append(
                    plan.model_copy(
                        update={
                            "applied": False,
                            "source_mean_hz": src_mean,
                            "target_mean_hz": tgt_mean,
                            "output_mean_hz": out_mean,
                            "measured_semitones": round(measured_st, 3),
                        }
                    )
                )
            else:
                expected_curve = 12.0 * np.log2(tgt_vals / src_vals)
                measured_curve = 12.0 * np.log2(out_vals / src_vals)
                error = measured_curve - expected_curve
                target_std = float(np.std(expected_curve))
                output_std = float(np.std(measured_curve))
                shape_ok = True
                if target_std >= 0.2:
                    shape_ok = (
                        output_std >= target_std * 0.5
                        and float(np.corrcoef(expected_curve, measured_curve)[0, 1]) >= 0.55
                    )
                dir_checks = 0
                dir_matches = 0
                for a in range(len(matched) - 1):
                    b = a + 1
                    while b < len(matched) and matched[b] - matched[a] < 8:
                        b += 1
                    if b == len(matched) or matched[b] - matched[a] > 10:
                        continue
                    expected_change = expected_curve[b] - expected_curve[a]
                    if abs(expected_change) >= 0.35:
                        dir_checks += 1
                        measured_change = measured_curve[b] - measured_curve[a]
                        if expected_change * measured_change > 0:
                            dir_matches += 1
                if dir_checks > 0 and dir_matches < math.ceil(dir_checks * 0.6):
                    shape_ok = False
                rmse = float(np.sqrt(np.mean(error * error)))
                p95 = float(np.percentile(np.abs(error), 95))
                if (
                    expected_st * measured_st <= 0
                    or abs(measured_st) < 0.25
                    or abs(measured_st - expected_st) > 0.85
                    or rmse > 0.55
                    or p95 > 1.0
                    or not shape_ok
                ):
                    msg = (
                        f"출력 음정이 목표 억양 곡선과 충분히 일치하지 않아"
                        f"({word.text}: 목표 {expected_st:+.2f}반음, 실측 {measured_st:+.2f}반음, "
                        f"오차 {rmse:.2f}반음) 원본 음성을 유지했습니다."
                    )
                    failed_targets[idx] = (
                        "reverted_verification_failed",
                        "synth_verify_contour_mismatch",
                        msg,
                    )
                    verified_plans.append(
                        plan.model_copy(
                            update={
                                "action": "keep",
                                "target_semitones": 0.0,
                                "target_slope_st_per_sec": 0.0,
                                "applied": False,
                            }
                        )
                    )
                    continue

                surviving_targets += 1
                verified_plans.append(
                    plan.model_copy(
                        update={
                            "applied": True,
                            "source_mean_hz": src_mean,
                            "target_mean_hz": tgt_mean,
                            "output_mean_hz": out_mean,
                            "measured_semitones": round(measured_st, 3),
                        }
                    )
                )

        if keep_drift_reason is not None:
            k_idx, k_code, k_detail = keep_drift_reason
            reverted_outcomes[k_idx] = (
                "reverted_verification_failed",
                k_code,
                k_detail,
            )
            return (
                False,
                None,
                None,
                None,
                None,
                k_code,
                "유지 대상 어절의 음정이 변형되어 자동 변환을 취소하고 원본을 유지했습니다.",
                reverted_outcomes,
            )

        if failed_targets:
            reverted_outcomes.update(failed_targets)
            if surviving_targets > 0 and attempt == 0:
                for fail_idx in failed_targets:
                    p = current_plans[fail_idx]
                    current_plans[fail_idx] = p.model_copy(
                        update={
                            "action": "keep",
                            "target_semitones": 0.0,
                            "target_slope_st_per_sec": 0.0,
                            "applied": False,
                            "reason": "출력 음정 검증 기준 미달로 해당 어절만 원본을 유지했습니다.",
                        }
                    )
                continue
            last_idx = max(failed_targets)
            _out, last_code, last_msg = failed_targets[last_idx]
            return (
                False,
                None,
                None,
                None,
                None,
                last_code,
                last_msg,
                reverted_outcomes,
            )

        if surviving_targets > 0:
            return (
                True,
                y_out,
                target_f0,
                output_f0,
                verified_plans,
                "ok",
                "",
                reverted_outcomes,
            )

    return (
        False,
        None,
        None,
        None,
        None,
        "no_applied_words",
        "적용 가능한 억양 조정 어절이 확인되지 않아 원본 음성을 유지했습니다.",
        reverted_outcomes,
    )


def _classify_alignment_gate(
    alignment: AlignmentAnalysis,
    aligned_diag_count: int,
    align_decision_code: str,
) -> str:
    """Classify the alignment gate failure consistently with alignment.py's effective similarity."""
    raw_gs = (
        alignment.global_diagnostics.raw_similarity
        if alignment.global_diagnostics is not None
        else alignment.global_similarity
    )
    phon_gs = (
        alignment.global_diagnostics.phonetic_similarity
        if alignment.global_diagnostics is not None
        else None
    )
    effective_gs = (
        max(raw_gs, phon_gs)
        if (raw_gs is not None and phon_gs is not None and raw_gs >= 0.55)
        else raw_gs
    )
    all_mismatch = bool(alignment.diagnostic_words) and all(
        dw.diagnostic_code == "align_transcript_mismatch"
        for dw in alignment.diagnostic_words
    )
    if all_mismatch or (effective_gs is not None and effective_gs < 0.65):
        return "global_similarity_low"
    if alignment.error_code == "alignment_uncertain" and (
        aligned_diag_count > 0 or bool(alignment.diagnostic_words)
    ):
        return "alignment_coverage_low"
    return align_decision_code


def synthesize_and_verify_prosody(
    data: bytes,
    alignment: AlignmentAnalysis,
    source_f0: list[PitchFrame],
    tone: str = "자연스럽게",
    purpose: str = "원래 의도 유지",
    custom_plans: list[WordProsodyPlan] | None = None,
    *,
    raw_voiced_mask: list[bool] | None = None,
    shorten_pauses: bool = False,
    adjust_tempo: bool = False,
) -> ProsodyAnalysis:
    """Execute P3 target curve planning, P4 TD-PSOLA resynthesis, and output F0 verification."""
    y = read_wav(data)
    voiced_count = sum(1 for frame in source_f0 if frame.voiced)
    global_f0_low = voiced_count < 10
    f0_insufficient_detail = (
        "음정을 안정적으로 분석할 유성 구간이 부족합니다. "
        f"유효 {voiced_count}/{len(source_f0)}프레임 · "
        f"입력 작음 {sum(f.issue == 'low_energy' for f in source_f0)} · "
        f"주기성 미검출 {sum(f.issue == 'unvoiced' for f in source_f0)} · "
        f"신뢰도 부족 {sum(f.issue == 'low_confidence' for f in source_f0)} · "
        f"음정 급변 {sum(f.issue == 'jump' for f in source_f0)}."
    )

    if alignment.status not in {"candidate", "partial"} or not alignment.words:
        err_map = {
            "dependency_missing": "alignment_dependency_missing",
            "model_execution_error": "alignment_model_error",
            "model_unavailable": "alignment_unavailable",
            "alignment_uncertain": "alignment_uncertain",
        }
        align_decision_code = err_map.get(alignment.error_code or "", f"alignment_{alignment.status}")
        total_tokens = len(alignment.transcript.split())
        aligned_diag_count = sum(
            1 for dw in (alignment.diagnostic_words or []) if dw.status == "aligned"
        )
        align_required = total_tokens if total_tokens <= 1 else max(1, math.ceil(total_tokens * 0.5))
        gate_code = _classify_alignment_gate(alignment, aligned_diag_count, align_decision_code)
        if global_f0_low:
            hard_align_err = alignment.status in {"unavailable", "failed"} or alignment.error_code in {
                "dependency_missing",
                "model_execution_error",
                "model_unavailable",
            }
            decision_code = align_decision_code if hard_align_err else "alignment_and_f0_insufficient"
            f0_short = f"전체 유효 F0도 부족합니다({voiced_count}/{len(source_f0)}프레임)."
            combined_reason = f"{alignment.reason} {f0_insufficient_detail} 자동 억양 변환을 실행하지 않았습니다."
            if len(combined_reason) > 500:
                combined_reason = f"{alignment.reason[:360]} {f0_short} 자동 억양 변환을 실행하지 않았습니다."[:500]
            decision_summary = (
                combined_reason
                if len(combined_reason) <= 300
                else f"{alignment.reason[:180]} {f0_short} 자동 억양 변환을 실행하지 않았습니다."[:300]
            )
        else:
            decision_code = align_decision_code
            combined_reason = (alignment.reason + " 자동 억양 변환을 실행하지 않았습니다.")[:500]
            decision_summary = combined_reason[:300]
        return ProsodyAnalysis(
            status=alignment.status if alignment.status in ("unavailable", "uncertain", "failed") else "uncertain",
            audio_changed=False,
            alignment=alignment,
            source_f0=source_f0,
            diagnostics=_build_sentence_diagnostics(
                alignment=alignment,
                source_f0=source_f0,
                raw_voiced_mask=raw_voiced_mask,
                plans=None,
                outcomes=None,
                denominator_count=total_tokens,
                passed_count=aligned_diag_count,
                required_count=align_required,
                excluded_short_count=0,
                decision_code=decision_code,
                decision_summary=decision_summary,
                alignment_gate_code=gate_code,
            ),
            reason=combined_reason,
        )

    raw_guarded_count = sum(
        1
        for i, w in enumerate(alignment.words)
        if w.confidence >= 0.65 and _is_raw_boundary_missing_or_invalid(i, alignment)
    )
    raw_guard_note = _raw_boundary_guard_notice(raw_guarded_count)

    if global_f0_low:
        denominator_indices, passed_indices, min_reliable, excluded_short = _sentence_eligibility(
            alignment, source_f0
        )
        base_reason = f"{f0_insufficient_detail} 원본을 유지하고 자동 변환을 실행하지 않았습니다."
        reason = _append_raw_boundary_guard_notice(base_reason, raw_guard_note, 500)
        return ProsodyAnalysis(
            status="uncertain",
            audio_changed=False,
            alignment=alignment,
            source_f0=source_f0,
            diagnostics=_build_sentence_diagnostics(
                alignment=alignment,
                source_f0=source_f0,
                raw_voiced_mask=raw_voiced_mask,
                plans=None,
                outcomes=None,
                denominator_count=len(denominator_indices),
                passed_count=len(passed_indices),
                required_count=min_reliable,
                excluded_short_count=excluded_short,
                decision_code="global_f0_insufficient",
                decision_summary=base_reason,
            ),
            reason=reason,
        )

    plans = (
        [p.model_copy() for p in custom_plans]
        if custom_plans is not None
        else plan_word_prosody(alignment, source_f0, tone=tone, purpose=purpose)
    )
    original_planned_actions = {i: p.action for i, p in enumerate(plans)}
    target_f0 = build_target_f0_curve(
        source_f0, alignment.words, plans, guarded_bounds=_alignment_guarded_bounds(alignment)
    )

    denominator_indices, passed_indices, min_reliable, excluded_short = _sentence_eligibility(
        alignment, source_f0
    )
    n_denom = len(denominator_indices)
    reliable_count = len(passed_indices)

    if all(p.action == "keep" for p in plans):
        partial_baseline_blocked, guarded_frames, required_frames, _low_cov = (
            _partial_baseline_status(alignment, source_f0, reliable_count)
        )
        if n_denom == 0 or reliable_count < min_reliable:
            failed_denom = [i for i in denominator_indices if i not in passed_indices]
            missing_raw_failures = sum(
                1 for i in failed_denom if _is_raw_boundary_missing_or_invalid(i, alignment)
            )
            low_conf_failures = sum(
                1
                for i in failed_denom
                if not _is_raw_boundary_missing_or_invalid(i, alignment)
                and alignment.words[i].confidence < 0.65
            )
            f0_failures = len(failed_denom) - low_conf_failures - missing_raw_failures
            if (
                missing_raw_failures > 0
                and missing_raw_failures >= low_conf_failures
                and missing_raw_failures >= f0_failures
            ):
                decision_code = "raw_boundary_missing_guard"
                reason = (
                    f"인접 미확인 어절 보호를 위한 원시 경계(raw_start/raw_end) 정보가 없거나 유효하지 않아"
                    f"(안전 통과 {reliable_count}/{n_denom}어절, 필요 {min_reliable}어절) 자동 억양을 보류하고 원본을 유지했어요."
                )
            elif low_conf_failures > f0_failures:
                decision_code = "alignment_low_confidence"
                reason = (
                    f"정렬 음향 점수가 기준 미만인 어절이 많아"
                    f"(통과 {reliable_count}/{n_denom}어절, 필요 {min_reliable}어절) 자동 억양을 적용하지 않았어요."
                )
            else:
                decision_code = "f0_insufficient_words"
                reason = (
                    f"발음 위치는 확인했지만 유효 음정(F0) 구간이 부족해"
                    f"(통과 {reliable_count}/{n_denom}어절, 필요 {min_reliable}어절) 자동 억양을 적용하지 않았어요."
                )
            reason_with_guard = _append_raw_boundary_guard_notice(reason, raw_guard_note, 500)
            return ProsodyAnalysis(
                status="uncertain", audio_changed=False, alignment=alignment,
                source_f0=source_f0,
                diagnostics=_build_sentence_diagnostics(
                    alignment=alignment,
                    source_f0=source_f0,
                    raw_voiced_mask=raw_voiced_mask,
                    plans=plans,
                    outcomes=None,
                    denominator_count=n_denom,
                    passed_count=reliable_count,
                    required_count=min_reliable,
                    excluded_short_count=excluded_short,
                    decision_code=decision_code,
                    decision_summary=reason,
                ),
                reason=reason_with_guard,
            )
        if partial_baseline_blocked:
            if guarded_frames < required_frames:
                decision_code = "partial_baseline_f0_insufficient"
                reason = (
                    f"어절별 유효 F0 기준은 통과({reliable_count}/{n_denom}어절)했으나, "
                    f"부분 정렬 문장 기준선 확보에 필요한 보호 구간 유효 F0 프레임이 부족해"
                    f"(실측 {guarded_frames}프레임 / 필요 {required_frames}프레임) 자동 억양을 보류하고 원본을 유지했어요."
                )
            else:
                decision_code = "partial_baseline_words_insufficient"
                reason = (
                    f"확인된 어절은 기준을 통과({reliable_count}/{n_denom}어절)했으나, "
                    f"부분 정렬 문장 기준선 확보에 필요한 최소 유효 어절 수({reliable_count}/2어절 · "
                    f"보호 구간 {guarded_frames}/{required_frames}프레임)가 부족해 자동 억양을 보류하고 원본을 유지했어요."
                )
            reason_with_guard = _append_raw_boundary_guard_notice(reason, raw_guard_note, 500)
            return ProsodyAnalysis(
                status="uncertain", audio_changed=False, alignment=alignment,
                source_f0=source_f0,
                diagnostics=_build_sentence_diagnostics(
                    alignment=alignment,
                    source_f0=source_f0,
                    raw_voiced_mask=raw_voiced_mask,
                    plans=plans,
                    outcomes=None,
                    denominator_count=n_denom,
                    passed_count=reliable_count,
                    required_count=min_reliable,
                    excluded_short_count=excluded_short,
                    decision_code=decision_code,
                    decision_summary=reason,
                ),
                reason=reason_with_guard,
            )
        verified_kept: list[WordProsodyPlan] = []
        for idx, (_word, plan) in enumerate(zip(alignment.words, plans)):
            src_mean, _ = _guarded_word_pitch_stats(idx, alignment, source_f0)
            verified_kept.append(
                plan.model_copy(
                    update={
                        "applied": False,
                        "source_mean_hz": src_mean,
                        "target_mean_hz": src_mean,
                        "output_mean_hz": src_mean,
                        "measured_semitones": 0.0 if src_mean is not None else None,
                    }
                )
            )
        pause_edits = []
        tempo_edits = []
        if shorten_pauses:
            from .time_scale import plan_pause_edits

            pause_edits = plan_pause_edits(y, alignment, source_f0, sr=SAMPLE_RATE)
        if adjust_tempo:
            from .time_scale import plan_tempo_edits

            tempo_edits = plan_tempo_edits(
                y,
                alignment,
                source_f0,
                _FOCUS_KEYWORDS,
                _GREETING_OR_EXCLAMATION_STEMS,
                pause_edits=pause_edits,
                sr=SAMPLE_RATE,
            )
        if not pause_edits and not tempo_edits:
            reason = (
                "일부 구간의 발음 위치를 확인하지 못했으며, 확인된 구간도 조정이 필요하지 않아 원본을 유지했습니다."
                if alignment.status == "partial"
                else "현재 조정 계획에서는 변경할 어절이 없어 원본을 유지했습니다. 자연스러움 판정은 아닙니다."
            )
            reason_with_guard = _append_raw_boundary_guard_notice(reason, raw_guard_note, 500)
            return ProsodyAnalysis(
                status="kept",
                audio_changed=False,
                alignment=alignment,
                source_f0=source_f0,
                target_f0=target_f0,
                output_f0=source_f0,
                word_plans=verified_kept,
                diagnostics=_build_sentence_diagnostics(
                    alignment=alignment,
                    source_f0=source_f0,
                    raw_voiced_mask=raw_voiced_mask,
                    plans=verified_kept,
                    outcomes=None,
                    denominator_count=n_denom,
                    passed_count=reliable_count,
                    required_count=min_reliable,
                    excluded_short_count=excluded_short,
                    decision_code="kept_natural",
                    decision_summary=reason,
                ),
                reason=reason_with_guard,
            )
        pitch_applied = False
        y_base = y
        final_target_f0 = target_f0
        output_f0 = source_f0
        verified_plans = verified_kept
        synth_outcomes: dict[int, tuple[str, str, str]] = {}
    else:
        ok, y_out, final_target_f0, output_f0, verified_plans, fail_code, fail_reason, synth_outcomes = (
            _run_pitch_synthesis_and_verify(y, alignment, source_f0, plans)
        )
        if not ok or y_out is None or final_target_f0 is None or output_f0 is None or verified_plans is None:
            fail_reason_with_guard = _append_raw_boundary_guard_notice(fail_reason, raw_guard_note, 500)
            return ProsodyAnalysis(
                status="uncertain",
                audio_changed=False,
                alignment=alignment,
                source_f0=source_f0,
                diagnostics=_build_sentence_diagnostics(
                    alignment=alignment,
                    source_f0=source_f0,
                    raw_voiced_mask=raw_voiced_mask,
                    plans=plans,
                    outcomes=synth_outcomes,
                    denominator_count=n_denom,
                    passed_count=reliable_count,
                    required_count=min_reliable,
                    excluded_short_count=excluded_short,
                    decision_code=fail_code,
                    decision_summary=fail_reason,
                    original_planned_actions=original_planned_actions,
                ),
                reason=fail_reason_with_guard,
            )
        pitch_applied = True
        y_base = y_out
        pause_edits = []
        tempo_edits = []
        if shorten_pauses:
            from .time_scale import plan_pause_edits

            pause_edits = plan_pause_edits(y_base, alignment, source_f0, sr=SAMPLE_RATE)
        if adjust_tempo:
            from .time_scale import plan_tempo_edits

            tempo_edits = plan_tempo_edits(
                y_base,
                alignment,
                output_f0,
                _FOCUS_KEYWORDS,
                _GREETING_OR_EXCLAMATION_STEMS,
                pause_edits=pause_edits,
                sr=SAMPLE_RATE,
            )

    time_map = None
    word_output_bounds: dict[str, tuple[float, float]] | None = None
    output_duration = alignment.duration_seconds
    pauses_shortened = 0
    total_pause_removed_ms = 0
    surviving_tempo_edits: list = []
    y_final = y_base

    if pause_edits or tempo_edits:
        from .time_scale import apply_time_edits, map_source_to_output

        guarded_bounds = _alignment_guarded_bounds(alignment)
        pre_tsm_f0 = output_f0 if pitch_applied else source_f0
        cur_tempo = list(tempo_edits)
        for _tsm_attempt in range(2):
            if not pause_edits and not cur_tempo:
                break
            y_tsm, candidate_map, candidate_bounds = apply_time_edits(
                y_base, alignment, pre_tsm_f0, pause_edits, cur_tempo, sr=SAMPLE_RATE
            )
            candidate_dur = len(y_tsm) / SAMPLE_RATE
            if not (
                1.0 <= candidate_dur <= 20.0
                and np.all(np.isfinite(y_tsm))
                and float(np.max(np.abs(y_tsm))) <= 0.999
            ):
                break
            try:
                tsm_wav = _pcm_to_wav_bytes(y_tsm)
                tsm_output_f0 = source_pitch(tsm_wav)
            except VoiceError:
                if cur_tempo:
                    cur_tempo = []
                    continue
                break

            failed_te_ids: set[str] = set()
            refreshed_plan_updates: dict[str, dict] = {}
            plan_by_id = {p.word_id: p for p in verified_plans}
            for te in cur_tempo:
                w = alignment.words[te.word_index]
                if w.start is None or w.end is None or te.word_id not in candidate_bounds:
                    failed_te_ids.add(te.word_id)
                    continue
                g_s, g_e = guarded_bounds.get(w.id, (w.start, w.end))
                if g_e <= g_s:
                    failed_te_ids.add(te.word_id)
                    continue
                pre_hz = [
                    float(f.f0_hz)
                    for f in pre_tsm_f0
                    if g_s - 1e-6 <= f.time <= g_e + 1e-6
                    and f.voiced
                    and f.f0_hz is not None
                ]
                out_s = map_source_to_output(g_s, candidate_map)
                out_e = map_source_to_output(g_e, candidate_map)
                post_hz = (
                    [
                        float(f.f0_hz)
                        for f in tsm_output_f0
                        if out_s - 1e-6 <= f.time <= out_e + 1e-6
                        and f.voiced
                        and f.f0_hz is not None
                    ]
                    if out_e > out_s
                    else []
                )
                if len(pre_hz) >= 5:
                    if (
                        len(post_hz) < 3
                        or abs(12.0 * math.log2(float(np.mean(post_hz)) / float(np.mean(pre_hz))))
                        > 0.65
                    ):
                        failed_te_ids.add(te.word_id)
                        continue
                p_obj = plan_by_id.get(te.word_id)
                if p_obj is not None and p_obj.applied and p_obj.source_mean_hz is not None and post_hz:
                    post_mean = float(np.clip(np.mean(post_hz), F0_MIN_HZ, F0_MAX_HZ))
                    post_st = 12.0 * math.log2(post_mean / p_obj.source_mean_hz)
                    expected_st = 12.0 * math.log2((p_obj.target_mean_hz or p_obj.source_mean_hz) / p_obj.source_mean_hz)
                    if expected_st * post_st <= 0 or abs(post_st) < 0.25:
                        failed_te_ids.add(te.word_id)
                        continue
                    refreshed_plan_updates[te.word_id] = {
                        "output_mean_hz": post_mean,
                        "measured_semitones": round(float(np.clip(post_st, -6.0, 6.0)), 3),
                        "reason": _append_tempo_detail(p_obj.reason, te.rate, max_len=200),
                    }
                elif p_obj is not None and p_obj.applied:
                    refreshed_plan_updates[te.word_id] = {
                        "reason": _append_tempo_detail(p_obj.reason, te.rate, max_len=200),
                    }
                elif p_obj is not None and not p_obj.applied:
                    update_fields: dict[str, object] = {}
                    if p_obj.source_mean_hz is not None and len(post_hz) >= 3:
                        post_mean = float(np.clip(np.mean(post_hz), F0_MIN_HZ, F0_MAX_HZ))
                        post_st = 12.0 * math.log2(post_mean / p_obj.source_mean_hz)
                        update_fields["output_mean_hz"] = post_mean
                        update_fields["measured_semitones"] = round(
                            float(np.clip(post_st, -6.0, 6.0)), 3
                        )
                    if (
                        te.word_index in synth_outcomes
                        and synth_outcomes[te.word_index][0] == "reverted_verification_failed"
                    ):
                        update_fields["reason"] = (
                            f"출력 음정 검증 기준 미달로 억양은 원본으로 복귀하고 말 빠르기 조절({te.rate:.2f}x)만 적용했습니다."
                        )
                    else:
                        update_fields["reason"] = (
                            f"억양은 원본을 유지하고 말 빠르기 조절({te.rate:.2f}x)만 적용했습니다."
                        )
                    refreshed_plan_updates[te.word_id] = update_fields

            if failed_te_ids:
                cur_tempo = [te for te in cur_tempo if te.word_id not in failed_te_ids]
                continue

            for w in alignment.words:
                if (
                    w.status == "aligned"
                    and w.start is not None
                    and w.end is not None
                    and w.id in candidate_bounds
                    and w.id not in refreshed_plan_updates
                ):
                    p_obj = plan_by_id.get(w.id)
                    if p_obj is not None and p_obj.applied and p_obj.source_mean_hz is not None:
                        g_s, g_e = guarded_bounds.get(w.id, (w.start, w.end))
                        if g_e <= g_s:
                            continue
                        out_s = map_source_to_output(g_s, candidate_map)
                        out_e = map_source_to_output(g_e, candidate_map)
                        post_hz = (
                            [
                                float(f.f0_hz)
                                for f in tsm_output_f0
                                if out_s - 1e-6 <= f.time <= out_e + 1e-6
                                and f.voiced
                                and f.f0_hz is not None
                            ]
                            if out_e > out_s
                            else []
                        )
                        if len(post_hz) >= 3:
                            post_mean = float(np.clip(np.mean(post_hz), F0_MIN_HZ, F0_MAX_HZ))
                            post_st = 12.0 * math.log2(post_mean / p_obj.source_mean_hz)
                            refreshed_plan_updates[w.id] = {
                                "output_mean_hz": post_mean,
                                "measured_semitones": round(float(np.clip(post_st, -6.0, 6.0)), 3),
                            }

            y_final = y_tsm
            output_f0 = tsm_output_f0
            output_duration = candidate_dur
            time_map = candidate_map
            word_output_bounds = candidate_bounds
            pauses_shortened = len(pause_edits)
            total_pause_removed_ms = sum(
                round(pe.removed_samples * 1000 / SAMPLE_RATE) for pe in pause_edits
            )
            surviving_tempo_edits = cur_tempo
            verified_plans = [
                p.model_copy(
                    update={
                        "output_start": candidate_bounds[p.word_id][0],
                        "output_end": candidate_bounds[p.word_id][1],
                        **refreshed_plan_updates.get(p.word_id, {}),
                    }
                )
                if p.word_id in candidate_bounds
                else p
                for p in verified_plans
            ]
            break

    tempo_rates_map = {te.word_id: (te.rate, True) for te in surviving_tempo_edits}

    if not pitch_applied and pauses_shortened == 0 and not surviving_tempo_edits:
        reason = "적용 가능한 억양·시간 조정 구간이 확인되지 않아 원본을 유지했습니다."
        reason_with_guard = _append_raw_boundary_guard_notice(reason, raw_guard_note, 500)
        return ProsodyAnalysis(
            status="kept",
            audio_changed=False,
            alignment=alignment,
            source_f0=source_f0,
            target_f0=final_target_f0,
            output_f0=source_f0,
            word_plans=verified_plans,
            diagnostics=_build_sentence_diagnostics(
                alignment=alignment,
                source_f0=source_f0,
                raw_voiced_mask=raw_voiced_mask,
                plans=verified_plans,
                outcomes=synth_outcomes,
                denominator_count=n_denom,
                passed_count=reliable_count,
                required_count=min_reliable,
                excluded_short_count=excluded_short,
                decision_code="kept_natural",
                decision_summary=reason,
                original_planned_actions=original_planned_actions,
            ),
            reason=reason_with_guard,
        )

    out_wav = _pcm_to_wav_bytes(y_final)
    resynth_method = (
        "td-psola-tsm-v1"
        if (surviving_tempo_edits or (pitch_applied and time_map is not None))
        else ("pause-trim-v1" if pauses_shortened > 0 else "td-psola-continuous-v1")
    )
    surviving_tempo_indices = {te.word_index for te in surviving_tempo_edits}
    reverted_indices = {
        i for i, v in synth_outcomes.items() if v[0] == "reverted_verification_failed"
    }
    adjusted_words_list = [p.text for p in verified_plans if p.applied]
    tempo_only_words_list = [
        alignment.words[te.word_index].text
        for te in surviving_tempo_edits
        if te.word_index not in reverted_indices
    ]
    reverted_only_words_list = [
        alignment.words[i].text
        for i in sorted(reverted_indices)
        if i not in surviving_tempo_indices
    ]
    reverted_with_tempo_words_list = [
        alignment.words[i].text
        for i in sorted(reverted_indices)
        if i in surviving_tempo_indices
    ]

    if alignment.status == "partial":
        has_uncertain_english = any(
            w.status == "uncertain" and any("A" <= c <= "Z" or "a" <= c <= "z" for c in w.text)
            for w in alignment.words
        )
        partial_reason = _compose_outcome_summary(
            is_partial=True,
            has_uncertain_english=has_uncertain_english,
            adjusted_words_list=adjusted_words_list,
            pauses_shortened=pauses_shortened,
            total_pause_removed_ms=total_pause_removed_ms,
            tempo_words_list=tempo_only_words_list,
            reverted_words_list=reverted_only_words_list,
            reverted_with_tempo_words_list=reverted_with_tempo_words_list,
            raw_guard_note=raw_guard_note,
            max_len=500,
        )
        partial_summary = _compose_outcome_summary(
            is_partial=True,
            has_uncertain_english=has_uncertain_english,
            adjusted_words_list=adjusted_words_list,
            pauses_shortened=pauses_shortened,
            total_pause_removed_ms=total_pause_removed_ms,
            tempo_words_list=tempo_only_words_list,
            reverted_words_list=reverted_only_words_list,
            reverted_with_tempo_words_list=reverted_with_tempo_words_list,
            raw_guard_note=raw_guard_note,
            max_len=300,
        )
        return ProsodyAnalysis(
            status="partial",
            audio_changed=True,
            alignment=alignment,
            source_f0=source_f0,
            target_f0=final_target_f0,
            output_f0=output_f0,
            word_plans=verified_plans,
            wav_base64=base64.b64encode(out_wav).decode(),
            resynthesis_method=resynth_method,
            output_duration_seconds=output_duration if time_map is not None else None,
            time_map=time_map,
            diagnostics=_build_sentence_diagnostics(
                alignment=alignment,
                source_f0=source_f0,
                raw_voiced_mask=raw_voiced_mask,
                plans=verified_plans,
                outcomes=synth_outcomes,
                denominator_count=n_denom,
                passed_count=reliable_count,
                required_count=min_reliable,
                excluded_short_count=excluded_short,
                decision_code="partial_applied",
                decision_summary=partial_summary,
                output_duration_seconds=output_duration,
                word_output_bounds=word_output_bounds,
                pauses_shortened=pauses_shortened,
                total_pause_removed_ms=total_pause_removed_ms,
                tempo_rates=tempo_rates_map,
                original_planned_actions=original_planned_actions,
            ),
            reason=partial_reason,
        )

    applied_reason = _compose_outcome_summary(
        is_partial=False,
        has_uncertain_english=False,
        adjusted_words_list=adjusted_words_list,
        pauses_shortened=pauses_shortened,
        total_pause_removed_ms=total_pause_removed_ms,
        tempo_words_list=tempo_only_words_list,
        reverted_words_list=reverted_only_words_list,
        reverted_with_tempo_words_list=reverted_with_tempo_words_list,
        raw_guard_note=None,
        max_len=500,
    )
    applied_summary = _compose_outcome_summary(
        is_partial=False,
        has_uncertain_english=False,
        adjusted_words_list=adjusted_words_list,
        pauses_shortened=pauses_shortened,
        total_pause_removed_ms=total_pause_removed_ms,
        tempo_words_list=tempo_only_words_list,
        reverted_words_list=reverted_only_words_list,
        reverted_with_tempo_words_list=reverted_with_tempo_words_list,
        raw_guard_note=None,
        max_len=300,
    )
    return ProsodyAnalysis(
        status="applied",
        audio_changed=True,
        alignment=alignment,
        source_f0=source_f0,
        target_f0=final_target_f0,
        output_f0=output_f0,
        word_plans=verified_plans,
        wav_base64=base64.b64encode(out_wav).decode(),
        resynthesis_method=resynth_method,
        output_duration_seconds=output_duration if time_map is not None else None,
        time_map=time_map,
        diagnostics=_build_sentence_diagnostics(
            alignment=alignment,
            source_f0=source_f0,
            raw_voiced_mask=raw_voiced_mask,
            plans=verified_plans,
            outcomes=synth_outcomes,
            denominator_count=n_denom,
            passed_count=reliable_count,
            required_count=min_reliable,
            excluded_short_count=excluded_short,
            decision_code="applied",
            decision_summary=applied_summary,
            output_duration_seconds=output_duration,
            word_output_bounds=word_output_bounds,
            pauses_shortened=pauses_shortened,
            total_pause_removed_ms=total_pause_removed_ms,
            tempo_rates=tempo_rates_map,
            original_planned_actions=original_planned_actions,
        ),
        reason=applied_reason,
    )
