"""Offline regression tests for exact sample-based time_map bounds and schema upper-bound validation."""
from __future__ import annotations

import base64

import numpy as np
import pytest
from pydantic import ValidationError

from app.schemas import (
    AlignedWord,
    AlignmentAnalysis,
    PitchFrame,
    ProsodyAnalysis,
    TimeMapSegment,
    WordProsodyPlan,
)
from app.time_scale import (
    SAMPLE_RATE,
    PauseEdit,
    TempoEdit,
    apply_time_edits,
    map_output_to_source,
    map_source_to_output,
)

ODD_N_SAMPLES = 148139  # 148139 / 16000 == 9.2586875; round(..., 6) == 9.258688 > duration
DUMMY_WAV_B64 = base64.b64encode(b"RIFF" + b"\x00" * 60).decode("ascii")


def _synthetic_speech_wave(n_samples: int = ODD_N_SAMPLES, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Create deterministic harmonic speech + silent pause purely from sine waves."""
    y = np.zeros(n_samples, dtype=np.float32)
    f0 = 180.0
    active_ranges = [
        (int(0.20 * sr), int(1.00 * sr)),
        (int(3.00 * sr), int(5.00 * sr)),
        (int(5.20 * sr), n_samples),
    ]
    for s0, s1 in active_ranges:
        t = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        sig = (
            0.35 * np.sin(2.0 * np.pi * f0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        )
        y[s0:s1] = sig.astype(np.float32)
    return y


def _synthetic_f0_frames(n_samples: int) -> list[PitchFrame]:
    n_frames = n_samples // 160 + 1
    return [
        PitchFrame(time=index * 0.01, f0_hz=180.0, voiced=True, confidence=0.95)
        for index in range(n_frames)
    ]


def _synthetic_alignment(n_samples: int = ODD_N_SAMPLES, sr: int = SAMPLE_RATE) -> AlignmentAnalysis:
    duration = n_samples / sr
    return AlignmentAnalysis(
        transcript="하나 둘 셋",
        duration_seconds=duration,
        status="candidate",
        method="synthetic-time-scale-test-v1",
        model_revision="synthetic@" + "a" * 40,
        words=[
            AlignedWord(id="w0", text="하나", start=0.20, end=1.00, confidence=0.95),
            AlignedWord(id="w1", text="둘", start=3.00, end=5.00, confidence=0.95),
            AlignedWord(id="w2", text="셋", start=5.20, end=duration, confidence=0.95),
        ],
        reason="합성 오디오 정렬 테스트",
    )


def test_odd_sample_length_apply_time_edits_preserves_exact_bounds_and_passes_schema():
    sr = SAMPLE_RATE
    duration = ODD_N_SAMPLES / sr
    assert duration == 9.2586875
    assert round(duration, 6) == 9.258688 > duration

    y = _synthetic_speech_wave(ODD_N_SAMPLES, sr=sr)
    source_f0 = _synthetic_f0_frames(ODD_N_SAMPLES)
    align = _synthetic_alignment(ODD_N_SAMPLES, sr=sr)

    # (a) Verbatim pass-through without edits must keep exact duration without 6-digit rounding overshoot.
    y_plain, segs_plain, bounds_plain = apply_time_edits(y, align, source_f0, [], [], sr=sr)
    assert len(y_plain) == ODD_N_SAMPLES
    assert segs_plain[-1].source_end == duration
    assert segs_plain[-1].output_end == duration
    assert bounds_plain["w2"][1] == duration
    assert map_source_to_output(duration, segs_plain) == duration
    assert map_output_to_source(duration, segs_plain) == duration

    # (b) Combined pause_shortened + tempo_adjusted on odd-sample audio.
    pause_edits = [
        PauseEdit(
            gap_index=0,
            seg_start_sample=int(1.20 * sr),
            seg_end_sample=int(2.80 * sr),
            target_samples=int(0.60 * sr),
            removed_samples=int(1.00 * sr),
        )
    ]
    tempo_edits = [
        TempoEdit(
            word_index=1,
            word_id="w1",
            start_sample=int(3.00 * sr),
            end_sample=int(5.00 * sr),
            rate=1.25,
            kind="stretched_shorten",
        )
    ]
    y_out, segments, word_bounds = apply_time_edits(
        y, align, source_f0, pause_edits, tempo_edits, sr=sr
    )
    out_duration = len(y_out) / sr
    assert round(out_duration, 6) > out_duration

    kinds = {seg.kind for seg in segments}
    assert {"preserved", "pause_shortened", "tempo_adjusted"}.issubset(kinds)

    for seg in segments:
        assert 0.0 <= seg.source_start <= seg.source_end <= duration
        assert 0.0 <= seg.output_start <= seg.output_end <= out_duration
    assert segments[0].source_start == 0.0
    assert segments[0].output_start == 0.0
    assert segments[-1].source_end == duration
    assert segments[-1].output_end == out_duration

    for ws, we in word_bounds.values():
        assert 0.0 <= ws < we <= out_duration
    assert word_bounds["w2"][1] == out_duration

    for t_src in (0.0, duration - 1e-6, duration - 1e-8, duration, duration + 1e-5):
        mapped_out = map_source_to_output(t_src, segments)
        assert 0.0 <= mapped_out <= out_duration
    assert map_source_to_output(duration, segments) == out_duration

    for t_out in (0.0, out_duration - 1e-6, out_duration - 1e-8, out_duration, out_duration + 1e-5):
        mapped_src = map_output_to_source(t_out, segments)
        assert 0.0 <= mapped_src <= duration
    assert map_output_to_source(out_duration, segments) == duration

    # (c) ProsodyAnalysis validation and JSON round-trip must succeed cleanly.
    output_f0 = _synthetic_f0_frames(len(y_out))
    word_plans = [
        WordProsodyPlan(
            word_id=w.id,
            text=w.text,
            action="keep",
            output_start=word_bounds[w.id][0],
            output_end=word_bounds[w.id][1],
            reason="원본 억양 유지",
        )
        for w in align.words
    ]
    analysis = ProsodyAnalysis(
        status="applied",
        audio_changed=True,
        alignment=align,
        source_f0=source_f0,
        target_f0=[180.0 for _ in source_f0],
        output_f0=output_f0,
        word_plans=word_plans,
        wav_base64=DUMMY_WAV_B64,
        resynthesis_method="td-psola-tsm-v1",
        output_duration_seconds=out_duration,
        time_map=segments,
        reason="홀수 샘플 시간 조정 검증",
    )
    round_tripped = ProsodyAnalysis.model_validate_json(analysis.model_dump_json())
    assert round_tripped.output_duration_seconds == out_duration
    assert round_tripped.time_map is not None
    assert round_tripped.time_map[-1].source_end == duration
    assert round_tripped.time_map[-1].output_end == out_duration
    assert round_tripped.word_plans is not None
    assert round_tripped.word_plans[-1].output_end == out_duration


def _valid_odd_analysis_kwargs() -> dict[str, object]:
    sr = SAMPLE_RATE
    n_src = ODD_N_SAMPLES  # 9.2586875s
    n_out = 125899  # 7.8686875s (delta == 22240 / 16000 == 1.39s)
    duration = n_src / sr
    out_duration = n_out / sr
    align = _synthetic_alignment(n_src, sr=sr)
    source_f0 = _synthetic_f0_frames(n_src)
    output_f0 = _synthetic_f0_frames(n_out)
    time_map = [
        TimeMapSegment(
            source_start=0.0,
            source_end=2.0,
            output_start=0.0,
            output_end=0.61,
            kind="pause_shortened",
            rate=round(2.0 / 0.61, 4),
        ),
        TimeMapSegment(
            source_start=2.0,
            source_end=duration,
            output_start=0.61,
            output_end=out_duration,
            kind="preserved",
            rate=1.0,
        ),
    ]
    word_plans = [
        WordProsodyPlan(
            word_id="w0",
            text="하나",
            action="keep",
            output_start=0.06,
            output_end=0.30,
            reason="원본 억양 유지",
        ),
        WordProsodyPlan(
            word_id="w1",
            text="둘",
            action="keep",
            output_start=1.61,
            output_end=3.61,
            reason="원본 억양 유지",
        ),
        WordProsodyPlan(
            word_id="w2",
            text="셋",
            action="keep",
            output_start=3.81,
            output_end=out_duration,
            reason="원본 억양 유지",
        ),
    ]
    return {
        "status": "applied",
        "audio_changed": True,
        "alignment": align,
        "source_f0": source_f0,
        "target_f0": [180.0 for _ in source_f0],
        "output_f0": output_f0,
        "word_plans": word_plans,
        "wav_base64": DUMMY_WAV_B64,
        "resynthesis_method": "pause-trim-v1",
        "output_duration_seconds": out_duration,
        "time_map": time_map,
        "reason": "스키마 상한 검증 기준 데이터",
    }


def test_schema_rejects_time_map_and_word_plan_overshoot_by_half_microsecond():
    base = _valid_odd_analysis_kwargs()
    # Baseline exact floats must pass validation.
    ok = ProsodyAnalysis(**base)
    duration = ok.alignment.duration_seconds
    out_duration = ok.output_duration_seconds
    assert out_duration is not None
    assert round(duration, 6) == 9.258688 > duration
    assert round(out_duration, 6) == 7.868688 > out_duration

    # 1) time_map.source_end == round(9.2586875, 6) == 9.258688 > duration
    bad_src_map = [
        base["time_map"][0],
        base["time_map"][1].model_copy(update={"source_end": round(duration, 6)}),
    ]
    with pytest.raises(ValidationError, match="시간 매핑 구간이 녹음 길이를 초과"):
        ProsodyAnalysis(**(base | {"time_map": bad_src_map}))

    # 2) time_map.output_end == round(7.8686875, 6) == 7.868688 > out_duration
    bad_out_map = [
        base["time_map"][0],
        base["time_map"][1].model_copy(update={"output_end": round(out_duration, 6)}),
    ]
    with pytest.raises(ValidationError, match="시간 매핑 구간이 녹음 길이를 초과"):
        ProsodyAnalysis(**(base | {"time_map": bad_out_map}))

    # 3) word_plans[-1].output_end == round(7.8686875, 6) == 7.868688 > out_duration
    bad_plans = [
        base["word_plans"][0],
        base["word_plans"][1],
        base["word_plans"][2].model_copy(update={"output_end": round(out_duration, 6)}),
    ]
    with pytest.raises(ValidationError, match="출력 어절 종료 시각이 출력 길이를 초과"):
        ProsodyAnalysis(**(base | {"word_plans": bad_plans}))
