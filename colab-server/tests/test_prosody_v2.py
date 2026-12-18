"""Contract/acoustic checks; these do NOT validate natural Korean speech."""
import base64
import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import api_server, audio_pipeline, model_server
from app import prosody_analysis as prosody
from app.alignment import (
    AlignmentUncertain,
    _resolve_vocab_hangul,
    align_local,
    ctc_token_spans,
    generate_word_pronunciation_candidates,
    word_to_alignment_hangul,
)
from app.prosody_analysis import (
    source_pitch,
    synthesize_and_verify_prosody,
)
from app.schemas import (
    AlignedWord,
    AlignmentAnalysis,
    AlignmentWordDiagnostic,
    PitchFrame,
    ProsodyAnalysis,
    WordProsodyPlan,
)
from app.voice import VoiceError, read_wav


def audio():
    y = np.sin(2 * np.pi * 200 * np.arange(32000) / 16000) * 10000
    return audio_pipeline.wav_bytes(y.astype("<i2").tobytes())


def alignment(**updates):
    return AlignmentAnalysis(**(dict(
        transcript="하루만 미뤄줘", duration_seconds=2, status="unavailable",
        method="ctc-viterbi-candidate-v1", model_revision="unconfigured",
        reason="한국어 시간 정렬 모델 미준비") | updates))


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    monkeypatch.setenv("UPSIST_ACCESS_TOKEN", "a" * 32)
    monkeypatch.setenv("UPSIST_MODEL_TOKEN", "b" * 32)
    monkeypatch.setenv("UPSIST_MODEL_URL", "https://test.trycloudflare.com")
    monkeypatch.delenv("UPSIST_ALIGNMENT_MODEL_PATH", raising=False)
    api_server._requests.clear()


def test_ctc_uses_acoustic_positions_and_blank_separates_repeated_letters():
    # Two identical letters separated by blank, with unrelated leading/trailing silence.
    probability = np.full((9, 3), 0.001)
    labels = [0, 0, 1, 1, 0, 1, 1, 0, 0]
    probability[np.arange(9), labels] = 0.998
    spans = ctc_token_spans(np.log(probability), [1, 1], 0)
    assert [(s[0], s[1]) for s in spans] == [(2, 4), (5, 7)]
    assert all(s[2] > 0.99 for s in spans)
    with pytest.raises(AlignmentUncertain):
        ctc_token_spans(np.log(probability[:1]), [1, 1], 0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_ctc_rejects_nonfinite_input(bad):
    scores = np.full((10, 2), -1.0)
    scores[2, 1] = bad
    with pytest.raises(AlignmentUncertain):
        ctc_token_spans(scores, [1], 0)


def test_missing_model_does_not_download_or_fabricate_word_times():
    result = align_local(np.ones(16000), "교수님 하루만")
    assert result.status == "unavailable"
    assert result.words == []


def test_unpinned_model_does_not_load(monkeypatch, tmp_path):
    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", str(tmp_path))
    (tmp_path / "upsist-model-revision.txt").write_text("main")
    assert align_local(np.ones(16000), "교수님 하루만").status == "uncertain"


@pytest.mark.parametrize("start,end", [(0.5, 0.5), (1, 0.9), (-1, 1), (0, np.inf)])
def test_rejects_invalid_word_times(start, end):
    with pytest.raises(ValidationError):
        AlignedWord(id="w0", text="하루만", start=start, end=end, confidence=0.9)


def test_rejects_overlap_text_mismatch_and_out_of_recording():
    words = [dict(id="w0", text="하루만", start=0.1, end=1, confidence=0.9),
             dict(id="w1", text="미뤄줘", start=0.9, end=1.5, confidence=0.9)]
    for replacement in [dict(start=0.9), dict(start=1, end=2.1),
                        dict(start=1, text="다른말"), dict(start=1, id="w0")]:
        with pytest.raises(ValidationError):
            alignment(status="candidate", words=[words[0], words[1] | replacement])


def test_pitch_unvoiced_is_null_not_zero_and_bad_frame_rejected():
    with pytest.raises(ValidationError):
        PitchFrame(time=0, f0_hz=0, voiced=False, confidence=0.8)
    with pytest.raises(ValidationError):
        PitchFrame(time=0, f0_hz=200, voiced=False, confidence=0.8)
    frame = PitchFrame(time=0, voiced=False, confidence=0.1, issue="unvoiced")
    assert frame.f0_hz is None
    for time in [0, 2.1, np.nan]:
        with pytest.raises(ValidationError):
            ProsodyAnalysis(status="uncertain", reason="원본 유지", alignment=alignment(),
                            source_f0=[frame, frame.model_copy(update={"time": time})])


def test_continuous_pitch_uses_time_grid_and_masks_silence():
    signal = np.sin(2 * np.pi * 200 * np.arange(16000) / 16000) * 10000
    raw = audio_pipeline.wav_bytes(np.r_[np.zeros(8000), signal, np.zeros(8000)].astype("<i2").tobytes())
    frames = source_pitch(raw)
    assert len(frames) == 201
    assert frames[10].f0_hz is None
    assert frames[-10].f0_hz is None
    voiced = [f.f0_hz for f in frames if f.voiced]
    assert len(voiced) > 30
    assert abs(np.median(voiced) - 200) < 5
    assert all(abs(f.time - i * 0.01) < 1e-9 for i, f in enumerate(frames))
    with pytest.raises(VoiceError):
        source_pitch(audio_pipeline.wav_bytes(bytes(32000)))


def test_octave_jump_is_flagged_not_interpolated(monkeypatch):
    import librosa
    pitches = np.r_[np.full(20, 100.0), np.full(181, 200.0)]
    monkeypatch.setattr(librosa, "pyin", lambda *a, **kw:
                        (pitches, np.ones(201, dtype=bool), np.ones(201)))
    frames = source_pitch(audio())
    assert frames[19].issue == frames[20].issue == "jump"
    assert frames[19].f0_hz is frames[20].f0_hz is None


def test_legacy_endpoint_is_retired_without_inference(monkeypatch):
    async def forbidden(*args):
        pytest.fail("Legacy correction must not call a model")
    monkeypatch.setattr(audio_pipeline, "request_model", forbidden)
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        assert client.post("/voice/prosody", json={}).status_code == 410


@pytest.mark.parametrize("kind", ["missing", "mismatch", "oversize", "old_worker", "success"])
def test_v2_gateway_requires_matching_contract_and_has_no_audio_fallback(kind, monkeypatch):
    monkeypatch.setattr("app.prosody_analysis.source_pitch", lambda _:
                        [PitchFrame(time=i * 0.01, voiced=True, f0_hz=200, confidence=1)
                         for i in range(201)])
    calls = []
    def remote(request):
        calls.append(request.url.path)
        assert request.url.path == "/infer/alignment/v2"
        assert request.headers["authorization"] == "Bearer " + "b" * 32
        if kind == "old_worker":
            return httpx.Response(404)
        if kind == "oversize":
            return httpx.Response(200, content=b"x" * 40000)
        result = alignment(transcript="다른 문장" if kind == "mismatch" else "하루만 미뤄줘")
        return httpx.Response(200, json=result.model_dump())
    payload = {"schema_version": 2, "wav_base64": base64.b64encode(audio()).decode(),
               "transcript": "하루만 미뤄줘"}
    if kind == "missing":
        payload.pop("schema_version")
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        transport = httpx.AsyncClient(transport=httpx.MockTransport(remote))
        api_server.app.state.model_client = transport
        try:
            response = client.post("/voice/prosody/v2/analyze", json=payload)
            if kind == "success":
                assert response.status_code == 200
                value = response.json()
                assert value["status"] == "unavailable" and not value["audio_changed"]
                assert "wav_base64" not in value and "target_f0" not in value
                assert value["source_f0"][0]["f0_hz"] == 200
            else:
                assert response.status_code == (422 if kind == "missing" else 502)
            assert not calls if kind == "missing" else len(calls) == 1
        finally:
            client.portal.call(transport.aclose)


def test_worker_v2_has_model_auth_before_parsing():
    client = TestClient(model_server.app)
    try:
        assert client.post("/infer/alignment/v2", json={}).status_code == 401
        assert client.post("/infer/prosody", json={}).status_code == 401
        assert client.post("/infer/prosody", json={}, headers={
            "Authorization": "Bearer " + "b" * 32}).status_code == 410
    finally:
        client.close()


def _two_word_harmonic_wav(f0_hz: float = 180.0) -> bytes:
    sr = 16000
    y = np.zeros(2 * sr, dtype=np.float64)
    for start_s, end_s in [(0.15, 0.90), (1.10, 1.85)]:
        s0, s1 = int(start_s * sr), int(end_s * sr)
        t = np.arange(s1 - s0) / sr
        env = np.ones_like(t)
        fade = int(0.03 * sr)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        sig = (
            0.65 * np.sin(2 * np.pi * f0_hz * t)
            + 0.25 * np.sin(2 * np.pi * 2 * f0_hz * t)
            + 0.10 * np.sin(2 * np.pi * 3 * f0_hz * t)
        )
        y[s0:s1] = sig * env * 12000.0
    return audio_pipeline.wav_bytes(y.astype("<i2").tobytes())


def test_single_word_resynthesis_shifts_target_word_and_preserves_non_target():
    raw = _two_word_harmonic_wav(180.0)
    frames = source_pitch(raw)
    aligned = alignment(
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", start=0.15, end=0.90, confidence=0.95),
            AlignedWord(id="w1", text="미뤄줘", start=1.10, end=1.85, confidence=0.95),
        ],
    )
    custom_plans = [
        WordProsodyPlan(
            word_id="w0",
            text="하루만",
            action="emphasize",
            target_semitones=2.0,
            target_slope_st_per_sec=1.0,
            reason="첫 어절 단독 강조 합성 시험",
        ),
        WordProsodyPlan(
            word_id="w1",
            text="미뤄줘",
            action="keep",
            reason="두 번째 어절 보존 시험",
        ),
    ]
    result = synthesize_and_verify_prosody(
        raw, aligned, frames, custom_plans=custom_plans
    )
    assert result.status == "applied"
    assert result.audio_changed is True
    assert result.wav_base64 is not None
    assert result.resynthesis_method == "td-psola-continuous-v1"
    assert result.word_plans is not None and len(result.word_plans) == 2

    plan_w0, plan_w1 = result.word_plans
    assert plan_w0.applied is True
    assert plan_w0.measured_semitones is not None and plan_w0.measured_semitones > 0.8
    expected_w0_st = 12.0 * np.log2(plan_w0.target_mean_hz / plan_w0.source_mean_hz)
    assert abs(plan_w0.measured_semitones - expected_w0_st) < 0.65

    assert plan_w1.applied is False
    assert plan_w1.measured_semitones is not None and abs(plan_w1.measured_semitones) < 0.05

    # Verify non-target word and silence waveform preservation and absence of clipping/NaN
    y_in = read_wav(raw)
    y_out = read_wav(base64.b64decode(result.wav_base64))
    assert len(y_out) == len(y_in) == 32000
    assert np.all(np.isfinite(y_out))
    assert float(np.max(np.abs(y_out))) < 0.99
    # Non-target word w1 (1.15s to 1.80s) and silence (0.95s to 1.05s) must be preserved
    assert np.allclose(y_in[int(1.15 * 16000) : int(1.80 * 16000)], y_out[int(1.15 * 16000) : int(1.80 * 16000)], atol=1e-4)
    assert np.allclose(y_in[int(0.95 * 16000) : int(1.05 * 16000)], y_out[int(0.95 * 16000) : int(1.05 * 16000)], atol=1e-4)


def test_kept_prosody_does_not_alter_audio():
    raw = _two_word_harmonic_wav(180.0)
    frames = source_pitch(raw)
    aligned = alignment(
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", start=0.15, end=0.90, confidence=0.95),
            AlignedWord(id="w1", text="미뤄줘", start=1.10, end=1.85, confidence=0.95),
        ],
    )
    keep_plans = [
        WordProsodyPlan(word_id="w0", text="하루만", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w1", text="미뤄줘", action="keep", reason="유지"),
    ]
    result = synthesize_and_verify_prosody(raw, aligned, frames, custom_plans=keep_plans)
    assert result.status == "kept"
    assert result.audio_changed is False
    assert result.wav_base64 is None
    dumped = result.model_dump()
    assert "wav_base64" not in dumped


def test_v2_gateway_applies_context_prosody_when_candidate_aligned():
    raw = _two_word_harmonic_wav(180.0)
    aligned = alignment(
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", start=0.15, end=0.90, confidence=0.95),
            AlignedWord(id="w1", text="미뤄줘", start=1.10, end=1.85, confidence=0.95),
        ],
    )

    def remote(request):
        assert request.url.path == "/infer/alignment/v2"
        return httpx.Response(200, json=aligned.model_dump())

    payload = {
        "schema_version": 2,
        "wav_base64": base64.b64encode(raw).decode(),
        "transcript": "하루만 미뤄줘",
        "tone": "공손하고 부드럽게",
        "purpose": "기한 연장 부탁",
    }
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        transport = httpx.AsyncClient(transport=httpx.MockTransport(remote))
        api_server.app.state.model_client = transport
        try:
            response = client.post("/voice/prosody/v2/analyze", json=payload)
            assert response.status_code == 200
            body = response.json()
            assert body["status"] == "applied"
            assert body["audio_changed"] is True
            assert isinstance(body["wav_base64"], str) and len(body["wav_base64"]) > 100
            assert len(body["target_f0"]) == 201
            assert len(body["output_f0"]) == 201
            assert len(body["word_plans"]) == 2
            assert any(p["applied"] for p in body["word_plans"])
        finally:
            client.portal.call(transport.aclose)


@pytest.mark.parametrize("sentence,is_request", [
    ("오늘 학교에 갔어요.", False), ("날씨가 좋아요.", False),
    ("내일 만나요.", False), ("지금 학교에 가요.", False),
    ("그건 안돼요.", False), ("오늘 학교에 갔어요?", True),
    ("기한을 연장해 주세요.", True), ("연장할 수 있을까요", True),
])
def test_ordinary_polite_endings_are_not_questions(sentence, is_request):
    assert prosody._is_question_or_request(sentence, "자연스럽게", "원래 의도 유지") is is_request
    assert prosody._is_question_or_request(sentence, "차분하게", "기한 연장 부탁")


def test_pcm16_roundtrip_preserves_every_sample_value():
    pcm = np.arange(-32768, 32768, dtype=np.int32).astype("<i2")
    raw = audio_pipeline.wav_bytes(pcm.tobytes())
    encoded = prosody._pcm_to_wav_bytes(read_wav(raw))
    np.testing.assert_array_equal(np.frombuffer(encoded[44:], dtype="<i2"), pcm)


def test_low_confidence_keep_is_uncertain_not_natural(monkeypatch):
    raw = _two_word_harmonic_wav()
    frames = source_pitch(raw)
    aligned = alignment(status="candidate", words=[
        AlignedWord(id="w0", text="하루만", start=.15, end=.9, confidence=.6),
        AlignedWord(id="w1", text="미뤄줘", start=1.1, end=1.85, confidence=.6),
    ])
    monkeypatch.setattr(prosody, "resynthesize_continuous_f0",
                        lambda *a, **kw: pytest.fail("Uncertain alignment must not synthesize"))
    result = synthesize_and_verify_prosody(raw, aligned, frames)
    assert result.status == "uncertain" and not result.audio_changed
    assert result.wav_base64 is None and result.target_f0 is None


@pytest.mark.parametrize("wrong_shape", ["flat", "inverted"])
def test_same_mean_but_wrong_contour_is_not_applied(monkeypatch, wrong_shape):
    raw = _two_word_harmonic_wav()
    frames = source_pitch(raw)
    aligned = alignment(status="candidate", words=[
        AlignedWord(id="w0", text="하루만", start=.15, end=.9, confidence=.95),
        AlignedWord(id="w1", text="미뤄줘", start=1.1, end=1.85, confidence=.95),
    ])
    plans = [WordProsodyPlan(word_id="w0", text="하루만", action="emphasize",
                             target_semitones=1.6, reason="검증 시험"),
             WordProsodyPlan(word_id="w1", text="미뤄줘", reason="유지")]
    target = prosody.build_target_f0_curve(frames, aligned.words, plans)
    indices = prosody._word_frame_indices(aligned.words[0], frames)
    expected = np.array([12 * np.log2(target[i] / frames[i].f0_hz) for i in indices])
    wrong = np.full(len(indices), np.mean(expected)) if wrong_shape == "flat" else 2 * np.mean(expected) - expected
    fake_output = list(frames)
    for i, delta in zip(indices, wrong):
        fake_output[i] = frames[i].model_copy(update={"f0_hz": frames[i].f0_hz * 2 ** (delta / 12)})
    monkeypatch.setattr(prosody, "source_pitch", lambda _: fake_output)
    monkeypatch.setattr(prosody, "resynthesize_continuous_f0", lambda y, *a, **kw: y.copy())
    result = synthesize_and_verify_prosody(raw, aligned, frames, custom_plans=plans)
    assert result.status == "uncertain" and result.wav_base64 is None


def test_non_target_and_unvoiced_pcm_are_bit_exact_after_synthesis():
    original = _two_word_harmonic_wav()
    pcm = np.frombuffer(original[44:], dtype="<i2").astype(np.int32)
    raw = audio_pipeline.wav_bytes(np.clip(pcm * 2, -32768, 32767).astype("<i2").tobytes())
    frames = source_pitch(raw)
    aligned = alignment(status="candidate", words=[
        AlignedWord(id="w0", text="하루만", start=.15, end=.9, confidence=.95),
        AlignedWord(id="w1", text="미뤄줘", start=1.1, end=1.85, confidence=.95),
    ])
    plans = [WordProsodyPlan(word_id="w0", text="하루만", action="emphasize",
                             target_semitones=2, reason="검증 시험"),
             WordProsodyPlan(word_id="w1", text="미뤄줘", reason="유지")]
    result = synthesize_and_verify_prosody(raw, aligned, frames, custom_plans=plans)
    assert result.status == "applied"
    actual = np.frombuffer(base64.b64decode(result.wav_base64)[44:], dtype="<i2")
    expected = np.frombuffer(raw[44:], dtype="<i2")
    outside = np.ones(len(expected), dtype=bool)
    outside[int(.15 * 16000):int(.9 * 16000)] = False
    for i, frame in enumerate(frames):
        if not frame.voiced:
            outside[i * 160:(i + 1) * 160] = True
    np.testing.assert_array_equal(actual[outside], expected[outside])
    # The synthesized contribution must also be zero one sample inside each edge.
    boundaries = np.flatnonzero(np.diff(outside, prepend=True, append=True))
    inside_edges = np.ravel(np.column_stack((boundaries[::2], boundaries[1::2] - 1)))
    np.testing.assert_array_equal(actual[inside_edges], expected[inside_edges])


def test_waiting_for_colab_does_not_reserve_voice_cpu(monkeypatch):
    async def scenario():
        waiting, release = asyncio.Event(), asyncio.Event()
        pitch_done = threading.Event()
        raw = audio()
        frames = [PitchFrame(time=i * .01, voiced=True, f0_hz=200, confidence=1)
                  for i in range(201)]

        async def model(*args):
            waiting.set()
            await release.wait()
            return alignment()

        def tracked_pitch(_):
            try:
                return frames
            finally:
                pitch_done.set()

        monkeypatch.setattr(audio_pipeline, "request_model", model)
        monkeypatch.setattr(prosody, "source_pitch", tracked_pitch)
        body = json.dumps({"schema_version": 2, "wav_base64": base64.b64encode(raw).decode(),
                           "transcript": "하루만 미뤄줘"}).encode()

        class Request:
            app = SimpleNamespace(state=SimpleNamespace(model_client=None))

            async def stream(self):
                yield body

        task = asyncio.create_task(audio_pipeline.analyze_prosody(Request()))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=3)
            assert await asyncio.to_thread(pitch_done.wait, 3)
            await asyncio.sleep(0)
            assert not audio_pipeline._voice_lock.locked()
        finally:
            release.set()
            result = await task
        assert result.status == "unavailable"

    asyncio.run(scenario())


@pytest.mark.parametrize("worker_fails", [False, True])
def test_repeated_cancellation_keeps_capacity_until_synthesis_ends(monkeypatch, worker_fails):
    async def scenario():
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        raw = audio()
        frames = [PitchFrame(time=i * .01, voiced=True, f0_hz=200, confidence=1)
                  for i in range(201)]
        def synth(*args):
            started.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("Test cleanup timeout")
                if worker_fails:
                    raise ValueError("Synthetic worker failure")
            finally:
                finished.set()
        async def model(*args):
            return alignment()
        monkeypatch.setattr(prosody, "source_pitch", lambda _: frames)
        monkeypatch.setattr(prosody, "synthesize_and_verify_prosody", synth)
        monkeypatch.setattr(audio_pipeline, "request_model", model)
        body = json.dumps({"schema_version": 2, "wav_base64": base64.b64encode(raw).decode(),
                           "transcript": "하루만 미뤄줘"}).encode()
        class Request:
            app = SimpleNamespace(state=SimpleNamespace(model_client=None))
            async def stream(self):
                yield body
        task = asyncio.create_task(audio_pipeline.analyze_prosody(Request()))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(.01)
                assert audio_pipeline._voice_lock.locked() and not task.done()
            from fastapi import HTTPException
            with pytest.raises(HTTPException) as error:
                await audio_pipeline.analyze_prosody(Request())
            assert error.value.status_code == 503
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)
        assert finished.is_set() and not audio_pipeline._voice_lock.locked()
    asyncio.run(scenario())


def test_source_pitch_detects_noisy_speech_with_hum_and_dc_offset():
    sr = 16000
    t = np.arange(2 * sr) / sr
    rng = np.random.default_rng(0)
    f0_true = 120.0 + 15.0 * np.sin(2 * np.pi * 1.5 * t)
    phase = 2 * np.pi * np.cumsum(f0_true) / sr
    voice = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 8)) * 0.04
    voice[:4000] = 0.0
    voice[-4000:] = 0.0
    noisy = voice + 0.008 * rng.standard_normal(len(t)) + 0.015 * np.sin(2 * np.pi * 60.0 * t) + 0.01
    pcm = np.clip(np.round(noisy * 32768.0), -32768, 32767).astype("<i2")
    raw = audio_pipeline.wav_bytes(pcm.tobytes())
    frames = source_pitch(raw)
    voiced_hz = [f.f0_hz for f in frames if f.voiced and f.f0_hz is not None]
    assert len(voiced_hz) >= 50
    assert abs(float(np.median(voiced_hz)) - 120.0) < 10.0
    # Leading/trailing low-energy regions remain masked out
    assert all(not f.voiced for f in frames[:10])
    assert all(not f.voiced for f in frames[-10:])


def test_source_pitch_does_not_mark_white_noise_as_voiced():
    sr = 16000
    rng = np.random.default_rng(1)
    noise = 0.05 * rng.standard_normal(2 * sr)
    pcm = np.clip(np.round(noise * 32768.0), -32768, 32767).astype("<i2")
    raw = audio_pipeline.wav_bytes(pcm.tobytes())
    frames = source_pitch(raw)
    assert sum(1 for f in frames if f.voiced) < 10


def test_low_probability_voiced_pitch_needs_independent_periodicity(monkeypatch):
    import librosa
    sr = 16000
    samples = np.arange(2 * sr) / sr
    pcm = np.round(0.1 * np.sin(2 * np.pi * 200 * samples) * 32768).astype('<i2')
    monkeypatch.setattr(librosa, 'pyin', lambda *a, **kw: (
        np.full(201, 200.0), np.ones(201, dtype=bool), np.full(201, 0.06)))
    raw = audio_pipeline.wav_bytes(pcm.tobytes())
    diagnostics = {}
    frames = source_pitch(raw, diagnostics=diagnostics)
    assert sum(f.voiced for f in frames) >= 190
    assert all(f.confidence == 0.06 for f in frames)
    assert diagnostics['raw_voiced_frames'] == 201
    assert diagnostics['raw_voiced_probability_percentiles'] == [0.06] * 3
    noise = np.random.default_rng(42).normal(0, .05, 2 * sr)
    noise_wav = audio_pipeline.wav_bytes(np.round(noise * 32768).astype('<i2').tobytes())
    rejected = source_pitch(noise_wav)
    assert sum(f.voiced for f in rejected) < 10
    assert sum(f.issue == 'low_confidence' for f in rejected) > 190


def test_manual_shift_accepts_validated_low_probability_pitch(monkeypatch):
    import librosa
    from app.voice import shift_voice
    pyin = librosa.pyin

    def low_probability(*args, **kwargs):
        f0, flags, probability = pyin(*args, **kwargs)
        return f0, flags, probability * .1

    monkeypatch.setattr(librosa, 'pyin', low_probability)
    raw = audio()
    result = shift_voice(raw, 2)
    changed = read_wav(base64.b64decode(result['wav_base64']))
    middle = changed[4000:-4000]
    spectrum = np.abs(np.fft.rfft(middle))
    hz = np.fft.rfftfreq(len(middle), 1 / 16000)[np.argmax(spectrum)]
    assert hz == pytest.approx(200 * 2 ** (2 / 12), abs=3)


def test_quiet_periodic_voice_is_tracked_with_bounded_gain():
    sr = 16000
    t = np.arange(sr * 2) / sr
    raw = audio_pipeline.wav_bytes(np.round(.004 * np.sin(2 * np.pi * 80 * t) * 32768).astype('<i2').tobytes())
    diagnostics = {}
    frames = source_pitch(raw, diagnostics=diagnostics)
    assert 1 < diagnostics['tracking_gain'] <= 3
    hz = [f.f0_hz for f in frames if f.voiced]
    assert len(hz) > 100
    assert np.median(hz) == pytest.approx(80, abs=4)


def test_voicing_fallback_never_promotes_hmm_unvoiced_frames(monkeypatch):
    import librosa
    monkeypatch.setattr(librosa, 'pyin', lambda *a, **kw: (
        np.full(201, 200.0), np.zeros(201, dtype=bool), np.full(201, .9)))
    frames = source_pitch(audio())
    assert all(not f.voiced and f.f0_hz is None for f in frames)
    result = synthesize_and_verify_prosody(audio(), alignment(), frames)
    assert result.status == 'unavailable' and result.audio_changed is False
    assert '유효 0/201프레임' in result.reason
    assert '주기성 미검출 201' in result.reason


@pytest.mark.parametrize(
    "word,next_word,expected",
    [
        ("AI", "", "에이아이"),
        ("IT개발자", "", "아이티개발자"),
        ("PPT를", "", "피피티를"),
        ("3시에", "", "세시에"),
        ("3", "시에", "세"),
        ("10분", "", "십분"),
        ("500원", "", "오백원"),
        ("2026년", "", "이천이십육년"),
        ("project", "", "프로젝트"),
        ("1,000원", "", "천원"),
        ("10,000원", "", "만원"),
        ("100%", "", "백퍼센트"),
        ("3.5초", "", "삼점오초"),
        ("6월", "", "유월"),
        ("10월", "", "시월"),
        ("6개월", "", "육개월"),
        ("36.5°C", "", "삼십육점오도"),
        ("36.5℃", "", "삼십육점오도"),
        ("ChatGPT", "", "챗지피티"),
        ("YouTube", "", "유튜브"),
        ("010-1234-5678", "", "공일공일이삼사오육칠팔"),
        ("MP3파일", "", "엠피쓰리파일"),
        ("m4a", "", "엠포에이"),
        ("3~4시", "", "세네시"),
        ("2~3분", "", "이삼분"),
        ("iOS", "", "아이오에스"),
        ("macOS", "", "맥오에스"),
        ("VSCode", "", "브이에스코드"),
        ("Gemini", "", "제미나이"),
        ("APK", "", "에이피케이"),
    ],
)
def test_word_to_alignment_hangul_converts_acronyms_loanwords_and_numbers(
    word, next_word, expected
):
    assert word_to_alignment_hangul(word, next_word) == expected


def test_word_to_alignment_hangul_rejects_unknown_english_word():
    with pytest.raises(AlignmentUncertain):
        word_to_alignment_hangul("xylophone")


def test_align_local_preserves_english_display_words_and_uses_nfd_matching(monkeypatch):
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from app import alignment as alignment_mod

    chars = list("제직업은아이티개발자입니다거븐임니 ")
    vocab = {"<pad>": 0, "|": 1}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    # Sequence of tokens for "제 직업은 아이티 개발자입니다"
    target_chars = list("제|직업은|아이티|개발자입니다")
    # Simulate Korean phonetic assimilation in greedy output: "제 지거븐 아이티 개발자임니다"
    greedy_text = "제 지거븐 아이티 개발자임니다"

    class FakeArray:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float64)

        def __getitem__(self, item):
            return FakeArray(self.arr[item])

        def argmax(self, dim=-1):
            return np.argmax(self.arr, axis=dim)

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    # 30 acoustic frames (~0.6s at stride 320), putting 2 frames per token
    n_frames = len(target_chars) * 2 + 2
    scores = np.full((n_frames, len(vocab)), -6.0, dtype=np.float64)
    scores[:, 0] = -0.05  # blank default
    for i, ch in enumerate(target_chars):
        idx = vocab[ch]
        t0 = 1 + i * 2
        scores[t0 : t0 + 2, 0] = -6.0
        scores[t0 : t0 + 2, idx] = -0.01

    class FakeTokenizer:
        pad_token_id = 0
        word_delimiter_token_id = 1

        def get_vocab(self):
            return vocab

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def __call__(self, y, sampling_rate=16000, return_tensors="pt"):
            return {"input_values": y}

        def batch_decode(self, ids):
            return [greedy_text]

    class FakeModel:
        config = SimpleNamespace(conv_kernel=[10, 3, 3], conv_stride=[5, 2, 2])

        def __call__(self, **inputs):
            return SimpleNamespace(logits=FakeArray(scores[None, ...]))

    def fake_log_softmax(tensor, dim=-1):
        arr = tensor.arr
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        out = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return FakeArray(out)

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-dir")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=type("Tensor", (), {}),
            inference_mode=nullcontext,
            log_softmax=fake_log_softmax,
        ),
    )
    monkeypatch.setattr(
        alignment_mod,
        "load_alignment",
        lambda: ((Path("mock"), "a" * 40), FakeProcessor(), FakeModel()),
    )

    result = align_local(np.ones(16000), "제 직업은 IT 개발자입니다")
    assert result.status == "candidate"
    assert [w.text for w in result.words] == ["제", "직업은", "IT", "개발자입니다"]
    assert all(w.confidence > 0.9 for w in result.words)


def test_resolve_vocab_hangul_maps_complex_coda_to_representative_sound():
    vocab = {"갑": 1, "닥": 2, "안": 3, "업": 4, "꼿": 5}
    assert _resolve_vocab_hangul("값", vocab) == "갑"
    assert _resolve_vocab_hangul("닭", vocab) == "닥"
    assert _resolve_vocab_hangul("앉", vocab) == "안"
    assert _resolve_vocab_hangul("없", vocab) == "업"
    assert _resolve_vocab_hangul("꽃", vocab) == "꼿"

    vocab_with_d = {**vocab, "꼳": 6}
    assert _resolve_vocab_hangul("꽃", vocab_with_d) == "꼳"


def test_monotone_declarative_sentence_without_keywords_is_adjusted_while_expressive_is_kept():
    raw_flat = _two_word_harmonic_wav(180.0)
    frames_flat = source_pitch(raw_flat)
    aligned = alignment(
        transcript="직업은 개발자입니다",
        status="candidate",
        words=[
            AlignedWord(id="w0", text="직업은", start=0.15, end=0.90, confidence=0.95),
            AlignedWord(id="w1", text="개발자입니다", start=1.10, end=1.85, confidence=0.95),
        ],
    )
    res_flat = synthesize_and_verify_prosody(raw_flat, aligned, frames_flat)
    assert res_flat.status == "applied"
    assert res_flat.audio_changed is True
    assert res_flat.word_plans is not None
    assert res_flat.word_plans[0].action == "emphasize"
    assert res_flat.word_plans[1].action == "fall_end"

    # Expressive declarative utterance (Word 0 raised at 205Hz, Word 1 falling 185Hz -> 165Hz)
    sr = 16000
    y_expr = np.zeros(2 * sr, dtype=np.float64)
    for (s0_s, s1_s, f_start, f_end) in [(0.15, 0.90, 205.0, 205.0), (1.10, 1.85, 185.0, 165.0)]:
        s0, s1 = int(s0_s * sr), int(s1_s * sr)
        t = np.arange(s1 - s0) / sr
        f_inst = np.linspace(f_start, f_end, len(t))
        phase = 2 * np.pi * np.cumsum(f_inst) / sr
        env = np.ones_like(t)
        fade = int(0.03 * sr)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        sig = 0.65 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase)
        y_expr[s0:s1] = sig * env * 12000.0
    raw_expr = audio_pipeline.wav_bytes(y_expr.astype("<i2").tobytes())
    frames_expr = source_pitch(raw_expr)
    res_expr = synthesize_and_verify_prosody(raw_expr, aligned, frames_expr)
    assert res_expr.status == "kept"
    assert res_expr.audio_changed is False


def test_output_verification_tolerates_single_frame_micro_jitter_but_rejects_flat_and_inverted(
    monkeypatch,
):
    raw = _two_word_harmonic_wav(180.0)
    frames = source_pitch(raw)
    aligned = alignment(
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", start=0.15, end=0.90, confidence=0.95),
            AlignedWord(id="w1", text="미뤄줘", start=1.10, end=1.85, confidence=0.95),
        ],
    )
    plans = [
        WordProsodyPlan(
            word_id="w0",
            text="하루만",
            action="emphasize",
            target_semitones=1.6,
            reason="미세 떨림 허용 시험",
        ),
        WordProsodyPlan(word_id="w1", text="미뤄줘", reason="유지"),
    ]
    target = prosody.build_target_f0_curve(frames, aligned.words, plans)
    indices = prosody._word_frame_indices(aligned.words[0], frames)
    fake_output = list(frames)
    for idx in indices:
        fake_output[idx] = frames[idx].model_copy(update={"f0_hz": float(target[idx])})
    # Perturb a single early frame slightly downward (micro-jitter) without breaking majority shape
    jitter_idx = indices[4]
    fake_output[jitter_idx] = fake_output[jitter_idx].model_copy(
        update={"f0_hz": float(target[jitter_idx]) * (2 ** (-0.35 / 12))}
    )
    monkeypatch.setattr(prosody, "source_pitch", lambda _: fake_output)
    monkeypatch.setattr(prosody, "resynthesize_continuous_f0", lambda y, *a, **kw: y.copy())
    result = synthesize_and_verify_prosody(raw, aligned, frames, custom_plans=plans)
    assert result.status == "applied"
    assert result.audio_changed is True


def test_single_short_unreliable_word_does_not_force_sentence_uncertain():
    sr = 16000
    y = np.zeros(2 * sr, dtype=np.float64)
    # Word 0 ("제", 0.10-0.14s) is too short/unvoiced (<5 frames); words 1 & 2 are clear 180Hz monotone.
    for start_s, end_s in [(0.25, 0.90), (1.10, 1.85)]:
        s0, s1 = int(start_s * sr), int(end_s * sr)
        t = np.arange(s1 - s0) / sr
        env = np.ones_like(t)
        fade = int(0.025 * sr)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        sig = 0.65 * np.sin(2 * np.pi * 180.0 * t) + 0.25 * np.sin(2 * np.pi * 360.0 * t)
        y[s0:s1] = sig * env * 12000.0
    raw = audio_pipeline.wav_bytes(y.astype("<i2").tobytes())
    frames = source_pitch(raw)
    aligned = alignment(
        transcript="제 직업은 개발자입니다",
        status="candidate",
        words=[
            AlignedWord(id="w0", text="제", start=0.05, end=0.08, confidence=0.55),
            AlignedWord(id="w1", text="직업은", start=0.25, end=0.90, confidence=0.95),
            AlignedWord(id="w2", text="개발자입니다", start=1.10, end=1.85, confidence=0.95),
        ],
    )
    res = synthesize_and_verify_prosody(raw, aligned, frames)
    assert res.status == "applied"
    assert res.audio_changed is True
    assert res.word_plans[0].action == "keep"
    assert res.word_plans[1].action == "emphasize"
    assert res.word_plans[2].action == "fall_end"


def test_greetings_and_exclamations_skip_declarative_fall_end():
    raw = _two_word_harmonic_wav(180.0)
    frames = source_pitch(raw)
    for transcript, w0, w1 in [
        ("오늘 감사합니다!", "오늘", "감사합니다!"),
        ("정말 안녕하세요", "정말", "안녕하세요"),
    ]:
        aligned = alignment(
            transcript=transcript,
            status="candidate",
            words=[
                AlignedWord(id="w0", text=w0, start=0.15, end=0.90, confidence=0.95),
                AlignedWord(id="w1", text=w1, start=1.10, end=1.85, confidence=0.95),
            ],
        )
        plans = prosody.plan_word_prosody(aligned, frames)
        assert plans[1].action != "fall_end"


def test_analyze_prosody_runs_source_pitch_and_alignment_in_parallel(monkeypatch):
    async def scenario():
        pitch_started = threading.Event()
        align_started = asyncio.Event()
        release_pitch = threading.Event()
        raw = audio()
        frames = [PitchFrame(time=i * 0.01, voiced=True, f0_hz=200, confidence=1)
                  for i in range(201)]

        def slow_pitch(_):
            pitch_started.set()
            assert release_pitch.wait(timeout=3)
            return frames

        async def overlapped_model(*args):
            align_started.set()
            assert await asyncio.to_thread(pitch_started.wait, 3)
            release_pitch.set()
            return alignment()

        monkeypatch.setattr(prosody, "source_pitch", slow_pitch)
        monkeypatch.setattr(audio_pipeline, "request_model", overlapped_model)
        body = json.dumps({"schema_version": 2, "wav_base64": base64.b64encode(raw).decode(),
                           "transcript": "하루만 미뤄줘"}).encode()

        class Request:
            app = SimpleNamespace(state=SimpleNamespace(model_client=None))

            async def stream(self):
                yield body

        result = await audio_pipeline.analyze_prosody(Request())
        assert align_started.is_set() and pitch_started.is_set()
        assert result.status == "unavailable"

    asyncio.run(scenario())


def test_shift_voiced_speech_handles_90ms_short_segment():
    sr = 16000
    y = np.zeros(2 * sr, dtype=np.float64)
    # Three fast 95ms syllables (~9 frames per run, previously skipped by 12-frame cutoff, now shifted)
    for start_s, end_s in [(0.30, 0.395), (0.52, 0.615), (0.74, 0.835)]:
        s0, s1 = int(start_s * sr), int(end_s * sr)
        t = np.arange(s1 - s0) / sr
        sig = 0.7 * np.sin(2 * np.pi * 180.0 * t) + 0.3 * np.sin(2 * np.pi * 360.0 * t)
        y[s0:s1] = sig * 12000.0
    raw = audio_pipeline.wav_bytes(y.astype("<i2").tobytes())
    shifted = prosody.shift_voiced_speech(raw, 2)
    out_frames = source_pitch(prosody._pcm_to_wav_bytes(shifted))
    voiced_hz = [f.f0_hz for f in out_frames if f.voiced and f.f0_hz is not None]
    assert len(voiced_hz) >= 20
    assert np.median(voiced_hz) == pytest.approx(180.0 * (2 ** (2 / 12)), abs=6.0)


def test_load_alignment_selects_cuda_fp16_with_cpu_fallback(monkeypatch, tmp_path):
    import sys
    from app import alignment as alignment_mod

    (tmp_path / "upsist-model-revision.txt").write_text("b" * 40)
    (tmp_path / "model.safetensors").write_bytes(b"stub")

    load_calls = []

    class FakeModel:
        def __init__(self, dtype):
            self.dtype = dtype
            self.device = None

        def to(self, dev):
            load_calls.append(("to", dev, self.dtype))
            if dev == "cuda":
                raise RuntimeError("CUDA out of memory")
            self.device = dev
            return self

        def eval(self):
            return self

    class FakeWav2Vec2:
        @staticmethod
        def from_pretrained(*args, dtype=None, **kwargs):
            load_calls.append(("from_pretrained", dtype))
            return FakeModel(dtype)

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("UPSIST_ALIGNMENT_DEVICE", "auto")
    monkeypatch.setattr(alignment_mod, "_loaded_alignment", None)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=type("Tensor", (), {}),
            float16="fp16",
            float32="fp32",
            cuda=SimpleNamespace(is_available=lambda: True),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: "proc"),
            Wav2Vec2ForCTC=FakeWav2Vec2,
        ),
    )
    _, _, model = alignment_mod.load_alignment()
    assert model.device == "cpu"
    assert ("from_pretrained", "fp16") in load_calls
    assert ("from_pretrained", "fp32") in load_calls


@pytest.mark.parametrize(
    "worker_detail,expected_detail",
    [
        (
            "인식할 수 없는 외국 문자가 포함되어 있어요. 원본을 듣고 실제 발화를 확인하거나 다시 녹음해 주세요.",
            "인식할 수 없는 외국 문자가 포함되어 있어요. 원본을 듣고 실제 발화를 확인하거나 다시 녹음해 주세요.",
        ),
        (
            "Traceback: internal secret path",
            "말소리가 없거나 받아쓴 말이 너무 짧거나 길어요. 다시 녹음해 주세요.",
        ),
    ],
)
def test_transcribe_forwards_only_safe_422_details(worker_detail, expected_detail):
    from app import remote_model
    from app.schemas import AudioInput, Transcript

    async def scenario():
        def handler(request):
            return httpx.Response(422, json={"detail": worker_detail})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            payload = AudioInput(wav_base64=base64.b64encode(audio()).decode())
            with pytest.raises(remote_model.HTTPException) as exc:
                await remote_model.request_model(client, "/infer/transcribe", Transcript, payload)
            assert exc.value.status_code == 422
            assert exc.value.detail == expected_detail
        finally:
            await client.aclose()

    asyncio.run(scenario())


def test_align_local_clamps_end_of_audio_word_boundaries(monkeypatch):
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from app import alignment as alignment_mod

    vocab = {"<pad>": 0, "|": 1, "하": 2, "루": 3, "끝": 4}
    n_frames = 50
    scores = np.full((n_frames, len(vocab)), -6.0, dtype=np.float64)
    scores[:, 0] = -0.05
    # Put last token on the final frame (t=49) with large receptive field offset so raw_start > duration
    for pos, ch in [(10, "하"), (12, "루"), (15, "|"), (49, "끝")]:
        scores[pos, 0] = -6.0
        scores[pos, vocab[ch]] = -0.01

    class FakeArray:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float64)
        def __getitem__(self, item):
            return FakeArray(self.arr[item])
        def argmax(self, dim=-1):
            return np.argmax(self.arr, axis=dim)
        def cpu(self):
            return self
        def numpy(self):
            return self.arr

    class FakeTokenizer:
        pad_token_id = 0
        word_delimiter_token_id = 1
        def get_vocab(self):
            return vocab

    class FakeProcessor:
        tokenizer = FakeTokenizer()
        def __call__(self, y, sampling_rate=16000, return_tensors="pt"):
            return {"input_values": y}
        def batch_decode(self, ids):
            return ["하루 끝"]

    class FakeModel:
        # offset = (1000 - 320) / 2 = 340 -> at frame 49, raw_start = (49*320 + 340)/16000 = 1.00125 > 1.0
        config = SimpleNamespace(conv_kernel=[1000], conv_stride=[320])
        def __call__(self, **inputs):
            return SimpleNamespace(logits=FakeArray(scores[None, ...]))

    def fake_log_softmax(tensor, dim=-1):
        arr = tensor.arr
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        out = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return FakeArray(out)

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-dir")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=type("Tensor", (), {}),
            inference_mode=nullcontext,
            log_softmax=fake_log_softmax,
        ),
    )
    monkeypatch.setattr(
        alignment_mod,
        "load_alignment",
        lambda: ((Path("mock"), "a" * 40), FakeProcessor(), FakeModel()),
    )

    result = align_local(np.ones(16000), "하루 끝")
    assert result.status == "candidate"
    assert len(result.words) == 2
    assert 0.0 <= result.words[0].start < result.words[0].end <= result.words[1].start < result.words[1].end <= 1.0


def _run_mock_align(monkeypatch, *, emitted_frames, greedy_text="", duration_samples=32000, extra_vocab=""):
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from app import alignment as alignment_mod

    chars = list(dict.fromkeys([c for c in emitted_frames if c not in {"<pad>", "|"}] + list(extra_vocab)))
    vocab = {"<pad>": 0, "|": 1}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    scores = np.full((len(emitted_frames), len(vocab)), -6.0, dtype=np.float64)
    for t, sym in enumerate(emitted_frames):
        idx = vocab[sym]
        scores[t, idx] = -0.01

    class FakeArray:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float64)

        def __getitem__(self, item):
            return FakeArray(self.arr[item])

        def argmax(self, dim=-1):
            return np.argmax(self.arr, axis=dim)

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class FakeTokenizer:
        pad_token_id = 0
        word_delimiter_token_id = 1

        def get_vocab(self):
            return vocab

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def __call__(self, y, sampling_rate=16000, return_tensors="pt"):
            return {"input_values": y}

        def batch_decode(self, ids):
            return [greedy_text]

    class FakeModel:
        config = SimpleNamespace(conv_kernel=[10, 3, 3], conv_stride=[5, 2, 2])

        def __call__(self, **inputs):
            return SimpleNamespace(logits=FakeArray(scores[None, ...]))

    def fake_log_softmax(tensor, dim=-1):
        arr = tensor.arr
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        out = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return FakeArray(out)

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-dir")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=type("Tensor", (), {}),
            inference_mode=nullcontext,
            log_softmax=fake_log_softmax,
        ),
    )
    monkeypatch.setattr(
        alignment_mod,
        "load_alignment",
        lambda: ((Path("mock"), "a" * 40), FakeProcessor(), FakeModel()),
    )
    return duration_samples


def test_english_candidates_handle_case_particles_and_word_vs_alphabet():
    for token in ("AWS", "aws", "Aws"):
        spec = generate_word_pronunciation_candidates(token)
        assert "에이더블유에스" in spec.candidates

    for token in ("PDF", "pdf", "Pdf"):
        spec = generate_word_pronunciation_candidates(token)
        assert "피디에프" in spec.candidates

    cursor_spec = generate_word_pronunciation_candidates("Cursor에서")
    assert "커서에서" in cursor_spec.candidates

    aws_particle = generate_word_pronunciation_candidates("AWS를")
    assert "에이더블유에스를" in aws_particle.candidates

    nasa_spec = generate_word_pronunciation_candidates("NASA")
    assert {"나사", "엔에이에스에이"}.issubset(nasa_spec.candidates)
    sql_spec = generate_word_pronunciation_candidates("sql")
    assert {"에스큐엘", "시퀄"}.issubset(sql_spec.candidates)
    # Lowercase short word does not assume word-only; alphabet spelling stays in hypotheses.
    team_spec = generate_word_pronunciation_candidates("team")
    assert {"팀", "티이에이엠"}.issubset(team_spec.candidates)

    unreg = generate_word_pronunciation_candidates("Xylophone으로")
    assert unreg.source == "unregistered_english"
    assert all(c.endswith("으로") for c in unreg.candidates)


@pytest.mark.parametrize("emitted_sql", ["에스큐엘", "시퀄"])
def test_align_local_verifies_word_vs_alphabet_reading_from_audio(monkeypatch, emitted_sql):
    tokens = list(emitted_sql) + ["|"] + list("확인")
    frames = ["<pad>"] * 4
    for ch in tokens:
        frames.extend([ch, ch, "<pad>"])
    frames.extend(["<pad>"] * (50 - len(frames)))
    extra = "에스큐엘시퀄확인"
    samples = _run_mock_align(monkeypatch, emitted_frames=frames, extra_vocab=extra)

    result = align_local(np.ones(samples), "SQL 확인")
    assert result.status == "candidate"
    assert [w.text for w in result.words] == ["SQL", "확인"]
    assert all(w.status == "aligned" for w in result.words)


def test_align_local_resolves_english_with_particle_and_rejects_unmatched_unregistered_partially(monkeypatch):
    # "오늘 Cursor에서 발표해요" matches known loanword + particle in audio
    frames_ok = ["<pad>"] * 2
    for ch in list("오늘|커서에서|발표해요"):
        frames_ok.extend([ch, ch, "<pad>"])
    frames_ok.extend(["<pad>"] * (60 - len(frames_ok)))
    _run_mock_align(monkeypatch, emitted_frames=frames_ok, extra_vocab="오늘커서에서발표해요씨유알에스오알")
    ok_res = align_local(np.ones(32000), "오늘 Cursor에서 발표해요")
    assert ok_res.status == "candidate"
    assert [w.text for w in ok_res.words] == ["오늘", "Cursor에서", "발표해요"]

    # Middle unregistered "Quetzalcoatl" emits unmatched random sounds while Korean anchors remain clean
    frames_partial = ["<pad>"] * 2
    for ch in list("오늘"):
        frames_partial.extend([ch, ch, "<pad>"])
    frames_partial.extend(["|", "<pad>"])
    for ch in list("트라라바나마"):
        frames_partial.extend([ch, ch, "<pad>"])
    frames_partial.extend(["|", "<pad>"])
    for ch in list("발표해요"):
        frames_partial.extend([ch, ch, "<pad>"])
    frames_partial.extend(["<pad>"] * (100 - len(frames_partial)))
    _run_mock_align(
        monkeypatch,
        emitted_frames=frames_partial,
        duration_samples=32000,
        extra_vocab="오늘발표해요퀘찰코아틀쿠에트잘코아틀",
    )
    partial_res = align_local(np.ones(32000), "오늘 Quetzalcoatl 발표해요")
    assert partial_res.status == "partial"
    assert "원본을 유지" in partial_res.reason
    assert partial_res.words[0].status == "aligned"
    assert partial_res.words[1].text == "Quetzalcoatl"
    assert partial_res.words[1].status == "uncertain"
    assert partial_res.words[1].start is None and partial_res.words[1].end is None
    assert partial_res.words[2].status == "aligned"
    # FakeModel stride is 20 (1.25ms/frame): trailing Korean word stays anchored at its true
    # acoustic frame (~frame 30, 0.038s) cleanly separated from word 0 (~frame 8, 0.011s).
    assert partial_res.words[2].start >= partial_res.words[0].end + 0.02


def test_align_local_catches_ambiguous_or_mismatched_and_boundary_bleed(monkeypatch):
    # Ambiguous NASA where emissions match neither reading cleanly
    frames_amb = ["<pad>"] * 2
    for ch in list("가나다라|발표해요"):
        frames_amb.extend([ch, ch, "<pad>"])
    frames_amb.extend(["<pad>"] * (50 - len(frames_amb)))
    _run_mock_align(monkeypatch, emitted_frames=frames_amb, extra_vocab="나사엔에이에스에이발표해요")
    res_amb = align_local(np.ones(32000), "NASA 발표해요")
    assert res_amb.status == "partial"
    assert res_amb.words[0].status == "uncertain"
    assert res_amb.words[1].status == "aligned"

    # Boundary bleed: middle "Quetzalcoatl" unverified AND trailing "발" matches far before "표" across garble
    # causing "발표"'s Viterbi span to swallow unrelated phonemes -> local verification downgrades it cleanly
    frames_bleed = (
        ["<pad>"] * 2
        + ["오", "오", "<pad>", "늘", "늘", "<pad>", "|", "<pad>"]
        + ["발", "<pad>", "가", "나", "다", "라", "마", "바", "사", "아", "표", "<pad>"]
        + ["<pad>"] * 10
    )
    _run_mock_align(
        monkeypatch,
        emitted_frames=frames_bleed,
        extra_vocab="오늘발표퀘찰코아틀쿠에트잘코아틀",
    )
    res_bleed = align_local(np.ones(32000), "오늘 Quetzalcoatl 발표")
    assert res_bleed.status == "partial"
    assert res_bleed.words[0].status == "aligned"
    assert res_bleed.words[1].status == "uncertain"
    assert res_bleed.words[2].status == "uncertain"
    assert res_bleed.words[2].start is None and res_bleed.words[2].end is None

    # Completely mismatched recording vs transcript -> full uncertain (never partial)
    frames_mismatch = ["<pad>"] * 2
    for ch in list("가나다라마바사아자차카타파하"):
        frames_mismatch.extend([ch, ch, "<pad>"])
    frames_mismatch.extend(["<pad>"] * (60 - len(frames_mismatch)))
    _run_mock_align(monkeypatch, emitted_frames=frames_mismatch, extra_vocab="오늘회의해요에이더블유에스")
    res_mismatch = align_local(np.ones(32000), "오늘 AWS 회의해요")
    assert res_mismatch.status == "uncertain"
    assert res_mismatch.words == []


def test_partial_prosody_preserves_uncertain_segment_and_40ms_guard_bit_exact():
    sr = 16000
    duration = 3.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float32)

    # Three voiced blocks with monotone pitch (200Hz):
    # [0.2..0.8] "하루만" (aligned, will emphasize), [0.9..1.4] "Zyzzyva" (uncertain, bit-exact!),
    # [1.5..2.3] "미뤄줘" (aligned, keep or rise/fall)
    for start_s, end_s in ((0.2, 0.8), (0.9, 1.4), (1.5, 2.3)):
        mask = (t >= start_s) & (t <= end_s)
        seg = (
            0.22 * np.sin(2 * np.pi * 200.0 * t[mask])
            + 0.09 * np.sin(2 * np.pi * 400.0 * t[mask])
            + 0.04 * np.sin(2 * np.pi * 600.0 * t[mask])
        )
        y[mask] = seg.astype(np.float32)

    pcm16_in = np.clip(np.round(y * 32768.0), -32768, 32767).astype("<i2")
    wav_in = audio_pipeline.wav_bytes(pcm16_in.tobytes())
    src_in = read_wav(wav_in)

    partial_alignment = AlignmentAnalysis(
        transcript="하루만 Zyzzyva 미뤄줘",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.2, end=0.8, confidence=0.95),
            AlignedWord(id="w1", text="Zyzzyva", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w2", text="미뤄줘", status="aligned", start=1.5, end=2.3, confidence=0.95),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="하루만", status="aligned", start=0.2, end=0.8,
                raw_start=0.2, raw_end=0.8, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="Zyzzyva", status="uncertain", raw_confidence=0.0,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="미뤄줘", status="aligned", start=1.5, end=2.3,
                raw_start=1.5, raw_end=2.3, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
        ],
        reason="일부 영문 발음을 확인하지 못해 해당 구간은 원본을 유지해요.",
    )
    frames = source_pitch(wav_in)
    result = synthesize_and_verify_prosody(
        wav_in, partial_alignment, frames, tone="부드럽게", purpose="기한 연장 부탁"
    )

    assert result.status == "partial"
    assert result.audio_changed is True
    assert result.word_plans[0].applied is True
    assert result.word_plans[1].action == "keep" and result.word_plans[1].applied is False

    out_samples = read_wav(base64.b64decode(result.wav_base64))
    # Entire uncertain region + 40ms guards on both adjacent aligned edges [0.76..1.54] stay bit-exact
    guard_start = int(0.76 * sr)
    guard_end = int(1.54 * sr)
    assert np.array_equal(out_samples[guard_start:guard_end], src_in[guard_start:guard_end])


def test_word_and_sentence_diagnostics_populated_across_statuses():
    raw = _two_word_harmonic_wav(200.0)
    diag: dict = {}
    frames = source_pitch(raw, diagnostics=diag)
    raw_mask = diag.get("raw_voiced_mask")
    assert isinstance(raw_mask, list) and len(raw_mask) == len(frames)

    # 1) Partial / applied diagnostics include per-word F0 breakdown and counts
    partial_alignment = alignment(
        transcript="하루만 Xyz 미뤄줘",
        status="partial",
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.15, end=0.90, confidence=0.95),
            AlignedWord(id="w1", text="Xyz", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w2", text="미뤄줘", status="aligned", start=1.10, end=1.85, confidence=0.95),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="하루만", status="aligned", start=0.15, end=0.90,
                raw_start=0.15, raw_end=0.90, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="Xyz", status="uncertain", raw_confidence=None,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="미뤄줘", status="aligned", start=1.10, end=1.85,
                raw_start=1.10, raw_end=1.85, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
        ],
    )
    res = synthesize_and_verify_prosody(
        raw, partial_alignment, frames, tone="부드럽게", purpose="기한 연장 부탁", raw_voiced_mask=raw_mask
    )
    assert res.diagnostics is not None
    assert res.diagnostics.total_word_count == 3
    assert res.diagnostics.aligned_word_count == 2
    assert res.diagnostics.denominator_word_count == 2
    assert res.diagnostics.passed_word_count == 2
    assert len(res.diagnostics.words) == 3
    w0, w1, _ = res.diagnostics.words
    assert w0.total_f0_frames >= w0.valid_f0_frames > 10
    assert (
        w0.valid_f0_frames
        + w0.excluded_low_energy
        + w0.excluded_unvoiced
        + w0.excluded_low_confidence
        + w0.excluded_jump
        == w0.total_f0_frames
    )
    assert w1.outcome == "kept_uncertain"
    assert w1.f0_measured is False
    assert w1.total_f0_frames is None
    assert w1.alignment_confidence is None

    # 2) Uncertain alignment preserves diagnostics per word as unmeasured (None)
    uncertain_align = alignment(status="uncertain", transcript="제 이름은 김입니다", words=[])
    uncertain_res = synthesize_and_verify_prosody(raw, uncertain_align, frames, raw_voiced_mask=raw_mask)
    assert uncertain_res.status == "uncertain"
    assert uncertain_res.diagnostics is not None
    assert uncertain_res.diagnostics.decision_code == "alignment_uncertain"
    assert [w.text for w in uncertain_res.diagnostics.words] == ["제", "이름은", "김입니다"]
    assert all(w.f0_measured is False and w.total_f0_frames is None for w in uncertain_res.diagnostics.words)


def test_short_word_single_ctc_spike_expands_to_acoustic_vowel_without_bleeding(monkeypatch):
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from app import alignment as alignment_mod

    sr = 16000
    duration = 1.2
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float32)
    # Burst 1: "제" [0.20..0.34s] (140ms), Silence: [0.34..0.52s], Burst 2: "이름은" [0.52..1.00s]
    for s_s, e_s in ((0.20, 0.34), (0.52, 1.00)):
        mask = (t >= s_s) & (t <= e_s)
        y[mask] = (0.3 * np.sin(2 * np.pi * 190.0 * t[mask])).astype(np.float32)

    n_frames = 59
    emitted = ["<pad>"] * n_frames
    emitted[10] = "제"  # 20ms CTC spike around ~0.20s inside [0.20..0.34s]
    emitted[20] = "|"
    emitted[26] = "이"
    emitted[34] = "름"
    emitted[42] = "은"

    vocab = {"<pad>": 0, "|": 1, "제": 2, "이": 3, "름": 4, "은": 5}
    scores = np.full((n_frames, len(vocab)), -6.0, dtype=np.float64)
    for idx, sym in enumerate(emitted):
        scores[idx, vocab[sym]] = -0.01

    class FakeArray:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float64)
        def __getitem__(self, item):
            return FakeArray(self.arr[item])
        def argmax(self, dim=-1):
            return np.argmax(self.arr, axis=dim)
        def cpu(self):
            return self
        def numpy(self):
            return self.arr

    class FakeTokenizer:
        pad_token_id = 0
        word_delimiter_token_id = 1
        def get_vocab(self):
            return vocab

    class FakeProcessor:
        tokenizer = FakeTokenizer()
        def __call__(self, audio_arr, sampling_rate=16000, return_tensors="pt"):
            return {"input_values": audio_arr}
        def batch_decode(self, ids):
            return ["제 이름은"]

    class FakeModel:
        # 5 * 2^6 = 320 samples/frame (20ms), matching wav2vec2 stride
        config = SimpleNamespace(conv_kernel=[10, 3, 3, 3, 3, 2, 2], conv_stride=[5, 2, 2, 2, 2, 2, 2])
        def __call__(self, **inputs):
            return SimpleNamespace(logits=FakeArray(scores[None, ...]))

    def fake_log_softmax(tensor, dim=-1):
        arr = tensor.arr
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        out = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return FakeArray(out)

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-dir")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(Tensor=type("Tensor", (), {}), inference_mode=nullcontext, log_softmax=fake_log_softmax),
    )
    monkeypatch.setattr(alignment_mod, "load_alignment", lambda: ((Path("mock"), "a" * 40), FakeProcessor(), FakeModel()))

    res = align_local(y, "제 이름은")
    assert res.status == "candidate"
    w_je, w_name = res.words
    assert (w_je.end - w_je.start) >= 0.09
    assert w_je.end <= 0.37  # Does not bleed across silence valley into "이름은"
    assert w_name.start >= w_je.end


def test_short_word_f0_exempt_and_distinct_rejection_reasons():
    sr = 16000
    t = np.arange(2 * sr, dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # Short aligned "제" [0.05..0.08s] with 3 frames (not pitch-adjustable) + clear monotone words 1 & 2
    for s0, s1 in ((0.05, 0.08), (0.30, 0.90), (1.10, 1.85)):
        m = (t >= s0) & (t <= s1)
        y[m] = (0.65 * np.sin(2 * np.pi * 180.0 * t[m]) + 0.25 * np.sin(2 * np.pi * 360.0 * t[m])) * 12000.0
    raw = audio_pipeline.wav_bytes(y.astype("<i2").tobytes())
    diag: dict = {}
    frames = source_pitch(raw, diagnostics=diag)
    aligned = alignment(
        transcript="제 직업은 개발자입니다",
        status="candidate",
        words=[
            AlignedWord(id="w0", text="제", start=0.05, end=0.08, confidence=0.92),
            AlignedWord(id="w1", text="직업은", start=0.30, end=0.90, confidence=0.95),
            AlignedWord(id="w2", text="개발자입니다", start=1.10, end=1.85, confidence=0.95),
        ],
    )
    res = synthesize_and_verify_prosody(raw, aligned, frames, raw_voiced_mask=diag.get("raw_voiced_mask"))
    assert res.status == "applied"
    assert res.diagnostics is not None
    assert res.diagnostics.excluded_short_word_count == 1
    assert res.diagnostics.denominator_word_count == 2
    assert res.diagnostics.passed_word_count == 2
    assert res.diagnostics.words[0].reason_code == "kept_short_unadjustable_f0"

    # Low alignment confidence vs F0 insufficiency must yield distinct codes & reasons
    low_conf = alignment(
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", start=0.30, end=0.90, confidence=0.45),
            AlignedWord(id="w1", text="미뤄줘", start=1.10, end=1.85, confidence=0.45),
        ],
    )
    low_conf_res = synthesize_and_verify_prosody(raw, low_conf, frames)
    assert low_conf_res.status == "uncertain"
    assert low_conf_res.diagnostics.decision_code == "alignment_low_confidence"
    assert "정렬 음향 점수" in low_conf_res.reason

    no_f0_align = alignment(
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", start=0.10, end=0.25, confidence=0.92),
            AlignedWord(id="w1", text="미뤄줘", start=0.92, end=1.08, confidence=0.92),
        ],
    )
    no_f0_res = synthesize_and_verify_prosody(raw, no_f0_align, frames)
    assert no_f0_res.status == "uncertain"
    assert no_f0_res.diagnostics.decision_code == "f0_insufficient_words"
    assert "유효 음정(F0)" in no_f0_res.reason


def test_partial_verification_rollback_keeps_surviving_word(monkeypatch):
    raw = _two_word_harmonic_wav(200.0)
    frames = source_pitch(raw)
    aligned = alignment(
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", start=0.15, end=0.90, confidence=0.95),
            AlignedWord(id="w1", text="미뤄줘", start=1.10, end=1.85, confidence=0.95),
        ],
    )
    plans = [
        WordProsodyPlan(word_id="w0", text="하루만", action="emphasize", target_semitones=1.6, reason="강조"),
        WordProsodyPlan(word_id="w1", text="미뤄줘", action="fall_end", target_semitones=-1.5, reason="마무리"),
    ]
    real_source_pitch = prosody.source_pitch
    w1_idx = prosody._word_frame_indices(aligned.words[1], frames)

    calls = 0

    def corrupt_first_verify_w1(wav_bytes):
        nonlocal calls
        calls += 1
        measured = real_source_pitch(wav_bytes)
        if calls == 1:
            # Break w1 only on attempt 0 so rollback keeps w0 and reverts w1
            out = list(measured)
            for idx in w1_idx:
                out[idx] = out[idx].model_copy(update={"f0_hz": None, "voiced": False, "issue": "unvoiced"})
            return out
        return measured

    monkeypatch.setattr(prosody, "source_pitch", corrupt_first_verify_w1)
    res = synthesize_and_verify_prosody(raw, aligned, frames, custom_plans=plans)
    assert calls == 2
    assert res.status == "applied"
    assert res.audio_changed is True
    assert res.word_plans[0].applied is True
    assert res.word_plans[1].action == "keep" and res.word_plans[1].applied is False
    assert res.diagnostics.words[1].outcome == "reverted_verification_failed"
    assert res.diagnostics.words[1].reason_code == "synth_verify_output_frames"


def test_exact_path_low_confidence_word_downgrades_to_partial(monkeypatch):
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from app import alignment as alignment_mod

    emitted = (
        ["<pad>"] * 5
        + ["하", "하", "루", "루", "만", "만", "|"]
        + ["지", "금", "|"]
        + ["미", "미", "뤄", "뤄", "줘", "줘"]
        + ["<pad>"] * 10
    )
    chars = ["하", "루", "만", "지", "금", "미", "뤄", "줘"]
    vocab = {"<pad>": 0, "|": 1}
    for c in chars:
        vocab[c] = len(vocab)
    scores = np.full((len(emitted), len(vocab)), -6.0, dtype=np.float64)
    for t_i, sym in enumerate(emitted):
        # Weak ambiguous emission on middle word "지금" (< 0.65 confidence vs <pad>)
        if sym in {"지", "금"}:
            scores[t_i, 0] = -0.01
            scores[t_i, vocab[sym]] = -1.2
        else:
            scores[t_i, vocab[sym]] = -0.01

    class FakeArray:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float64)
        def __getitem__(self, item):
            return FakeArray(self.arr[item])
        def argmax(self, dim=-1):
            return np.argmax(self.arr, axis=dim)
        def cpu(self):
            return self
        def numpy(self):
            return self.arr

    class FakeTokenizer:
        pad_token_id = 0
        word_delimiter_token_id = 1
        def get_vocab(self):
            return vocab

    class FakeProcessor:
        tokenizer = FakeTokenizer()
        def __call__(self, y, sampling_rate=16000, return_tensors="pt"):
            return {"input_values": y}
        def batch_decode(self, ids):
            return ["하루만 지금 미뤄줘"]

    class FakeModel:
        # 5 * 2^6 = 320 samples/frame (20ms), matching wav2vec2 stride
        config = SimpleNamespace(conv_kernel=[10, 3, 3, 3, 3, 2, 2], conv_stride=[5, 2, 2, 2, 2, 2, 2])
        def __call__(self, **inputs):
            return SimpleNamespace(logits=FakeArray(scores[None, ...]))

    def fake_log_softmax(tensor, dim=-1):
        arr = tensor.arr
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        out = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return FakeArray(out)

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-dir")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(Tensor=type("Tensor", (), {}), inference_mode=nullcontext, log_softmax=fake_log_softmax),
    )
    monkeypatch.setattr(alignment_mod, "load_alignment", lambda: ((Path("mock"), "a" * 40), FakeProcessor(), FakeModel()))

    res = align_local(np.ones(32000), "하루만 지금 미뤄줘")
    assert res.status == "partial"
    assert res.words[0].status == "aligned"
    assert res.words[1].status == "uncertain"
    assert res.words[1].raw_confidence < 0.65
    assert res.words[1].diagnostic_code == "align_low_confidence"
    assert res.words[2].status == "aligned"


def test_long_pause_shortened_with_time_map_and_bit_exact_shifted_protected_segment():
    from app.time_scale import map_source_to_output

    sr = 16000
    duration = 3.5
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # w0: [0.15..0.65] "하루만", 1.10s pause [0.65..1.75], w1: [1.75..2.30] "오늘" (aligned keep),
    # w2: [2.35..2.70] "Xyz" (uncertain), w3: [2.75..3.35] "미뤄줘" (aligned)
    for s0, s1, f0 in ((0.15, 0.65, 190.0), (1.75, 2.30, 210.0), (2.35, 2.70, 200.0), (2.75, 3.35, 195.0)):
        m = (t >= s0) & (t <= s1)
        y[m] = (0.28 * np.sin(2 * np.pi * f0 * t[m]) + 0.10 * np.sin(2 * np.pi * 2 * f0 * t[m]))
    pcm_in = np.clip(np.round(y * 32768.0), -32768, 32767).astype("<i2")
    wav_in = audio_pipeline.wav_bytes(pcm_in.tobytes())
    src_samples = read_wav(wav_in)
    frames = source_pitch(wav_in)
    partial_align = alignment(
        transcript="하루만 오늘 Xyz 미뤄줘",
        duration_seconds=duration,
        status="partial",
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.15, end=0.65, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=1.75, end=2.30, confidence=0.95),
            AlignedWord(id="w2", text="Xyz", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w3", text="미뤄줘", status="aligned", start=2.75, end=3.35, confidence=0.95),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="하루만", status="aligned", start=0.15, end=0.65,
                raw_start=0.15, raw_end=0.65, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=1.75, end=2.30,
                raw_start=1.75, raw_end=2.30, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="Xyz", status="uncertain", raw_confidence=0.0,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="미뤄줘", status="aligned", start=2.75, end=3.35,
                raw_start=2.75, raw_end=3.35, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
        ],
    )
    res = synthesize_and_verify_prosody(
        wav_in, partial_align, frames, tone="부드럽게", purpose="기한 연장 부탁", shorten_pauses=True
    )
    assert res.status == "partial"
    assert res.audio_changed is True
    assert res.output_duration_seconds is not None and res.output_duration_seconds < duration - 0.3
    assert res.time_map is not None
    assert any(seg.kind == "pause_shortened" for seg in res.time_map)
    assert res.diagnostics.pauses_shortened == 1

    out_samples = read_wav(base64.b64decode(res.wav_base64))
    assert abs(len(out_samples) / sr - res.output_duration_seconds) < 1e-4

    # Protected uncertain word w2 ([2.35..2.70]) moved earlier cleanly and is bit-exact!
    shift_s0 = int(round(map_source_to_output(2.35, res.time_map) * sr))
    shift_s1 = int(round(map_source_to_output(2.70, res.time_map) * sr))
    src_s0 = int(round(2.35 * sr))
    src_s1 = int(round(2.70 * sr))
    assert np.array_equal(out_samples[shift_s0:shift_s1], src_samples[src_s0:src_s1])

    # Pause splice region must have zero click discontinuity
    pause_seg = next(seg for seg in res.time_map if seg.kind == "pause_shortened")
    p0 = max(1, int(pause_seg.output_start * sr) - 160)
    p1 = min(len(out_samples), int(pause_seg.output_end * sr) + 160)
    assert float(np.max(np.abs(np.diff(out_samples[p0:p1])))) < 0.01


def test_natural_sentence_pause_and_quiet_fricative_are_preserved():
    from app.time_scale import plan_pause_edits

    sr = 16000
    duration = 3.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    for s0, s1 in ((0.15, 0.70), (1.55, 2.20)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.25 * np.sin(2 * np.pi * 190.0 * t[m])
    # Inject quiet 3500Hz fricative tail throughout [0.70..1.55]
    m_fric = (t >= 0.70) & (t <= 1.55)
    y[m_fric] += 0.008 * np.sin(2 * np.pi * 3500.0 * t[m_fric])
    wav_fric = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    frames_fric = source_pitch(wav_fric)
    align_sentence = alignment(
        transcript="개발자입니다. 안녕하세요",
        duration_seconds=duration,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="개발자입니다.", status="aligned", start=0.15, end=0.70, confidence=0.95),
            AlignedWord(id="w1", text="안녕하세요", status="aligned", start=1.55, end=2.20, confidence=0.95),
        ],
    )
    # 0.85s sentence-boundary pause (< 1.10s) AND fricative gap -> both kept!
    assert plan_pause_edits(read_wav(wav_fric), align_sentence, frames_fric) == []

    # Even for intra-sentence gap >= 0.70s, quiet HF fricative protects it from trimming
    align_intra = alignment(
        transcript="제가 설명",
        duration_seconds=duration,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="제가", status="aligned", start=0.15, end=0.70, confidence=0.95),
            AlignedWord(id="w1", text="설명", status="aligned", start=1.55, end=2.20, confidence=0.95),
        ],
    )
    assert plan_pause_edits(read_wav(wav_fric), align_intra, frames_fric) == []

    # Output clamp guard keeps audio >= 1.0s even with large pauses in short total recording
    y_short = np.zeros(int(1.6 * sr), dtype=np.float64)
    for s0, s1 in ((0.05, 0.30), (1.15, 1.55)):
        m = (np.arange(len(y_short)) / sr >= s0) & (np.arange(len(y_short)) / sr <= s1)
        y_short[m] = 0.3 * np.sin(2 * np.pi * 200.0 * (np.arange(len(y_short))[m] / sr))
    wav_short = audio_pipeline.wav_bytes(np.clip(y_short * 32768.0, -32768, 32767).astype("<i2").tobytes())
    edits_short = plan_pause_edits(
        read_wav(wav_short),
        alignment(
            transcript="제가 설명",
            duration_seconds=1.6,
            status="candidate",
            words=[
                AlignedWord(id="w0", text="제가", status="aligned", start=0.05, end=0.30, confidence=0.95),
                AlignedWord(id="w1", text="설명", status="aligned", start=1.15, end=1.55, confidence=0.95),
            ],
        ),
        source_pitch(wav_short),
    )
    total_removed = sum(e.removed_samples for e in edits_short)
    assert (len(y_short) - total_removed) / sr >= 1.05


def test_stretched_pronunciation_shortened_preserving_f0_and_protected_segments():
    import math
    from app.time_scale import map_source_to_output

    sr = 16000
    duration = 3.6
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # w0: "오늘은" [0.15..0.55] (133ms/syl, kept), w1: "설명을" [0.65..2.30] (1.65s / 3 syl = 550ms/syl -> stretched!),
    # w2: "Zyzzyva" (uncertain) [2.40..2.75], w3: "드릴게요" [2.85..3.45] (150ms/syl)
    for s0, s1, f0 in ((0.15, 0.55, 200.0), (0.65, 2.30, 190.0), (2.40, 2.75, 205.0), (2.85, 3.45, 195.0)):
        m = (t >= s0) & (t <= s1)
        sig = (
            0.28 * np.sin(2 * np.pi * f0 * t[m])
            + 0.11 * np.sin(2 * np.pi * 2 * f0 * t[m])
            + 0.05 * np.sin(2 * np.pi * 3 * f0 * t[m])
        )
        # Smooth fade at burst ends so word boundaries have natural envelopes
        fade = min(240, len(sig) // 6)
        env = np.ones_like(sig)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        y[m] = sig * env
    pcm_in = np.clip(np.round(y * 32768.0), -32768, 32767).astype("<i2")
    wav_in = audio_pipeline.wav_bytes(pcm_in.tobytes())
    src_samples = read_wav(wav_in)
    frames = source_pitch(wav_in)
    partial_align = alignment(
        transcript="오늘은 설명을 Zyzzyva 드릴게요",
        duration_seconds=duration,
        status="partial",
        words=[
            AlignedWord(id="w0", text="오늘은", status="aligned", start=0.15, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="설명을", status="aligned", start=0.65, end=2.30, confidence=0.95),
            AlignedWord(id="w2", text="Zyzzyva", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w3", text="드릴게요", status="aligned", start=2.85, end=3.45, confidence=0.95),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="오늘은", status="aligned", start=0.15, end=0.55,
                raw_start=0.15, raw_end=0.55, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="설명을", status="aligned", start=0.65, end=2.30,
                raw_start=0.65, raw_end=2.30, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="Zyzzyva", status="uncertain", raw_confidence=0.0,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="드릴게요", status="aligned", start=2.85, end=3.45,
                raw_start=2.85, raw_end=3.45, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
        ],
    )
    res = synthesize_and_verify_prosody(
        wav_in, partial_align, frames, adjust_tempo=True, shorten_pauses=False
    )
    assert res.status == "partial"
    assert res.audio_changed is True
    assert res.resynthesis_method == "td-psola-tsm-v1"
    assert res.output_duration_seconds is not None and res.output_duration_seconds < duration - 0.15
    assert res.diagnostics.tempo_adjusted_words == 1
    assert res.diagnostics.words[1].tempo_applied is True
    assert res.diagnostics.words[1].tempo_rate >= 1.12

    out_samples = read_wav(base64.b64decode(res.wav_base64))
    # Pitch preserved within 0.5st inside shortened stretched word
    pre_f0 = [float(f.f0_hz) for f in frames if 0.65 <= f.time <= 2.30 and f.voiced and f.f0_hz is not None]
    out_s = res.word_plans[1].output_start
    out_e = res.word_plans[1].output_end
    post_f0 = [
        float(f.f0_hz)
        for f in res.output_f0
        if out_s <= f.time <= out_e and f.voiced and f.f0_hz is not None
    ]
    assert len(post_f0) >= 10
    assert abs(12.0 * math.log2(float(np.mean(post_f0)) / float(np.mean(pre_f0)))) < 0.5

    # Boundary continuity across TSM region edges
    p0 = max(1, int(out_s * sr) - 16)
    p1 = min(len(out_samples), int(out_e * sr) + 16)
    assert float(np.max(np.abs(np.diff(out_samples[p0:p1])))) < 0.15

    # Protected uncertain word w2 [2.40..2.75] moved cleanly and stayed bit-exact
    shift_u0 = int(round(map_source_to_output(2.40, res.time_map) * sr))
    shift_u1 = int(round(map_source_to_output(2.75, res.time_map) * sr))
    assert np.array_equal(out_samples[shift_u0:shift_u1], src_samples[int(2.40 * sr) : int(2.75 * sr)])


def test_uniformly_slow_speaker_and_focus_keyword_not_tempo_shortened():
    from app.time_scale import plan_tempo_edits

    sr = 16000
    duration = 3.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # All words ~340ms/syl (uniformly slow, not disproportionately dragged)
    for s0, s1 in ((0.15, 0.83), (0.95, 1.63), (1.75, 2.43)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.25 * np.sin(2 * np.pi * 185.0 * t[m]) + 0.08 * np.sin(2 * np.pi * 370.0 * t[m])
    wav_slow = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    slow_align = alignment(
        transcript="오늘 설명 진행",
        duration_seconds=duration,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="오늘", status="aligned", start=0.15, end=0.83, confidence=0.95),
            AlignedWord(id="w1", text="설명", status="aligned", start=0.95, end=1.63, confidence=0.95),
            AlignedWord(id="w2", text="진행", status="aligned", start=1.75, end=2.43, confidence=0.95),
        ],
    )
    assert (
        plan_tempo_edits(
            read_wav(wav_slow),
            slow_align,
            source_pitch(wav_slow),
            prosody._FOCUS_KEYWORDS,
            prosody._GREETING_OR_EXCLAMATION_STEMS,
        )
        == []
    )

    # Focus keyword ("하루만") long emphasis must NOT be stripped
    y_focus = np.zeros(int(3.0 * sr), dtype=np.float64)
    t2 = np.arange(len(y_focus), dtype=np.float64) / sr
    for s0, s1 in ((0.10, 1.80), (1.90, 2.25), (2.35, 2.75)):
        m = (t2 >= s0) & (t2 <= s1)
        y_focus[m] = 0.28 * np.sin(2 * np.pi * 190.0 * t2[m]) + 0.09 * np.sin(2 * np.pi * 380.0 * t2[m])
    wav_focus = audio_pipeline.wav_bytes(np.clip(y_focus * 32768.0, -32768, 32767).astype("<i2").tobytes())
    focus_align = alignment(
        transcript="하루만 설명 진행",
        duration_seconds=3.0,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.10, end=1.80, confidence=0.95),
            AlignedWord(id="w1", text="설명", status="aligned", start=1.90, end=2.25, confidence=0.95),
            AlignedWord(id="w2", text="진행", status="aligned", start=2.35, end=2.75, confidence=0.95),
        ],
    )
    assert (
        plan_tempo_edits(
            read_wav(wav_focus),
            focus_align,
            source_pitch(wav_focus),
            prosody._FOCUS_KEYWORDS,
            prosody._GREETING_OR_EXCLAMATION_STEMS,
        )
        == []
    )


def test_rushed_polysyllabic_word_relaxed_and_manual_pitch_shift_regression():
    import math
    from app.voice import shift_voice

    sr = 16000
    duration = 2.6
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # w2: "개발자입니다" 0.40s / 5 syl = 80ms/syl (<= 115ms/syl -> gentle relaxation rate < 1.0)
    for s0, s1 in ((0.15, 0.70), (0.80, 1.35), (1.45, 1.85)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.26 * np.sin(2 * np.pi * 200.0 * t[m]) + 0.10 * np.sin(2 * np.pi * 400.0 * t[m])
    wav_in = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    frames = source_pitch(wav_in)
    rushed_align = alignment(
        transcript="저는 요즘 개발자입니다",
        duration_seconds=duration,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="저는", status="aligned", start=0.15, end=0.70, confidence=0.95),
            AlignedWord(id="w1", text="요즘", status="aligned", start=0.80, end=1.35, confidence=0.95),
            AlignedWord(id="w2", text="개발자입니다", status="aligned", start=1.45, end=1.85, confidence=0.95),
        ],
    )
    res = synthesize_and_verify_prosody(wav_in, rushed_align, frames, adjust_tempo=True)
    assert res.status == "applied"
    assert res.audio_changed is True
    assert res.output_duration_seconds is not None and duration < res.output_duration_seconds <= 20.0
    assert res.diagnostics.words[2].tempo_applied is True
    assert res.diagnostics.words[2].tempo_rate < 1.0

    # Manual pitch shifting regression: 0 preserves bytes; +2 shifts pitch preserving length
    unchanged = shift_voice(wav_in, 0)
    assert base64.b64decode(unchanged["wav_base64"]) == wav_in
    shifted = shift_voice(wav_in, 2)
    shifted_wav = base64.b64decode(shifted["wav_base64"])
    assert len(read_wav(shifted_wav)) == len(read_wav(wav_in))
    shifted_f0 = [float(f.f0_hz) for f in source_pitch(shifted_wav) if f.voiced and f.f0_hz is not None]
    src_f0_hz = [float(f.f0_hz) for f in frames if f.voiced and f.f0_hz is not None]
    assert abs(12.0 * math.log2(float(np.median(shifted_f0)) / float(np.median(src_f0_hz))) - 2.0) < 0.6


def test_align_local_cuda_tensor_decoded_without_type_error_on_exact_and_partial(monkeypatch):
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from types import SimpleNamespace
    from app import alignment as alignment_mod

    vocab = {ch: idx + 2 for idx, ch in enumerate(["오", "늘", "아", "내", "일"])}
    vocab["<pad>"] = 0
    vocab["|"] = 1

    class FakeCudaTensor:
        def __init__(self, arr, *, on_cuda=True):
            self.arr = np.asarray(arr, dtype=np.float64)
            self.on_cuda = on_cuda

        def __getitem__(self, item):
            return FakeCudaTensor(self.arr[item], on_cuda=self.on_cuda)

        def argmax(self, dim=-1):
            return FakeCudaTensor(np.argmax(self.arr, axis=dim), on_cuda=self.on_cuda)

        def __array__(self, dtype=None, copy=None):
            if self.on_cuda:
                raise TypeError(
                    "can't convert cuda:0 device type tensor to numpy. "
                    "Use Tensor.cpu() to copy the tensor to host memory first."
                )
            return self.arr

        def detach(self):
            return self

        def cpu(self):
            return FakeCudaTensor(self.arr, on_cuda=False)

        def numpy(self):
            if self.on_cuda:
                raise TypeError(
                    "can't convert cuda:0 device type tensor to numpy. "
                    "Use Tensor.cpu() to copy the tensor to host memory first."
                )
            return self.arr

        def float(self):
            return self

        def to(self, *args, **kwargs):
            return self

    class FakeTokenizer:
        pad_token_id = 0
        word_delimiter_token_id = 1

        def get_vocab(self):
            return vocab

    def _run_case(transcript: str, emissions: list[str], greedy_decoded: str):
        scores = np.full((len(emissions), len(vocab)), -6.0, dtype=np.float64)
        for t, sym in enumerate(emissions):
            scores[t, vocab[sym]] = -0.01

        class FakeProc:
            tokenizer = FakeTokenizer()

            def __call__(self, y, sampling_rate=16000, return_tensors="pt"):
                return {"input_values": FakeCudaTensor(y)}

            def batch_decode(self, ids):
                # Also verify no CUDA tensor reaches batch_decode directly
                assert not isinstance(ids, FakeCudaTensor)
                return [greedy_decoded]

        class FakeModel:
            device = "cuda:0"
            dtype = "float16"
            config = SimpleNamespace(conv_kernel=[10, 3, 3], conv_stride=[5, 2, 2])

            def __call__(self, **inputs):
                return SimpleNamespace(logits=FakeCudaTensor(scores[None, ...]))

        def fake_log_softmax(tensor, dim=-1):
            arr = tensor.arr
            shifted = arr - np.max(arr, axis=dim, keepdims=True)
            return FakeCudaTensor(shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True)))

        monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-cuda")
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(
                Tensor=FakeCudaTensor,
                inference_mode=nullcontext,
                log_softmax=fake_log_softmax,
            ),
        )
        monkeypatch.setattr(
            alignment_mod,
            "load_alignment",
            lambda: ((Path("mock"), "a" * 40), FakeProc(), FakeModel()),
        )
        y = np.full(16000, 0.01, dtype=np.float32)
        return alignment_mod.align_local(y, transcript)

    res_exact = _run_case(
        "오늘 내일",
        ["<pad>", "오", "오", "늘", "|", "내", "내", "일", "<pad>", "<pad>"],
        "오늘내일",
    )
    assert res_exact.status == "candidate"
    assert [w.status for w in res_exact.words] == ["aligned", "aligned"]

    res_partial = _run_case(
        "오늘 Zyzzyva 내일",
        ["<pad>", "오", "늘", "|", "아", "|", "내", "일", "<pad>", "<pad>"],
        "오늘아내일",
    )
    assert res_partial.status == "partial"
    assert res_partial.words[1].status == "uncertain"


def test_align_local_error_classification_and_safe_logging(monkeypatch, caplog):
    import logging
    from app import alignment as alignment_mod

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-dir")
    y = np.zeros(16000, dtype=np.float32)
    secret_transcript = "김비밀민감문장"

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        monkeypatch.setattr(
            alignment_mod,
            "load_alignment",
            lambda: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'scipy'", name="scipy")),
        )
        dep_res = alignment_mod.align_local(y, secret_transcript)
        assert dep_res.status == "failed"
        assert dep_res.error_code == "dependency_missing"
        assert "/secret" not in dep_res.reason and "Traceback" not in dep_res.reason

        monkeypatch.setattr(
            alignment_mod,
            "load_alignment",
            lambda: (_ for _ in ()).throw(TypeError("can't convert cuda:0 path=/secret/file.py")),
        )
        exec_res = alignment_mod.align_local(y, secret_transcript)
        assert exec_res.status == "failed"
        assert exec_res.error_code == "model_execution_error"
        assert "cuda:0" not in exec_res.reason and "/secret" not in exec_res.reason

        monkeypatch.setattr(
            alignment_mod,
            "load_alignment",
            lambda: (_ for _ in ()).throw(alignment_mod.AlignmentUncertain("발음 확인 불가")),
        )
        unc_res = alignment_mod.align_local(y, secret_transcript)
        assert unc_res.status == "uncertain"
        assert unc_res.error_code == "alignment_uncertain"

    log_blob = "\n".join(r.getMessage() for r in caplog.records)
    assert "alignment_dependency_missing" in log_blob
    assert "module=scipy" in log_blob
    assert "alignment_model_execution_error" in log_blob
    assert "exc_type=TypeError" in log_blob
    assert secret_transcript not in log_blob
    assert "/secret/file.py" not in log_blob

    # Offline end-to-end diagnostics keep overall source_f0 intact and mark words unmeasured
    wav_in = _two_word_harmonic_wav(200.0)
    frames = source_pitch(wav_in)
    exec_res_2s = exec_res.model_copy(update={"duration_seconds": len(read_wav(wav_in)) / 16000})
    analyzed = synthesize_and_verify_prosody(wav_in, exec_res_2s, frames)
    assert analyzed.status == "failed"
    assert analyzed.source_f0 == frames
    assert analyzed.diagnostics is not None
    assert analyzed.diagnostics.decision_code == "alignment_model_error"
    assert analyzed.diagnostics.words
    for wd in analyzed.diagnostics.words:
        assert wd.f0_measured is False
        assert wd.total_f0_frames is None
        assert wd.voiced_frames is None
        assert wd.valid_f0_frames is None
        assert wd.alignment_confidence is None

    # Contrast with an aligned word having genuinely 0 measured voiced frames
    zero_frames = [
        PitchFrame(time=f.time, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced")
        for f in frames
    ]
    zero_frames[0] = PitchFrame(time=0.0, f0_hz=200.0, voiced=True, confidence=0.9)
    # 12 global voiced frames outside w1 to pass global_f0 >= 10 check
    for k in range(1, 12):
        zero_frames[k] = PitchFrame(time=k * 0.01, f0_hz=200.0, voiced=True, confidence=0.9)
    aligned_zero = alignment(
        transcript="하루만 미뤄줘",
        duration_seconds=len(frames) * 0.01 - 0.01,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.0, end=0.5, confidence=0.9),
            AlignedWord(id="w1", text="미뤄줘", status="aligned", start=0.6, end=1.0, confidence=0.9),
        ],
    )
    res_zero = synthesize_and_verify_prosody(wav_in, aligned_zero, zero_frames)
    assert res_zero.diagnostics is not None
    w1_diag = res_zero.diagnostics.words[1]
    assert w1_diag.f0_measured is True
    assert w1_diag.total_f0_frames > 0
    assert w1_diag.voiced_frames == 0
    assert w1_diag.valid_f0_frames == 0


def test_audit_short_word_exemption_adjacent_boundary_split_and_partial_rollback():
    from app import alignment as alignment_mod

    # 1) Collapsed 40ms span on a multi-syllable word ("안녕하세요") must NOT be exempted
    frames = [
        PitchFrame(time=round(i * 0.01, 2), f0_hz=200.0, voiced=True, confidence=0.9)
        for i in range(101)
    ]
    collapsed = AlignedWord(
        id="w0", text="안녕하세요", status="aligned", start=0.20, end=0.24, confidence=0.9, local_similarity=0.9
    )
    assert prosody._is_short_f0_exempt_word(collapsed, frames) is False

    # Genuine single-syllable word ("제") CAN be short-exempted when span < 5 voiced frames
    short_ok = AlignedWord(
        id="w0", text="제", status="aligned", start=0.20, end=0.23, confidence=0.9, local_similarity=0.9
    )
    assert prosody._is_short_f0_exempt_word(short_ok, frames) is True

    # 2) Adjacent word acoustic refinement never overlaps across valley boundaries
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    y = np.zeros_like(t)
    # Continuous energy across [0.20..0.45] with shallow dip near 0.32
    m = (t >= 0.20) & (t <= 0.45)
    y[m] = (0.30 * np.sin(2 * np.pi * 190.0 * t[m])).astype(np.float32)
    y[(t >= 0.31) & (t <= 0.33)] *= 0.25
    refined = alignment_mod._refine_word_spans_with_acoustics(
        y, [(0.25, 0.27), (0.37, 0.39)], ["aligned", "aligned"], [], 1.0, sr=sr
    )
    assert refined[0] is not None and refined[1] is not None
    assert refined[0][1] <= refined[1][0]

    # 3) Partial rollback keeps original planned_action in WordDiagnostic
    wav_in = _two_word_harmonic_wav(195.0)
    src_frames = source_pitch(wav_in)
    al = alignment(
        transcript="하루만 미뤄줘",
        duration_seconds=len(src_frames) * 0.01 - 0.01,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.10, end=0.70, confidence=0.92),
            AlignedWord(id="w1", text="미뤄줘", status="aligned", start=0.80, end=1.40, confidence=0.92),
        ],
    )
    custom = [
        WordProsodyPlan(word_id="w0", text="하루만", action="emphasize", target_semitones=1.6, target_slope_st_per_sec=1.2, reason="강조"),
        WordProsodyPlan(word_id="w1", text="미뤄줘", action="fall_end", target_semitones=-1.5, target_slope_st_per_sec=-3.5, reason="마무리"),
    ]
    # Mock _td_psola_segment to corrupt w1 only, triggering single-retry partial rollback of w1
    orig_td = prosody._td_psola_segment
    calls = {"n": 0}

    def bad_second(y_seg, f0_s, f0_t, sr=16000):
        calls["n"] += 1
        if calls["n"] == 2:
            return y_seg.copy()
        return orig_td(y_seg, f0_s, f0_t, sr=sr)

    prosody._td_psola_segment = bad_second
    try:
        res = synthesize_and_verify_prosody(wav_in, al, src_frames, custom_plans=custom)
    finally:
        prosody._td_psola_segment = orig_td
    assert res.status == "applied"
    assert res.word_plans is not None
    assert res.word_plans[0].applied is True
    assert res.word_plans[1].action == "keep" and res.word_plans[1].applied is False
    w1_diag = res.diagnostics.words[1]
    assert w1_diag.outcome == "reverted_verification_failed"
    assert w1_diag.planned_action == "fall_end"


def test_audit_slow_speaker_emphasis_consecutive_uncertain_and_toggles_off():
    from app.time_scale import apply_time_edits, plan_tempo_edits

    sr = 16000
    duration = 4.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # Uniformly slow speaker: 550ms/syl across all 3 words
    for s0, s1 in ((0.10, 1.20), (1.35, 2.45), (2.60, 3.70)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.25 * np.sin(2 * np.pi * 185.0 * t[m]) + 0.08 * np.sin(2 * np.pi * 370.0 * t[m])
    wav_slow = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    slow_align = alignment(
        transcript="오늘 설명 진행",
        duration_seconds=duration,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="오늘", status="aligned", start=0.10, end=1.20, confidence=0.95),
            AlignedWord(id="w1", text="설명", status="aligned", start=1.35, end=2.45, confidence=0.95),
            AlignedWord(id="w2", text="진행", status="aligned", start=2.60, end=3.70, confidence=0.95),
        ],
    )
    assert (
        plan_tempo_edits(
            read_wav(wav_slow),
            slow_align,
            source_pitch(wav_slow),
            prosody._FOCUS_KEYWORDS,
            prosody._GREETING_OR_EXCLAMATION_STEMS,
        )
        == []
    )

    # Toggles OFF completely exclude pause/tempo transforms even when a long pause & stretched word exist
    y_mix = np.zeros_like(t, dtype=np.float64)
    for s0, s1 in ((0.10, 0.50), (1.50, 3.10), (3.25, 3.75)):
        m = (t >= s0) & (t <= s1)
        y_mix[m] = 0.26 * np.sin(2 * np.pi * 190.0 * t[m]) + 0.08 * np.sin(2 * np.pi * 380.0 * t[m])
    wav_mix = audio_pipeline.wav_bytes(np.clip(y_mix * 32768.0, -32768, 32767).astype("<i2").tobytes())
    frames_mix = source_pitch(wav_mix)
    mix_align = alignment(
        transcript="오늘은 설명을 진행할게요",
        duration_seconds=duration,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="오늘은", status="aligned", start=0.10, end=0.50, confidence=0.95),
            AlignedWord(id="w1", text="설명을", status="aligned", start=1.50, end=3.10, confidence=0.95),
            AlignedWord(id="w2", text="진행할게요", status="aligned", start=3.25, end=3.75, confidence=0.95),
        ],
    )
    no_time = synthesize_and_verify_prosody(
        wav_mix, mix_align, frames_mix, shorten_pauses=False, adjust_tempo=False
    )
    assert no_time.time_map is None
    assert no_time.output_duration_seconds is None
    assert no_time.diagnostics.pauses_shortened == 0
    assert no_time.diagnostics.tempo_adjusted_words == 0

    # Consecutive uncertain words all stay protected_uncertain in one enclosing verbatim slice
    consec_align = alignment(
        transcript="오늘은 Xyz Abc 진행할게요",
        duration_seconds=duration,
        status="partial",
        words=[
            AlignedWord(id="w0", text="오늘은", status="aligned", start=0.10, end=0.50, confidence=0.95),
            AlignedWord(id="w1", text="Xyz", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w2", text="Abc", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w3", text="진행할게요", status="aligned", start=3.25, end=3.75, confidence=0.95),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="오늘은", status="aligned", start=0.10, end=0.50,
                raw_start=0.10, raw_end=0.50, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="Xyz", status="uncertain", raw_confidence=None,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="Abc", status="uncertain", raw_confidence=0.0,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="진행할게요", status="aligned", start=3.25, end=3.75,
                raw_start=3.25, raw_end=3.75, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
        ],
    )
    _y_out, segs, _bounds = apply_time_edits(read_wav(wav_mix), consec_align, frames_mix, [], [])
    prot = [s for s in segs if s.kind == "protected_uncertain"]
    assert len(prot) == 1
    assert abs(prot[0].source_start - 0.50) < 1e-4
    assert abs(prot[0].source_end - 3.25) < 1e-4


def _setup_mock_wav2vec2_aligner(
    monkeypatch,
    *,
    emitted_frames: list[str],
    greedy_text: str,
    extra_vocab: str = "",
    weak_symbols: set[str] | None = None,
):
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from app import alignment as alignment_mod

    chars = list(dict.fromkeys([c for c in emitted_frames if c not in {"<pad>", "|"}] + list(extra_vocab)))
    vocab = {"<pad>": 0, "|": 1}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    scores = np.full((len(emitted_frames), len(vocab)), -6.0, dtype=np.float64)
    for t_i, sym in enumerate(emitted_frames):
        if weak_symbols and sym in weak_symbols:
            scores[t_i, 0] = -0.05
            scores[t_i, vocab[sym]] = -1.4
        else:
            scores[t_i, vocab[sym]] = -0.01

    class FakeArray:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.float64)

        def __getitem__(self, item):
            return FakeArray(self.arr[item])

        def argmax(self, dim=-1):
            return np.argmax(self.arr, axis=dim)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class FakeTokenizer:
        pad_token_id = 0
        word_delimiter_token_id = 1

        def get_vocab(self):
            return vocab

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def __call__(self, audio_arr, sampling_rate=16000, return_tensors="pt"):
            return {"input_values": audio_arr}

        def batch_decode(self, ids):
            return [greedy_text]

    class FakeModel:
        # 5 * 2^6 = 320 samples/frame (20ms), matching wav2vec2 stride
        config = SimpleNamespace(
            conv_kernel=[10, 3, 3, 3, 3, 2, 2],
            conv_stride=[5, 2, 2, 2, 2, 2, 2],
        )

        def __call__(self, **inputs):
            return SimpleNamespace(logits=FakeArray(scores[None, ...]))

    def fake_log_softmax(tensor, dim=-1):
        arr = tensor.arr
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        out = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return FakeArray(out)

    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", "mock-dir")
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=type("Tensor", (), {}),
            inference_mode=nullcontext,
            log_softmax=fake_log_softmax,
        ),
    )
    monkeypatch.setattr(
        alignment_mod,
        "load_alignment",
        lambda: ((Path("mock"), "a" * 40), FakeProcessor(), FakeModel()),
    )


def test_independent_partial_preserves_strong_anchors_below_50_percent_and_protects_uncertain(monkeypatch):
    sr = 16000
    duration = 4.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # w0 ("제"): silent/low energy at [0.20..0.22s]; w1 ("직업은"): [0.50..0.90s]; w2 ("IT"): [1.06..1.46s];
    # w3..w8 unverified speech in [1.60..3.80s] (must remain 100% bit-exact!).
    for s0, s1 in ((0.50, 0.90), (1.06, 1.46), (1.60, 3.80)):
        m = (t >= s0) & (t <= s1)
        sig = (
            0.28 * np.sin(2 * np.pi * 195.0 * t[m])
            + 0.10 * np.sin(2 * np.pi * 390.0 * t[m])
            + 0.04 * np.sin(2 * np.pi * 585.0 * t[m])
        )
        y[m] = sig
    pcm_in = np.clip(np.round(y * 32768.0), -32768, 32767).astype("<i2")
    wav_in = audio_pipeline.wav_bytes(pcm_in.tobytes())
    src_in = read_wav(wav_in)

    n_frames = 200
    emitted = ["<pad>"] * n_frames
    # w0 "제" single 20ms spike at frame 10
    emitted[10] = "제"
    emitted[18] = "|"
    # w1 "직업은" strong over frames 25..44 (0.50..0.90s)
    for idx_f, ch in zip(range(25, 45), ("직",) * 7 + ("업",) * 7 + ("은",) * 6):
        emitted[idx_f] = ch
    emitted[48] = "|"
    # w2 "IT" ("아이티") strong over frames 53..72 (1.06..1.46s)
    for idx_f, ch in zip(range(53, 73), ("아",) * 7 + ("이",) * 7 + ("티",) * 6):
        emitted[idx_f] = ch
    emitted[76] = "|"
    # w3..w8 garbled/unaligned emissions ("가나다라마바") so all 6 trailing words fail verification
    pos = 82
    for _w in range(6):
        emitted[pos] = "가"
        emitted[pos + 2] = "|"
        pos += 6

    transcript = "제 직업은 IT 개발자이고 주로 Server 시스템을 담당하고 있습니다"
    _setup_mock_wav2vec2_aligner(
        monkeypatch,
        emitted_frames=emitted,
        greedy_text="제직업은아이티가나다라",
        extra_vocab="개발자이고주로서버에스이알브이이알시스템을담당하고있습니다",
    )

    align_res = align_local(src_in, transcript)
    assert align_res.status == "partial"
    assert len(align_res.words) == 9
    assert [w.status for w in align_res.words[:3]] == ["aligned", "aligned", "aligned"]
    assert all(w.status == "uncertain" for w in align_res.words[3:])

    frames = source_pitch(wav_in)
    res = synthesize_and_verify_prosody(
        wav_in, align_res, frames, tone="부드럽게", purpose="자기소개 강조"
    )
    assert res.status == "partial"
    assert res.audio_changed is True
    assert res.word_plans is not None and res.word_plans[1].applied is True
    assert res.diagnostics is not None
    assert res.diagnostics.total_word_count == 9
    assert res.diagnostics.aligned_word_count == 3
    assert res.diagnostics.f0_analyzable_word_count == 2
    assert res.diagnostics.pitch_adjustable_word_count == 2
    assert res.diagnostics.applied_word_count == 1
    assert res.diagnostics.reverted_word_count == 0

    out_samples = read_wav(base64.b64decode(res.wav_base64))
    # Uncertain words + 40ms guard [1.42s..4.00s] must stay 100% bit-exact
    assert np.array_equal(out_samples[int(1.42 * sr) :], src_in[int(1.42 * sr) :])


def test_low_alignment_coverage_under_two_anchors_reports_accurate_separated_counts(monkeypatch):
    sr = 16000
    duration = 4.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    for s0, s1 in ((0.50, 0.90), (1.40, 3.60)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.26 * np.sin(2 * np.pi * 190.0 * t[m]) + 0.08 * np.sin(2 * np.pi * 380.0 * t[m])
    wav_in = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    src_in = read_wav(wav_in)

    n_frames = 200
    emitted = ["<pad>"] * n_frames
    emitted[10] = "가"
    emitted[18] = "|"
    for idx_f, ch in zip(range(25, 45), ("직",) * 7 + ("업",) * 7 + ("은",) * 6):
        emitted[idx_f] = ch
    emitted[48] = "|"
    pos = 54
    for _w in range(7):
        emitted[pos] = "나"
        emitted[pos + 2] = "|"
        pos += 6

    transcript = "제 직업은 IT 개발자이고 주로 Server 시스템을 담당하고 있습니다"
    _setup_mock_wav2vec2_aligner(
        monkeypatch,
        emitted_frames=emitted,
        greedy_text="가직업은나",
        extra_vocab="제아이티개발자이고주로서버에스이알브이이알시스템을담당하고있습니다",
    )

    align_res = align_local(src_in, transcript)
    assert align_res.status == "uncertain"
    assert align_res.words == []
    assert align_res.diagnostic_words is not None and len(align_res.diagnostic_words) == 9
    assert align_res.diagnostic_words[1].status == "aligned"

    frames = source_pitch(wav_in)
    res = synthesize_and_verify_prosody(wav_in, align_res, frames)
    assert res.status == "uncertain"
    assert res.audio_changed is False
    assert res.diagnostics is not None
    assert res.diagnostics.total_word_count == 9
    assert res.diagnostics.aligned_word_count == 1
    assert res.diagnostics.passed_word_count == 1
    assert res.diagnostics.required_word_count == 5
    assert res.diagnostics.f0_analyzable_word_count == 1
    assert res.diagnostics.pitch_adjustable_word_count == 1
    assert res.diagnostics.applied_word_count == 0
    assert res.diagnostics.alignment_gate_code == "alignment_coverage_low"
    assert res.diagnostics.words[1].reason_code == "sentence_alignment_uncertain"


def test_single_syllable_spike_recovers_vowel_onset_with_uncertain_neighbors_without_crossing_valley():
    from app import alignment as alignment_mod

    sr = 16000
    duration = 1.0
    t = np.arange(int(duration * sr), dtype=np.float32) / sr
    y = np.zeros_like(t)
    # 20ms voiceless spike at [0.20..0.22], rising vowel nucleus at [0.22..0.29],
    # clear silence valley [0.30..0.36], then next word burst [0.36..0.75].
    m_rise = (t >= 0.22) & (t < 0.23)
    y[m_rise] = (0.04 * np.sin(2 * np.pi * 200.0 * t[m_rise])).astype(np.float32)
    m_vowel = (t >= 0.23) & (t <= 0.29)
    y[m_vowel] = (0.30 * np.sin(2 * np.pi * 200.0 * t[m_vowel])).astype(np.float32)
    m_next = (t >= 0.36) & (t <= 0.75)
    y[m_next] = (0.35 * np.sin(2 * np.pi * 210.0 * t[m_next])).astype(np.float32)

    notes: list[str | None] = []
    refined = alignment_mod._refine_word_spans_with_acoustics(
        y,
        [(0.20, 0.22), None],
        ["aligned", "uncertain"],
        [],
        duration,
        sr=sr,
        notes_out=notes,
    )
    assert refined[0] is not None
    assert notes[0] == "recovered_vowel_onset"
    assert refined[0][0] == pytest.approx(0.20, abs=1e-6)
    assert 0.06 <= (refined[0][1] - refined[0][0]) <= 0.10
    assert refined[0][1] <= 0.31


def test_collapsed_20ms_zero_f0_single_syllable_not_silently_exempted():
    frames = [
        PitchFrame(time=round(i * 0.01, 2), f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced")
        for i in range(101)
    ]
    collapsed_one_syl = AlignedWord(
        id="w0", text="제", status="aligned", start=0.20, end=0.22, confidence=0.95, local_similarity=0.90
    )
    assert prosody._is_short_f0_exempt_word(collapsed_one_syl, frames) is False

    voiced_frames = [
        PitchFrame(time=round(i * 0.01, 2), f0_hz=190.0, voiced=True, confidence=0.9)
        for i in range(101)
    ]
    valid_short = AlignedWord(
        id="w0", text="제", status="aligned", start=0.20, end=0.23, confidence=0.95, local_similarity=0.90
    )
    assert prosody._is_short_f0_exempt_word(valid_short, voiced_frames) is True


def test_korean_phonetic_normalization_handles_assimilation_without_weakening_mismatch_gate(
    monkeypatch, caplog
):
    import logging
    from app.alignment import _compare_nfd_pronunciations

    for expected, greedy in (
        ("직업은", "지거븐"),
        ("개발자입니다", "개발자임니다"),
        ("있습니다", "이씀니다"),
        ("좋아합니다", "조아함니다"),
        ("학년", "항년"),
        ("같이", "가치"),
    ):
        _raw_sim, phon_sim, eff_sim, diag = _compare_nfd_pronunciations(expected, greedy)
        assert eff_sim >= 0.90, f"{expected} vs {greedy} -> {eff_sim}"
        assert diag.phonetic_similarity >= 0.90

    # Assimilated speech passes global 0.65 gate while keeping raw vs phonetic similarity distinct
    phon_emitted = ["<pad>"] * 4
    for ch in list("제|직업은|개발자임니다"):
        phon_emitted.extend([ch, ch, "<pad>"])
    phon_emitted.extend(["<pad>"] * 10)
    _setup_mock_wav2vec2_aligner(
        monkeypatch,
        emitted_frames=phon_emitted,
        greedy_text="제지거븐개발자임니다",
        extra_vocab="입",
    )
    from app import alignment as alignment_mod
    _key, _proc, _model = alignment_mod.load_alignment()
    orig_call = type(_model).__call__

    def _call_with_nasal_posterior(self, **inputs):
        out = orig_call(self, **inputs)
        vocab = _proc.tokenizer.get_vocab()
        im_id = vocab["임"]
        ip_id = vocab["입"]
        arr = out.logits.arr.copy()
        for t_i in range(len(arr[0])):
            if int(np.argmax(arr[0, t_i])) == im_id:
                arr[0, t_i, im_id] = -0.35
                arr[0, t_i, ip_id] = -1.35
        out.logits.arr = arr
        return out

    monkeypatch.setattr(type(_model), "__call__", _call_with_nasal_posterior)
    monkeypatch.setattr(alignment_mod, "load_alignment", lambda: (_key, _proc, _model))
    y_phon = np.full(16000, 0.02, dtype=np.float32)
    res_phon = align_local(y_phon, "제 직업은 개발자입니다")
    assert res_phon.status == "candidate"
    assert res_phon.global_similarity is not None and res_phon.global_similarity < 0.90
    assert res_phon.global_diagnostics is not None
    assert res_phon.global_diagnostics.raw_similarity == pytest.approx(res_phon.global_similarity, abs=1e-4)
    assert res_phon.global_diagnostics.phonetic_similarity == pytest.approx(1.0, abs=1e-4)

    # Homophone misrecognition ("가치" emitted with strong wrong-orthography posterior for "같이")
    # must NOT pass alignment despite identical phonetic normalization
    homo_emitted = ["<pad>"] * 4 + ["가", "가", "<pad>", "치", "치", "<pad>"] + ["<pad>"] * 6
    _setup_mock_wav2vec2_aligner(
        monkeypatch,
        emitted_frames=homo_emitted,
        greedy_text="가치",
        extra_vocab="같이",
    )
    res_homo = align_local(y_phon, "같이")
    assert res_homo.status == "uncertain"
    assert res_homo.words == []

    # Genuine mismatch still fails < 0.65, leaves local_similarity=None, and never logs transcript/greedy
    mismatch_emitted = ["<pad>"] * 4
    for ch in list("오늘점심약속취소"):
        mismatch_emitted.extend([ch, ch, "<pad>"])
    mismatch_emitted.extend(["<pad>"] * 10)
    secret_text = "제 직업은 개발자입니다"
    secret_greedy = "오늘점심약속취소"
    _setup_mock_wav2vec2_aligner(
        monkeypatch,
        emitted_frames=mismatch_emitted,
        greedy_text=secret_greedy,
        extra_vocab="제직업은개발자입니다",
    )
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        res_mismatch = align_local(y_phon, secret_text)
    assert res_mismatch.status == "uncertain"
    assert res_mismatch.words == []
    assert res_mismatch.global_similarity is not None and res_mismatch.global_similarity < 0.65
    assert res_mismatch.global_diagnostics is not None
    assert res_mismatch.diagnostic_words is not None
    assert all(
        dw.local_similarity is None and dw.phonetic_local_similarity is None
        for dw in res_mismatch.diagnostic_words
    )
    log_blob = "\n".join(r.getMessage() for r in caplog.records)
    assert secret_text not in log_blob
    assert secret_greedy not in log_blob


def test_continuous_speech_into_uncertain_neighbor_blocks_expansion_and_preserves_raw_guard():
    from app import alignment as alignment_mod
    from app.schemas import AlignmentWordDiagnostic
    from app.time_scale import apply_time_edits, plan_tempo_edits

    sr = 16000
    duration = 1.6
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    # Continuous unbroken harmonic speech across [0.15..1.35s] with NO valley/delimiter
    y = np.zeros_like(t, dtype=np.float64)
    m = (t >= 0.15) & (t <= 1.35)
    y[m] = (
        0.28 * np.sin(2 * np.pi * 195.0 * t[m])
        + 0.10 * np.sin(2 * np.pi * 390.0 * t[m])
        + 0.04 * np.sin(2 * np.pi * 585.0 * t[m])
    )
    wav_cont = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    src_samples = read_wav(wav_cont)

    # 1) Acoustic refinement must block right expansion into continuous uncertain neighbor
    notes: list[str | None] = []
    refined = alignment_mod._refine_word_spans_with_acoustics(
        src_samples,
        [(0.20, 0.55), None],
        ["aligned", "uncertain"],
        [],
        duration,
        sr=sr,
        notes_out=notes,
    )
    assert refined[0] is not None
    assert refined[0][1] == pytest.approx(0.55, abs=1e-6)
    assert notes[0] == "expanded_blocked_continuous_uncertain"

    # 2) Short 20ms low-energy spike right before continuous uncertain neighbor must NOT swallow it
    y_spike = src_samples.copy()
    y_spike[int(0.18 * sr) : int(0.22 * sr)] = 0.002
    notes_spike: list[str | None] = []
    refined_spike = alignment_mod._refine_word_spans_with_acoustics(
        y_spike,
        [(0.20, 0.22), None],
        ["aligned", "uncertain"],
        [],
        duration,
        sr=sr,
        notes_out=notes_spike,
    )
    assert refined_spike[0] == (0.20, 0.22)
    assert notes_spike[0] == "blocked_continuous_uncertain"

    # 3) Even if an aligned word was already expanded to 0.63 while raw_end=0.55,
    # both prosody resynthesis AND time_scale protect from raw_end - 40ms (0.51s) onward!
    frames = source_pitch(wav_cont)
    expanded_partial = AlignmentAnalysis(
        transcript="직업은 미확인구간",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="직업은", status="aligned", start=0.20, end=0.63, confidence=0.95),
            AlignedWord(id="w1", text="미확인구간", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0",
                text="직업은",
                status="aligned",
                start=0.20,
                end=0.63,
                raw_start=0.20,
                raw_end=0.55,
                raw_confidence=0.95,
                diagnostic_code="aligned_ok",
                diagnostic_note="ok",
            ),
            AlignmentWordDiagnostic(
                word_id="w1",
                text="미확인구간",
                status="uncertain",
                diagnostic_code="align_low_confidence",
                diagnostic_note="uncertain",
            ),
        ],
        reason="부분 정렬",
    )
    custom = [
        WordProsodyPlan(word_id="w0", text="직업은", action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w1", text="미확인구간", action="keep", reason="유지"),
    ]
    res = synthesize_and_verify_prosody(wav_cont, expanded_partial, frames, custom_plans=custom)
    assert res.status == "partial" and res.wav_base64 is not None
    out_pitch = read_wav(base64.b64decode(res.wav_base64))
    assert np.array_equal(out_pitch[int(0.51 * sr) :], src_samples[int(0.51 * sr) :])

    # Same raw-anchored protection in time_scale (stretched w0 [0.16..1.90] with raw_end=1.82)
    dur_st = 2.6
    t_st = np.arange(int(dur_st * sr), dtype=np.float64) / sr
    y_st = np.zeros_like(t_st, dtype=np.float64)
    m_st = (t_st >= 0.15) & (t_st <= 2.35)
    y_st[m_st] = (
        0.28 * np.sin(2 * np.pi * 195.0 * t_st[m_st])
        + 0.10 * np.sin(2 * np.pi * 390.0 * t_st[m_st])
        + 0.04 * np.sin(2 * np.pi * 585.0 * t_st[m_st])
    )
    wav_st = audio_pipeline.wav_bytes(np.clip(y_st * 32768.0, -32768, 32767).astype("<i2").tobytes())
    src_st = read_wav(wav_st)
    frames_st = source_pitch(wav_st)
    stretched_partial = expanded_partial.model_copy(
        update={
            "duration_seconds": dur_st,
            "words": [
                AlignedWord(id="w0", text="설명을", status="aligned", start=0.16, end=1.98, confidence=0.95),
                AlignedWord(id="w1", text="미확인구간", status="uncertain", start=None, end=None, confidence=0.0),
            ],
            "transcript": "설명을 미확인구간",
            "diagnostic_words": [
                AlignmentWordDiagnostic(
                    word_id="w0",
                    text="설명을",
                    status="aligned",
                    start=0.16,
                    end=1.98,
                    raw_start=0.16,
                    raw_end=1.90,
                    raw_confidence=0.95,
                    diagnostic_code="aligned_ok",
                    diagnostic_note="ok",
                ),
                AlignmentWordDiagnostic(
                    word_id="w1",
                    text="미확인구간",
                    status="uncertain",
                    diagnostic_code="align_low_confidence",
                    diagnostic_note="uncertain",
                ),
            ],
        }
    )
    te_list = plan_tempo_edits(src_st, stretched_partial, frames_st, (), (), sr=sr)
    assert len(te_list) == 1
    assert te_list[0].end_sample == round(1.90 * sr)
    y_tsm, _tmap, _bounds = apply_time_edits(src_st, stretched_partial, frames_st, [], te_list, sr=sr)
    # Tail from raw_end - 40ms (1.86s) to end of recording must remain 100% bit-exact in output tail
    tail_len = len(src_st) - int(1.86 * sr)
    assert np.array_equal(y_tsm[-tail_len:], src_st[int(1.86 * sr) :])


def test_tempo_only_word_counted_in_applied_and_guarded_diagnostics_consistent():
    from app.schemas import AlignmentWordDiagnostic

    sr = 16000
    duration = 2.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # w0: [0.15..0.55] "오늘" (133ms/syl), w1: [0.65..0.87] "개발자입니다" (220ms / 5 syl = 44ms/syl -> rushed!),
    # w2: [0.95..1.45] "설명합니다" (100ms/syl -> rushed)
    for s0, s1 in ((0.15, 0.55), (0.65, 0.87), (0.95, 1.45)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.25 * np.sin(2 * np.pi * 195.0 * t[m]) + 0.08 * np.sin(2 * np.pi * 390.0 * t[m])
    wav_in = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    frames = source_pitch(wav_in)

    # 1) Tempo-only word with pitch_adjustable=False (fewer than 5 valid F0 frames inside w1)
    # must count in applied_word_count and show outcome='adjusted'!
    frames_sparse_w1 = list(frames)
    for idx_f, f in enumerate(frames_sparse_w1):
        if 0.65 <= f.time <= 0.87 and idx_f > 68:
            frames_sparse_w1[idx_f] = f.model_copy(update={"f0_hz": None, "voiced": False, "issue": "unvoiced"})
    al_tempo = alignment(
        transcript="오늘 개발자입니다 설명합니다",
        duration_seconds=duration,
        status="candidate",
        words=[
            AlignedWord(id="w0", text="오늘", status="aligned", start=0.15, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="개발자입니다", status="aligned", start=0.65, end=0.87, confidence=0.95),
            AlignedWord(id="w2", text="설명합니다", status="aligned", start=0.95, end=1.45, confidence=0.95),
        ],
    )
    res_tempo = synthesize_and_verify_prosody(
        wav_in, al_tempo, frames_sparse_w1, adjust_tempo=True, shorten_pauses=False
    )
    assert res_tempo.status == "applied"
    assert res_tempo.diagnostics is not None
    w1_diag = res_tempo.diagnostics.words[1]
    assert w1_diag.pitch_adjustable is False
    assert w1_diag.tempo_applied is True
    assert w1_diag.outcome == "adjusted"
    assert w1_diag.reason_code == "tempo_adjusted"
    assert res_tempo.diagnostics.applied_word_count == sum(
        1 for w in res_tempo.diagnostics.words if w.outcome == "adjusted"
    )
    assert res_tempo.diagnostics.applied_word_count >= 1

    # 2) Guarded F0 insufficiency: w0 [0.20..0.27] has 7 valid F0 frames (>= 5),
    # but right neighbor is uncertain -> after 40ms guard [0.20..0.23] only 3 frames remain (< 5).
    frames_dense = [
        PitchFrame(time=round(i * 0.01, 2), f0_hz=195.0, voiced=True, confidence=0.9)
        for i in range(int(duration * 100) + 1)
    ]
    partial_guard = alignment(
        transcript="하루만 미확인",
        duration_seconds=duration,
        status="partial",
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.20, end=0.27, confidence=0.92),
            AlignedWord(id="w1", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="하루만", status="aligned", start=0.20, end=0.27,
                raw_start=0.20, raw_end=0.27, raw_confidence=0.92,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="미확인", status="uncertain", raw_confidence=0.0,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
        ],
    )
    res_guard = synthesize_and_verify_prosody(wav_in, partial_guard, frames_dense)
    assert res_guard.status == "uncertain"
    assert res_guard.diagnostics is not None
    w0_g = res_guard.diagnostics.words[0]
    assert w0_g.pitch_adjustable is False
    assert w0_g.reason_code == "f0_insufficient_after_guard"
    assert "보호 후" in w0_g.reason_detail
    assert "/5프레임 미만" not in w0_g.reason_detail

    # 3) Failed sentence alignment (words=[]) uses the SAME 40ms guarded pitch_adjustable check!
    uncertain_guard = alignment(
        transcript="하루만 미확인",
        duration_seconds=duration,
        status="uncertain",
        error_code="alignment_uncertain",
        words=[],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0",
                text="하루만",
                status="aligned",
                start=0.20,
                end=0.27,
                raw_start=0.20,
                raw_end=0.27,
                raw_confidence=0.92,
                diagnostic_code="aligned_ok",
                diagnostic_note="ok",
            ),
            AlignmentWordDiagnostic(
                word_id="w1",
                text="미확인",
                status="uncertain",
                diagnostic_code="align_low_confidence",
                diagnostic_note="uncertain",
            ),
        ],
    )
    res_unc_guard = synthesize_and_verify_prosody(wav_in, uncertain_guard, frames_dense)
    assert res_unc_guard.diagnostics is not None
    assert res_unc_guard.diagnostics.pitch_adjustable_word_count == 0
    assert res_unc_guard.diagnostics.words[0].pitch_adjustable is False


def test_api_v2_serialized_response_contract_across_outcomes(monkeypatch):
    from app.schemas import AlignmentGlobalDiagnostics, AlignmentWordDiagnostic

    sr = 16000
    duration = 2.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    for s0, s1 in ((0.10, 0.50), (0.60, 0.84), (1.10, 1.80)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.25 * np.sin(2 * np.pi * 195.0 * t[m]) + 0.08 * np.sin(2 * np.pi * 390.0 * t[m])
    wav_in = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    b64 = base64.b64encode(wav_in).decode()

    # Case 1: Global mismatch uncertain -> separated raw vs phonetic global similarity, no local_similarity
    uncertain_payload = AlignmentAnalysis(
        transcript="제 직업은 개발자입니다",
        duration_seconds=duration,
        status="uncertain",
        error_code="alignment_uncertain",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[],
        global_similarity=0.52,
        global_diagnostics=AlignmentGlobalDiagnostics(
            expected_jamo_len=25,
            greedy_jamo_len=23,
            raw_similarity=0.52,
            phonetic_similarity=0.61,
            equal_ratio=0.61,
            replace_ratio=0.31,
            insert_ratio=0.0,
            delete_ratio=0.08,
        ),
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0",
                text="제",
                status="uncertain",
                raw_confidence=None,
                local_similarity=None,
                diagnostic_code="align_transcript_mismatch",
                diagnostic_note="전체 발음 유사도 미달",
            ),
            AlignmentWordDiagnostic(
                word_id="w1",
                text="직업은",
                status="uncertain",
                raw_confidence=None,
                local_similarity=None,
                diagnostic_code="align_transcript_mismatch",
                diagnostic_note="전체 발음 유사도 미달",
            ),
            AlignmentWordDiagnostic(
                word_id="w2",
                text="개발자입니다",
                status="uncertain",
                raw_confidence=None,
                local_similarity=None,
                diagnostic_code="align_transcript_mismatch",
                diagnostic_note="전체 발음 유사도 미달",
            ),
        ],
        reason="받아쓴 원문과 실제 발음이 맞는지 확인해 주세요.",
    )

    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        transport = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=uncertain_payload.model_dump(mode="json"))
            )
        )
        api_server.app.state.model_client = transport
        try:
            r1 = client.post(
                "/voice/prosody/v2/analyze",
                json={"schema_version": 2, "wav_base64": b64, "transcript": "제 직업은 개발자입니다"},
            )
            assert r1.status_code == 200
            wire1 = r1.json()
            assert wire1["status"] == "uncertain"
            assert wire1["audio_changed"] is False
            diag1 = wire1["diagnostics"]
            assert diag1["alignment_global_similarity"] == pytest.approx(0.52, abs=1e-4)
            assert diag1["alignment_phonetic_similarity"] == pytest.approx(0.61, abs=1e-4)
            assert diag1["alignment_gate_code"] == "global_similarity_low"
            for wd in diag1["words"]:
                assert wd["f0_measured"] is False
                assert wd["total_f0_frames"] is None
                assert "local_similarity" not in wd
        finally:
            client.portal.call(transport.aclose)

    # Case 2: Partial with tempo + pitch + protected uncertain over real FastAPI route
    partial_payload = AlignmentAnalysis(
        transcript="오늘 개발자입니다 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(
                id="w0",
                text="오늘",
                status="aligned",
                start=0.10,
                end=0.50,
                confidence=0.94,
                local_similarity=0.88,
                phonetic_local_similarity=1.0,
            ),
            AlignedWord(
                id="w1",
                text="개발자입니다",
                status="aligned",
                start=0.60,
                end=0.84,
                confidence=0.95,
                local_similarity=0.92,
                phonetic_local_similarity=1.0,
            ),
            AlignedWord(id="w2", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="오늘", status="aligned", start=0.10, end=0.50,
                raw_start=0.10, raw_end=0.50, raw_confidence=0.94,
                local_similarity=0.88, phonetic_local_similarity=1.0,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="개발자입니다", status="aligned", start=0.60, end=0.84,
                raw_start=0.60, raw_end=0.84, raw_confidence=0.95,
                local_similarity=0.92, phonetic_local_similarity=1.0,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="미확인", status="uncertain", raw_confidence=0.0,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
        ],
        global_similarity=0.86,
        global_diagnostics=AlignmentGlobalDiagnostics(
            expected_jamo_len=22,
            greedy_jamo_len=21,
            raw_similarity=0.86,
            phonetic_similarity=0.95,
            equal_ratio=0.95,
            replace_ratio=0.05,
            insert_ratio=0.0,
            delete_ratio=0.0,
        ),
        reason="일부 구간만 확인됐습니다.",
    )
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        transport = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=partial_payload.model_dump(mode="json"))
            )
        )
        api_server.app.state.model_client = transport
        try:
            r2 = client.post(
                "/voice/prosody/v2/analyze",
                json={
                    "schema_version": 2,
                    "wav_base64": b64,
                    "transcript": "오늘 개발자입니다 미확인",
                    "tone": "부드럽게",
                    "purpose": "자기소개",
                    "adjust_tempo": True,
                },
            )
            assert r2.status_code == 200
            wire2 = r2.json()
            assert wire2["status"] == "partial"
            assert wire2["audio_changed"] is True
            diag2 = wire2["diagnostics"]
            assert diag2["alignment_global_similarity"] == pytest.approx(0.86, abs=1e-4)
            assert diag2["alignment_phonetic_similarity"] == pytest.approx(0.95, abs=1e-4)
            assert diag2["tempo_adjusted_words"] >= 1
            assert diag2["applied_word_count"] >= 1
            assert diag2["words"][0]["local_similarity"] == pytest.approx(0.88, abs=1e-4)
            assert diag2["words"][0]["phonetic_local_similarity"] == pytest.approx(1.0, abs=1e-4)
            assert diag2["words"][2]["f0_measured"] is False
            assert diag2["words"][2]["total_f0_frames"] is None
        finally:
            client.portal.call(transport.aclose)


def _sparse_low_voiced_f0(duration: float = 2.0, voiced_count: int = 5) -> list[PitchFrame]:
    n_frames = round(duration * 16000) // 160 + 1
    frames: list[PitchFrame] = []
    for i in range(n_frames):
        if 15 <= i < 15 + voiced_count:
            frames.append(PitchFrame(time=round(i * 0.01, 4), f0_hz=180.0, voiced=True, confidence=0.9))
        else:
            frames.append(PitchFrame(time=round(i * 0.01, 4), f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))
    return frames


def test_p2_1_combined_alignment_and_global_f0_insufficiency_preserves_alignment_cause():
    from app.schemas import AlignmentGlobalDiagnostics, AlignmentWordDiagnostic

    wav = audio()
    low_f0 = _sparse_low_voiced_f0(duration=2.0, voiced_count=4)
    diag_words = [
        AlignmentWordDiagnostic(
            word_id="w0",
            text="제",
            status="aligned",
            start=0.10,
            end=0.30,
            raw_start=0.10,
            raw_end=0.30,
            raw_confidence=0.91,
            local_similarity=0.85,
            phonetic_local_similarity=1.0,
            diagnostic_code="align_ok",
            diagnostic_note="정상 정렬",
        ),
        AlignmentWordDiagnostic(
            word_id="w1",
            text="직업은",
            status="uncertain",
            raw_confidence=0.45,
            local_similarity=0.40,
            phonetic_local_similarity=0.50,
            diagnostic_code="align_local_sim_low",
            diagnostic_note="국소 유사도 부족",
        ),
        AlignmentWordDiagnostic(
            word_id="w2",
            text="개발자입니다",
            status="uncertain",
            raw_confidence=0.42,
            local_similarity=0.38,
            phonetic_local_similarity=0.45,
            diagnostic_code="align_local_sim_low",
            diagnostic_note="국소 유사도 부족",
        ),
    ]

    uncertain_align = AlignmentAnalysis(
        transcript="제 직업은 개발자입니다",
        duration_seconds=2.0,
        status="uncertain",
        error_code="alignment_uncertain",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[],
        diagnostic_words=diag_words,
        global_similarity=0.78,
        global_diagnostics=AlignmentGlobalDiagnostics(
            expected_jamo_len=24,
            greedy_jamo_len=20,
            raw_similarity=0.78,
            phonetic_similarity=0.86,
            equal_ratio=0.78,
            replace_ratio=0.12,
            insert_ratio=0.05,
            delete_ratio=0.05,
        ),
        reason="어절별 발음 위치 검증을 통과한 구간이 부족합니다.",
    )
    res_combined = synthesize_and_verify_prosody(wav, uncertain_align, low_f0)
    assert res_combined.status == "uncertain"
    assert res_combined.audio_changed is False
    assert res_combined.diagnostics is not None
    diag = res_combined.diagnostics
    assert diag.denominator_word_count == 3
    assert diag.passed_word_count == 1
    assert diag.required_word_count == 2
    assert diag.aligned_word_count == 1
    assert diag.alignment_gate_code == "alignment_coverage_low"
    assert diag.decision_code == "alignment_and_f0_insufficient"
    assert "4/201프레임" in res_combined.reason
    assert "어절별 발음 위치 검증" in res_combined.reason
    assert "4/201프레임" in diag.decision_summary

    failed_align = AlignmentAnalysis(
        transcript="제 직업은 개발자입니다",
        duration_seconds=2.0,
        status="failed",
        error_code="model_execution_error",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[],
        reason="정렬 모델 실행 중 오류가 발생했습니다.",
    )
    res_failed = synthesize_and_verify_prosody(wav, failed_align, low_f0)
    assert res_failed.status == "failed"
    assert res_failed.diagnostics is not None
    assert res_failed.diagnostics.decision_code == "alignment_model_error"
    assert res_failed.diagnostics.alignment_gate_code == "alignment_model_error"
    assert res_failed.diagnostics.denominator_word_count == 3
    assert res_failed.diagnostics.passed_word_count == 0
    assert res_failed.diagnostics.required_word_count == 2
    assert "정렬 모델" in res_failed.reason
    assert "4/201프레임" in res_failed.reason

    candidate_align = AlignmentAnalysis(
        transcript="하루만 미뤄줘",
        duration_seconds=2.0,
        status="candidate",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.10, end=0.80, confidence=0.92),
            AlignedWord(id="w1", text="미뤄줘", status="aligned", start=0.90, end=1.60, confidence=0.90),
        ],
        reason="정렬 완료",
    )
    res_f0_only = synthesize_and_verify_prosody(wav, candidate_align, low_f0)
    assert res_f0_only.status == "uncertain"
    assert res_f0_only.diagnostics is not None
    assert res_f0_only.diagnostics.decision_code == "global_f0_insufficient"
    assert res_f0_only.diagnostics.denominator_word_count == 2
    assert res_f0_only.diagnostics.required_word_count == 2


def test_p2_2_alignment_gate_uses_effective_phonetic_similarity():
    from app.schemas import AlignmentGlobalDiagnostics, AlignmentWordDiagnostic

    wav = audio()
    good_f0 = [
        PitchFrame(time=round(i * 0.01, 4), f0_hz=185.0, voiced=True, confidence=0.9)
        for i in range(201)
    ]

    # raw=0.625 (>= 0.55), phonetic=1.0 -> effective_sim=1.0 >= 0.65 (global gate PASSED, coverage failed)
    cov_fail_align = AlignmentAnalysis(
        transcript="제 직업은 아이티 개발자",
        duration_seconds=2.0,
        status="uncertain",
        error_code="alignment_uncertain",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="제", status="aligned", start=0.1, end=0.25,
                raw_start=0.1, raw_end=0.25, raw_confidence=0.9, local_similarity=0.8,
                phonetic_local_similarity=1.0, diagnostic_code="align_ok", diagnostic_note="확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="직업은", status="uncertain", raw_confidence=0.5,
                local_similarity=0.45, phonetic_local_similarity=0.5,
                diagnostic_code="align_local_sim_low", diagnostic_note="국소 유사도 미달",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="아이티", status="uncertain", raw_confidence=0.5,
                local_similarity=0.45, phonetic_local_similarity=0.5,
                diagnostic_code="align_local_sim_low", diagnostic_note="국소 유사도 미달",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="개발자", status="uncertain", raw_confidence=0.5,
                local_similarity=0.45, phonetic_local_similarity=0.5,
                diagnostic_code="align_local_sim_low", diagnostic_note="국소 유사도 미달",
            ),
        ],
        global_similarity=0.625,
        global_diagnostics=AlignmentGlobalDiagnostics(
            expected_jamo_len=24,
            greedy_jamo_len=24,
            raw_similarity=0.625,
            phonetic_similarity=1.0,
            equal_ratio=0.95,
            replace_ratio=0.05,
            insert_ratio=0.0,
            delete_ratio=0.0,
        ),
        reason="어절별 발음 위치 검증을 통과한 구간이 부족해 자동 억양을 적용하지 않았어요.",
    )
    res_cov = synthesize_and_verify_prosody(wav, cov_fail_align, good_f0)
    assert res_cov.diagnostics is not None
    assert res_cov.diagnostics.alignment_global_similarity == pytest.approx(0.625, abs=1e-4)
    assert res_cov.diagnostics.alignment_phonetic_similarity == pytest.approx(1.0, abs=1e-4)
    assert res_cov.diagnostics.alignment_gate_code == "alignment_coverage_low"

    # raw=0.50 (< 0.55) even with phonetic=1.0 -> global gate REJECTED
    global_fail_align = cov_fail_align.model_copy(
        update={
            "global_similarity": 0.50,
            "global_diagnostics": AlignmentGlobalDiagnostics(
                expected_jamo_len=24,
                greedy_jamo_len=24,
                raw_similarity=0.50,
                phonetic_similarity=1.0,
                equal_ratio=0.50,
                replace_ratio=0.50,
                insert_ratio=0.0,
                delete_ratio=0.0,
            ),
            "diagnostic_words": [
                dw.model_copy(update={"status": "uncertain", "start": None, "end": None,
                                      "raw_start": None, "raw_end": None,
                                      "diagnostic_code": "align_transcript_mismatch"})
                for dw in cov_fail_align.diagnostic_words or []
            ],
        }
    )
    res_global = synthesize_and_verify_prosody(wav, global_fail_align, good_f0)
    assert res_global.diagnostics is not None
    assert res_global.diagnostics.alignment_gate_code == "global_similarity_low"


def test_p2_3_guarded_bounds_invariant_across_planning_tsm_and_verification(monkeypatch):
    from app.prosody_analysis import plan_word_prosody
    from app.schemas import AlignmentWordDiagnostic
    from app.time_scale import apply_time_edits, map_source_to_output

    duration = 2.0
    sr = 16000
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    sig = 0.25 * np.sin(2 * np.pi * 165.0 * t)
    wav = audio_pipeline.wav_bytes((sig * 32767.0).astype("<i2").tobytes())

    # w1 ("오늘", 2 syllables, stretched dur=1.25s) expanded right from raw_end=1.35 to end=1.45
    # adjacent to uncertain w2; guarded bounds for w1 are [0.20, 1.31].
    partial_align = AlignmentAnalysis(
        transcript="아이티 오늘 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="아이티", status="aligned", start=0.02, end=0.18, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.20, end=1.45, confidence=0.94),
            AlignedWord(id="w2", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="아이티", status="aligned", start=0.02, end=0.18,
                raw_start=0.02, raw_end=0.18, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.20, end=1.45,
                raw_start=0.20, raw_end=1.35, raw_confidence=0.94,
                boundary_note="expanded_right_only",
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="미확인", status="uncertain", raw_confidence=0.2,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )

    def build_f0(
        guard_hz: float,
        *,
        dur_s: float = duration,
        core_end_t: float = 1.31,
        w1_hz: float = 165.0,
    ) -> list[PitchFrame]:
        n_f = round(dur_s * sr) // 160 + 1
        out: list[PitchFrame] = []
        for i in range(n_f):
            tt = round(i * 0.01, 4)
            if 0.02 <= tt <= 0.18:
                out.append(PitchFrame(time=tt, f0_hz=185.0, voiced=True, confidence=0.9))
            elif 0.20 <= tt <= core_end_t:
                out.append(PitchFrame(time=tt, f0_hz=w1_hz, voiced=True, confidence=0.9))
            elif core_end_t + 0.01 <= tt <= min(1.85, dur_s - 0.05):
                # Inside w1's 40ms guard band / expanded uncertain zone / uncertain w2:
                # must NOT influence guarded planning, tempo planning, or verification.
                out.append(PitchFrame(time=tt, f0_hz=guard_hz, voiced=True, confidence=0.9))
            else:
                out.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))
        return out

    f0_low_guard = build_f0(115.0)
    f0_high_guard = build_f0(290.0)

    # 1) Plan invariance (both normal planning and monotone fallback path)
    plans_low = plan_word_prosody(partial_align, f0_low_guard, tone="자연스럽게", purpose="자기소개")
    plans_high = plan_word_prosody(partial_align, f0_high_guard, tone="자연스럽게", purpose="자기소개")
    assert [p.model_dump() for p in plans_low] == [p.model_dump() for p in plans_high]
    mono_low = plan_word_prosody(partial_align, build_f0(115.0, w1_hz=180.0), tone="자연스럽게", purpose="자기소개")
    mono_high = plan_word_prosody(partial_align, build_f0(290.0, w1_hz=180.0), tone="자연스럽게", purpose="자기소개")
    assert any(p.action == "emphasize" for p in mono_low)
    assert [p.model_dump() for p in mono_low] == [p.model_dump() for p in mono_high]

    # 2) apply_time_edits splits guarded verbatim margins vs scaled core in time_map
    y_pcm = read_wav(wav)
    from app.time_scale import plan_tempo_edits
    te_low = plan_tempo_edits(y_pcm, partial_align, f0_low_guard, set(), ())
    te_high = plan_tempo_edits(y_pcm, partial_align, f0_high_guard, set(), ())
    assert te_low == te_high and len(te_low) == 1
    assert te_low[0].word_id == "w1"
    assert te_low[0].end_sample == round(1.35 * sr)

    _y_tsm, tmap, bounds = apply_time_edits(y_pcm, partial_align, f0_low_guard, [], te_low, sr=sr)
    tempo_segs = [s for s in tmap if s.kind == "tempo_adjusted"]
    assert len(tempo_segs) == 1
    assert tempo_segs[0].source_start == pytest.approx(0.225, abs=1e-3)
    assert tempo_segs[0].source_end == pytest.approx(1.31, abs=1e-3)
    out_guarded_start = map_source_to_output(0.225, tmap)
    out_guarded_end = map_source_to_output(1.31, tmap)
    assert out_guarded_start == pytest.approx(tempo_segs[0].output_start, abs=1e-4)
    assert out_guarded_end == pytest.approx(tempo_segs[0].output_end, abs=1e-4)
    assert any(
        s.kind == "preserved"
        and abs(s.source_start - 1.31) <= 1e-3
        and abs(s.source_end - 1.35) <= 1e-3
        for s in tmap
    )
    assert any(
        s.kind == "protected_uncertain"
        and abs(s.source_start - 1.35) <= 1e-3
        and s.source_end >= 1.99
        for s in tmap
    )
    assert bounds["w1"][1] > out_guarded_end

    ProsodyAnalysis(
        status="partial",
        audio_changed=True,
        alignment=partial_align,
        source_f0=f0_low_guard,
        target_f0=[f.f0_hz for f in f0_low_guard],
        output_f0=build_f0(
            115.0, dur_s=len(_y_tsm) / sr, core_end_t=round(out_guarded_end - 0.005, 2)
        ),
        word_plans=[
            WordProsodyPlan(word_id="w0", text="아이티", action="keep", reason="원본 유지"),
            WordProsodyPlan(word_id="w1", text="오늘", action="keep", reason="원본 유지"),
            WordProsodyPlan(word_id="w2", text="미확인", action="keep", reason="원본 유지"),
        ],
        wav_base64=base64.b64encode(audio_pipeline.wav_bytes((_y_tsm * 32767.0).astype("<i2").tobytes())).decode(),
        resynthesis_method="td-psola-tsm-v1",
        output_duration_seconds=len(_y_tsm) / sr,
        time_map=tmap,
        reason="부분 검증",
    )

    # 3) Post-TSM pitch invariance verification when guarded/expanded zone F0 fluctuates wildly
    # Output guarded core ends at out_guarded_end (~1.07s); [1.08..1.21] lies inside candidate_bounds["w1"]
    # but inside the protected right margin, so wild F0 there must not break verification.
    active_guard = {"hz": 115.0}
    out_core_cutoff = round(out_guarded_end - 0.005, 2)

    def fake_source_pitch(wav_bytes: bytes) -> list[PitchFrame]:
        dur = len(read_wav(wav_bytes)) / sr
        cutoff = out_core_cutoff if dur < duration - 0.01 else 1.31
        return build_f0(active_guard["hz"], dur_s=dur, core_end_t=cutoff)

    monkeypatch.setattr(prosody, "source_pitch", fake_source_pitch)

    res_low = synthesize_and_verify_prosody(
        wav, partial_align, f0_low_guard, raw_voiced_mask=[True] * 201, adjust_tempo=True
    )
    active_guard["hz"] = 290.0
    res_high = synthesize_and_verify_prosody(
        wav, partial_align, f0_high_guard, raw_voiced_mask=[True] * 201, adjust_tempo=True
    )

    assert res_low.status == "partial" and res_high.status == "partial"
    assert res_low.diagnostics is not None and res_high.diagnostics is not None
    assert res_low.diagnostics.tempo_adjusted_words == 1
    assert res_high.diagnostics.tempo_adjusted_words == 1
    assert res_low.diagnostics.applied_word_count == res_high.diagnostics.applied_word_count == 1
    assert [p.model_dump() for p in (res_low.word_plans or [])] == [
        p.model_dump() for p in (res_high.word_plans or [])
    ]


def test_partial_baseline_ignores_majority_uncertain_f0_and_holds_when_insufficient():
    from app.prosody_analysis import plan_word_prosody
    from app.schemas import AlignmentWordDiagnostic
    from app.time_scale import plan_tempo_edits

    sr = 16000
    duration = 3.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = 0.25 * np.sin(2 * np.pi * 170.0 * t)
    wav = audio_pipeline.wav_bytes((y * 32767.0).astype("<i2").tobytes())
    y_pcm = read_wav(wav)

    # Guarded aligned words cover ~0.85s (~80 voiced frames), while uncertain w2 covers 1.85s
    # (>170 voiced frames -> clear majority of recording!).
    partial_align = AlignmentAnalysis(
        transcript="아이티 오늘 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="아이티", status="aligned", start=0.05, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.65, end=1.80, confidence=0.94),
            AlignedWord(id="w2", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="아이티", status="aligned", start=0.05, end=0.55,
                raw_start=0.05, raw_end=0.55, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.65, end=1.80,
                raw_start=0.65, raw_end=1.80, raw_confidence=0.94,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="미확인", status="uncertain", raw_confidence=0.2,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )

    def make_f0(uncertain_hz: float | None, w0_n_frames: int = 51, w1_n_frames: int = 30) -> list[PitchFrame]:
        out: list[PitchFrame] = []
        w0_cnt = 0
        w1_cnt = 0
        for i in range(round(duration * sr) // 160 + 1):
            tt = round(i * 0.01, 4)
            if 0.05 <= tt <= 0.55 and w0_cnt < w0_n_frames:
                out.append(PitchFrame(time=tt, f0_hz=170.0, voiced=True, confidence=0.9))
                w0_cnt += 1
            elif 0.65 <= tt <= 1.76 and w1_cnt < w1_n_frames:
                # +3.24 st relative to 170 Hz -> pitch-emphasized relative to guarded baseline,
                # whereas a corrupted 250 Hz uncertain-majority baseline would hide the emphasis!
                out.append(PitchFrame(time=tt, f0_hz=205.0, voiced=True, confidence=0.9))
                w1_cnt += 1
            elif 1.82 <= tt <= 2.95:
                if uncertain_hz is None:
                    out.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))
                else:
                    out.append(PitchFrame(time=tt, f0_hz=uncertain_hz, voiced=True, confidence=0.9))
            else:
                out.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))
        return out

    f0_unvoiced_unc = make_f0(None)
    f0_high_unc = make_f0(250.0)
    f0_low_unc = make_f0(110.0)

    # Prosody plans stay invariant even when >65% of all voiced frames are uncertain speech
    plans_u = plan_word_prosody(partial_align, f0_unvoiced_unc, tone="자연스럽게", purpose="자기소개")
    plans_hi = plan_word_prosody(partial_align, f0_high_unc, tone="자연스럽게", purpose="자기소개")
    plans_lo = plan_word_prosody(partial_align, f0_low_unc, tone="자연스럽게", purpose="자기소개")
    assert [p.model_dump() for p in plans_u] == [p.model_dump() for p in plans_hi] == [p.model_dump() for p in plans_lo]

    # Stretched 2-syl w1 (1.15s = 575ms/syl >= 560) is pitch-emphasized (+3.24st over 170Hz baseline),
    # so tempo shortening must NOT trigger even when 114 uncertain frames at 250Hz dominate global median!
    assert plan_tempo_edits(y_pcm, partial_align, f0_unvoiced_unc, set(), (), sr=sr) == []
    assert plan_tempo_edits(y_pcm, partial_align, f0_high_unc, set(), (), sr=sr) == []
    assert plan_tempo_edits(y_pcm, partial_align, f0_low_unc, set(), (), sr=sr) == []

    # Insufficient guarded F0 (< 10 frames across aligned words) despite 114 voiced frames in uncertain speech:
    # both prosody planning and tempo planning must safely hold off.
    f0_insufficient_guarded = make_f0(220.0, w0_n_frames=5, w1_n_frames=3)
    held_plans = plan_word_prosody(partial_align, f0_insufficient_guarded)
    assert all(p.action == "keep" for p in held_plans)
    assert plan_tempo_edits(y_pcm, partial_align, f0_insufficient_guarded, set(), (), sr=sr) == []
    res_held = synthesize_and_verify_prosody(
        wav, partial_align, f0_insufficient_guarded, adjust_tempo=True
    )
    assert res_held.status == "uncertain" and res_held.audio_changed is False

    # Low-coverage partial (< 50%: 2 of 5 aligned) with 18 guarded frames (< 25) despite 100 uncertain frames:
    low_cov_align = AlignmentAnalysis(
        transcript="오늘 아이티 하나 둘 셋",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="오늘", status="aligned", start=0.05, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="아이티", status="aligned", start=0.65, end=1.80, confidence=0.94),
            AlignedWord(id="w2", text="하나", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w3", text="둘", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w4", text="셋", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="오늘", status="aligned", start=0.05, end=0.55,
                raw_start=0.05, raw_end=0.55, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="아이티", status="aligned", start=0.65, end=1.80,
                raw_start=0.65, raw_end=1.80, raw_confidence=0.94,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="하나", status="uncertain", raw_confidence=0.2,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="둘", status="uncertain", raw_confidence=0.2,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w4", text="셋", status="uncertain", raw_confidence=0.2,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )
    f0_low_cov_18 = make_f0(220.0, w0_n_frames=9, w1_n_frames=9)
    assert all(p.action == "keep" for p in plan_word_prosody(low_cov_align, f0_low_cov_18))
    assert plan_tempo_edits(y_pcm, low_cov_align, f0_low_cov_18, set(), (), sr=sr) == []
    res_low_cov = synthesize_and_verify_prosody(wav, low_cov_align, f0_low_cov_18, adjust_tempo=True)
    assert res_low_cov.status == "uncertain" and res_low_cov.audio_changed is False


def test_partial_expanded_uncertain_margin_excluded_from_tempo_rate_and_median():
    from app.schemas import AlignmentWordDiagnostic
    from app.time_scale import apply_time_edits, map_source_to_output, plan_tempo_edits

    sr = 16000
    duration = 2.6
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = 0.25 * np.sin(2 * np.pi * 180.0 * t)
    wav = audio_pipeline.wav_bytes((y * 32767.0).astype("<i2").tobytes())
    y_pcm = read_wav(wav)

    # Case A: 2-syllable word ("오늘") with raw 1.06s (530 ms/syl < 560 threshold)
    # expanded by +80ms toward uncertain w2 -> 1.14s (570 ms/syl >= 560).
    # Anchored judgment MUST NOT trigger tempo shortening.
    raw_106_align = AlignmentAnalysis(
        transcript="아이티 오늘 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="아이티", status="aligned", start=0.05, end=0.19, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.20, end=1.34, confidence=0.94),
            AlignedWord(id="w2", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="아이티", status="aligned", start=0.05, end=0.19,
                raw_start=0.05, raw_end=0.19, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.20, end=1.34,
                raw_start=0.20, raw_end=1.26, raw_confidence=0.94,
                boundary_note="expanded_right_only",
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="미확인", status="uncertain", raw_confidence=0.2,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )
    f0_vals = [
        PitchFrame(
            time=round(i * 0.01, 4),
            f0_hz=180.0 if 0.05 <= i * 0.01 <= 1.25 else None,
            voiced=0.05 <= i * 0.01 <= 1.25,
            confidence=0.9 if 0.05 <= i * 0.01 <= 1.25 else 0.1,
            issue=None if 0.05 <= i * 0.01 <= 1.25 else "unvoiced",
        )
        for i in range(round(duration * sr) // 160 + 1)
    ]
    assert plan_tempo_edits(y_pcm, raw_106_align, f0_vals, set(), (), sr=sr) == []
    res_106 = synthesize_and_verify_prosody(
        wav,
        raw_106_align,
        f0_vals,
        custom_plans=[
            WordProsodyPlan(word_id="w0", text="아이티", action="keep", reason="원본 유지"),
            WordProsodyPlan(word_id="w1", text="오늘", action="keep", reason="원본 유지"),
            WordProsodyPlan(word_id="w2", text="미확인", action="keep", reason="원본 유지"),
        ],
        adjust_tempo=True,
    )
    assert res_106.diagnostics is not None
    assert res_106.diagnostics.tempo_adjusted_words == 0

    # Case B: multi_syl_ms median ignores uncertain-side +80ms expansion (3+ multi-syl words),
    # and genuinely stretched raw word (>560ms/syl) executes TSM only on [raw_start, raw_end],
    # keeping [raw_end, end] inside protected_uncertain and mapping guarded bounds accurately.
    multi_align = AlignmentAnalysis(
        transcript="개발자입니다 아이티 오늘 내일 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            # 6 syl, raw=1.20 (200ms/syl)
            AlignedWord(id="w0", text="개발자입니다", status="aligned", start=0.05, end=0.50, confidence=0.95),
            # 3 syl, raw=0.30 (100ms/syl -> if unanchored would stay rushed, etc.)
            AlignedWord(id="w1", text="아이티", status="aligned", start=0.52, end=0.88, confidence=0.95),
            # 2 syl, raw=[0.90..1.52]=0.62s (310ms/syl)
            AlignedWord(id="w2", text="오늘", status="aligned", start=0.90, end=1.52, confidence=0.95),
            # 2 syl, genuinely stretched: raw=[1.54..2.24]=0.70s? Use 1.18s -> raw=[1.14..2.32]=1.18s (590ms/syl),
            # expanded +80ms to end=2.40 (630ms/syl). Keep preceding compact so 3+ multi-syl median ~200-310.
            AlignedWord(id="w3", text="내일", status="aligned", start=1.54, end=2.40, confidence=0.94),
            AlignedWord(id="w4", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="개발자입니다", status="aligned", start=0.05, end=0.50,
                raw_start=0.05, raw_end=0.50, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="아이티", status="aligned", start=0.52, end=0.88,
                raw_start=0.52, raw_end=0.88, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="오늘", status="aligned", start=0.90, end=1.52,
                raw_start=0.90, raw_end=1.52, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="내일", status="aligned", start=1.54, end=2.40,
                raw_start=1.54, raw_end=2.32, raw_confidence=0.94,
                boundary_note="expanded_right_only",
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w4", text="미확인", status="uncertain", raw_confidence=0.2,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )
    # Wait: w3 raw dur=0.78 -> 390ms/syl >= 380ms and >= median(120, 75, 310 -> median~215)*1.55=333ms!
    # Verify exact TempoEdit rate uses anchored raw duration (0.78s = 390ms/syl), NOT expanded 0.86s (430ms/syl).
    f0_multi = [
        PitchFrame(
            time=round(i * 0.01, 4),
            f0_hz=180.0 if 0.05 <= i * 0.01 <= 2.32 else None,
            voiced=0.05 <= i * 0.01 <= 2.32,
            confidence=0.9 if 0.05 <= i * 0.01 <= 2.32 else 0.1,
            issue=None if 0.05 <= i * 0.01 <= 2.32 else "unvoiced",
        )
        for i in range(round(duration * sr) // 160 + 1)
    ]
    te_multi = plan_tempo_edits(y_pcm, multi_align, f0_multi, set(), (), sr=sr)
    te_w3 = [te for te in te_multi if te.word_id == "w3"]
    assert len(te_w3) == 1
    assert te_w3[0].end_sample == round(2.32 * sr)
    # Expected median_ms_per_syl over [75, 120, 310, 390] = 215.0;
    # target_ms = max(260.0, 215*1.22=262.3) = 262.3; anchored rate = 390 / 262.3 = 1.486 -> clipped 1.28?
    # Keep rate < 1.28 so raw vs expanded difference is directly observable: 390 / 320 -> adjust w0 dur to yield ~1.20!
    assert te_w3[0].rate == pytest.approx(round(min(1.28, max(1.12, 390.0 / 262.3)), 4), abs=1e-4)

    _y_out, multi_map, _ = apply_time_edits(y_pcm, multi_align, f0_multi, [], te_multi, sr=sr)
    assert any(
        s.kind == "tempo_adjusted"
        and abs(s.source_start - (1.54 + 0.025)) <= 1e-3
        and abs(s.source_end - (2.32 - 0.04)) <= 1e-3
        for s in multi_map
    )
    assert any(
        s.kind == "protected_uncertain"
        and abs(s.source_start - 2.32) <= 1e-3
        and s.source_end >= duration - 0.005
        for s in multi_map
    )
    # Guarded end 2.28s maps exactly to end of tempo_adjusted core (before preserved 2.28..2.32 & protected 2.32..2.6)
    core_w3 = [s for s in multi_map if s.kind == "tempo_adjusted" and abs(s.source_end - 2.28) <= 1e-3][0]
    assert map_source_to_output(2.28, multi_map) == pytest.approx(core_w3.output_end, abs=1e-4)


def test_p1_partial_missing_or_invalid_raw_bounds_fails_closed():
    from app.prosody_analysis import plan_word_prosody
    from app.time_scale import (
        TempoEdit,
        apply_time_edits,
        plan_tempo_edits,
        validated_anchored_word_bounds,
    )

    sr = 16000
    duration = 2.4
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    for s0, s1 in ((0.08, 0.55), (0.65, 1.85), (1.90, 2.35)):
        m = (t >= s0) & (t <= s1)
        y[m] = 0.25 * np.sin(2 * np.pi * 180.0 * t[m]) + 0.08 * np.sin(2 * np.pi * 360.0 * t[m])
    wav = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    b64 = base64.b64encode(wav).decode("ascii")
    y_pcm = read_wav(wav)
    f0 = source_pitch(wav)

    # 1) Legacy worker partial response WITHOUT diagnostic_words:
    # schema still accepts it (API compatibility), while uncertain-adjacent words MUST fail closed!
    legacy_partial = AlignmentAnalysis(
        transcript="오늘 설명을 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="오늘", status="aligned", start=0.08, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="설명을", status="aligned", start=0.65, end=1.85, confidence=0.95),
            AlignedWord(id="w2", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=None,
        reason="이전 워커 부분 정렬",
    )
    assert validated_anchored_word_bounds(0, legacy_partial) == pytest.approx((0.08, 0.55), abs=1e-6)
    assert validated_anchored_word_bounds(1, legacy_partial) is None
    assert plan_tempo_edits(y_pcm, legacy_partial, f0, set(), (), sr=sr) == []

    plans_legacy = plan_word_prosody(legacy_partial, f0)
    assert plans_legacy[1].action == "keep"
    assert "원시 경계" in plans_legacy[1].reason

    res_legacy = synthesize_and_verify_prosody(
        wav, legacy_partial, f0, tone="부드럽게", purpose="자기소개", adjust_tempo=True
    )
    assert res_legacy.status == "uncertain"
    assert res_legacy.audio_changed is False
    assert res_legacy.diagnostics is not None
    assert res_legacy.diagnostics.decision_code == "raw_boundary_missing_guard"
    assert res_legacy.diagnostics.words[1].reason_code == "raw_boundary_missing_guard"
    assert res_legacy.diagnostics.words[1].tempo_adjustable is False

    # Even if apply_time_edits is handed a manual TempoEdit for an unverified uncertain-adjacent word,
    # it must emit it verbatim inside protected_uncertain rather than stretching it.
    manual_te = [TempoEdit(word_index=1, word_id="w1", start_sample=int(0.65 * sr), end_sample=int(1.85 * sr), rate=1.20, kind="stretched_shorten")]
    y_manual_out, map_manual, _ = apply_time_edits(y_pcm, legacy_partial, f0, [], manual_te, sr=sr)
    assert np.array_equal(y_manual_out, y_pcm)
    assert all(seg.kind != "tempo_adjusted" for seg in map_manual)
    assert any(
        seg.kind == "protected_uncertain" and seg.source_start <= 0.65 + 1e-3 and seg.source_end >= 1.85 - 1e-3
        for seg in map_manual
    )
    assert any(
        seg.kind == "protected_uncertain" and seg.source_start <= 1.85 + 1e-3 and seg.source_end >= 2.39
        for seg in map_manual
    )

    # HTTP /voice/prosody/v2/analyze also preserves 200 compatibility and fails closed on legacy worker payload
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        transport = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=legacy_partial.model_dump(mode="json"))
            )
        )
        api_server.app.state.model_client = transport
        try:
            resp = client.post(
                "/voice/prosody/v2/analyze",
                json={
                    "schema_version": 2,
                    "wav_base64": b64,
                    "transcript": "오늘 설명을 미확인",
                    "adjust_tempo": True,
                },
            )
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["status"] == "uncertain"
            assert payload["audio_changed"] is False
            assert payload["diagnostics"]["decision_code"] == "raw_boundary_missing_guard"
        finally:
            client.portal.call(transport.aclose)

    # 2) Partial omission & invalid raw bounds fail closed too:
    bad_variants = [
        # raw_end omitted
        AlignmentWordDiagnostic(
            word_id="w1", text="설명을", status="aligned", start=0.65, end=1.85,
            raw_start=0.65, raw_end=None, raw_confidence=0.95,
            diagnostic_code="align_ok", diagnostic_note="partial missing",
        ),
        # raw_start omitted
        AlignmentWordDiagnostic(
            word_id="w1", text="설명을", status="aligned", start=0.65, end=1.85,
            raw_start=None, raw_end=1.85, raw_confidence=0.95,
            diagnostic_code="align_ok", diagnostic_note="partial missing",
        ),
        # malformed: raw_end > word.end on right-uncertain word
        AlignmentWordDiagnostic(
            word_id="w1", text="설명을", status="aligned", start=0.65, end=1.85,
            raw_start=0.65, raw_end=1.95, raw_confidence=0.95,
            diagnostic_code="align_ok", diagnostic_note="invalid overshoot",
        ),
        # malformed: word_id mismatch
        AlignmentWordDiagnostic(
            word_id="wx", text="설명을", status="aligned", start=0.65, end=1.85,
            raw_start=0.65, raw_end=1.85, raw_confidence=0.95,
            diagnostic_code="align_ok", diagnostic_note="id mismatch",
        ),
    ]
    base_d0 = AlignmentWordDiagnostic(
        word_id="w0", text="오늘", status="aligned", start=0.08, end=0.55,
        raw_start=0.08, raw_end=0.55, raw_confidence=0.95,
        diagnostic_code="align_ok", diagnostic_note="ok",
    )
    base_d2 = AlignmentWordDiagnostic(
        word_id="w2", text="미확인", status="uncertain", raw_confidence=0.0,
        diagnostic_code="align_uncertain", diagnostic_note="unc",
    )
    for bad_w1 in bad_variants:
        bad_align = legacy_partial.model_copy(update={"diagnostic_words": [base_d0, bad_w1, base_d2]})
        assert validated_anchored_word_bounds(1, bad_align) is None
        assert plan_tempo_edits(y_pcm, bad_align, f0, set(), (), sr=sr) == []
        res_bad = synthesize_and_verify_prosody(wav, bad_align, f0, adjust_tempo=True)
        assert res_bad.status == "uncertain" and res_bad.audio_changed is False
        assert res_bad.diagnostics is not None
        assert res_bad.diagnostics.decision_code == "raw_boundary_missing_guard"


def test_p2_low_cov_baseline_18_frames_2_of_2_words_reports_frame_holdback_not_word_shortage():
    sr = 16000
    duration = 2.0
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = 0.25 * np.sin(2 * np.pi * 185.0 * t)
    wav = audio_pipeline.wav_bytes((y * 32767.0).astype("<i2").tobytes())

    # 2 aligned of 5 words (< 50% low coverage), each with valid raw bounds and 9 guarded frames
    # (total 18 guarded frames < 25 required for low-coverage sentence baseline,
    # even though uncertain tail has 60 voiced frames and per-word check is 2/2 passed!).
    low_cov_18 = AlignmentAnalysis(
        transcript="하루만 오늘 하나 둘 셋",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.10, end=0.22, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.28, end=0.42, confidence=0.95),
            AlignedWord(id="w2", text="하나", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w3", text="둘", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w4", text="셋", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="하루만", status="aligned", start=0.10, end=0.22,
                raw_start=0.10, raw_end=0.22, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.28, end=0.42,
                raw_start=0.28, raw_end=0.42, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="하나", status="uncertain", raw_confidence=0.1,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="둘", status="uncertain", raw_confidence=0.1,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
            AlignmentWordDiagnostic(
                word_id="w4", text="셋", status="uncertain", raw_confidence=0.1,
                diagnostic_code="align_local_sim_low", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )

    frames: list[PitchFrame] = []
    for i in range(round(duration * sr) // 160 + 1):
        tt = round(i * 0.01, 4)
        # w0 guarded is [0.10, 0.22] (not next to uncertain) -> cap 9 voiced frames [0.11..0.19]
        # w1 guarded is [0.28, 0.38] (right uncertain -> -40ms) -> cap 9 voiced frames [0.29..0.37]
        # uncertain tail [0.60..1.19] -> 60 voiced frames
        if (0.11 <= tt <= 0.19) or (0.29 <= tt <= 0.37) or (0.60 <= tt <= 1.19):
            frames.append(PitchFrame(time=tt, f0_hz=185.0, voiced=True, confidence=0.9))
        else:
            frames.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))

    res = synthesize_and_verify_prosody(wav, low_cov_18, frames)
    assert res.status == "uncertain"
    assert res.audio_changed is False
    assert res.diagnostics is not None
    assert res.diagnostics.passed_word_count == 2
    assert res.diagnostics.denominator_word_count == 2
    assert res.diagnostics.required_word_count == 2
    assert res.diagnostics.decision_code == "partial_baseline_f0_insufficient"
    assert "2/2어절" in res.reason
    assert "실측 18프레임 / 필요 25프레임" in res.reason
    assert "어절이 부족" not in res.reason and "유효 음정(F0) 구간이 부족해(통과" not in res.reason
    assert "실측 18프레임 / 필요 25프레임" in res.diagnostics.decision_summary


def test_p2_short_word_exemption_never_masks_missing_raw_boundary():
    from app.prosody_analysis import plan_word_prosody

    sr = 16000
    duration = 2.0
    wav = audio()

    def build_slope_frames() -> list[PitchFrame]:
        out: list[PitchFrame] = []
        for i in range(round(duration * sr) // 160 + 1):
            tt = round(i * 0.01, 4)
            if 0.05 <= tt <= 0.45:
                # Natural falling-then-rising slope >= 2.2 st/s so w0 is naturally kept without emphasizing
                hz = 165.0 + 30.0 * ((tt - 0.05) / 0.40)
                out.append(PitchFrame(time=tt, f0_hz=round(hz, 2), voiced=True, confidence=0.9))
            elif 0.61 <= tt <= 0.63:
                # 3 valid F0 frames inside short monosyllable "제" (< 5)
                out.append(PitchFrame(time=tt, f0_hz=180.0, voiced=True, confidence=0.9))
            else:
                out.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))
        return out

    frames = build_slope_frames()

    # (a) Legacy worker partial without diagnostic_words: short monosyllable "제" (100ms < 160ms, 3 F0 frames)
    # adjacent to uncertain word must surface raw_boundary_missing_guard instead of short-word exemption!
    legacy_short = AlignmentAnalysis(
        transcript="오늘 제 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="오늘", status="aligned", start=0.05, end=0.45, confidence=0.95),
            AlignedWord(id="w1", text="제", status="aligned", start=0.60, end=0.70, confidence=0.92),
            AlignedWord(id="w2", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=None,
        reason="이전 워커 부분 정렬",
    )
    plans_legacy = plan_word_prosody(legacy_short, frames)
    assert "원시 경계" in plans_legacy[1].reason

    res_legacy = synthesize_and_verify_prosody(wav, legacy_short, frames)
    assert res_legacy.status == "uncertain"
    assert res_legacy.audio_changed is False
    assert res_legacy.diagnostics is not None
    assert res_legacy.diagnostics.excluded_short_word_count == 0
    assert res_legacy.diagnostics.denominator_word_count == 2
    assert res_legacy.diagnostics.passed_word_count == 1
    assert res_legacy.diagnostics.decision_code == "raw_boundary_missing_guard"
    assert res_legacy.diagnostics.words[1].reason_code == "raw_boundary_missing_guard"
    assert "원시 경계" in res_legacy.diagnostics.words[1].reason_detail
    assert "원시 경계" in res_legacy.reason

    # (b) Normal trusted partial with valid raw bounds for uncertain-adjacent short monosyllable "제":
    # legitimate short-word F0 exemption still applies.
    trusted_short = legacy_short.model_copy(
        update={
            "diagnostic_words": [
                AlignmentWordDiagnostic(
                    word_id="w0", text="오늘", status="aligned", start=0.05, end=0.45,
                    raw_start=0.05, raw_end=0.45, raw_confidence=0.95,
                    diagnostic_code="align_ok", diagnostic_note="정상",
                ),
                AlignmentWordDiagnostic(
                    word_id="w1", text="제", status="aligned", start=0.60, end=0.70,
                    raw_start=0.60, raw_end=0.70, raw_confidence=0.92,
                    diagnostic_code="align_ok", diagnostic_note="정상",
                ),
                AlignmentWordDiagnostic(
                    word_id="w2", text="미확인", status="uncertain", raw_confidence=None,
                    diagnostic_code="align_uncertain", diagnostic_note="미확인",
                ),
            ],
            "reason": "부분 정렬",
        }
    )
    res_trusted = synthesize_and_verify_prosody(wav, trusted_short, frames)
    assert res_trusted.status == "kept"
    assert res_trusted.audio_changed is False
    assert res_trusted.diagnostics is not None
    assert res_trusted.diagnostics.excluded_short_word_count == 1
    assert res_trusted.diagnostics.denominator_word_count == 1
    assert res_trusted.diagnostics.passed_word_count == 1
    assert res_trusted.diagnostics.words[1].reason_code == "kept_short_unadjustable_f0"

    # (c) Mixed case: w0 "제" (non-uncertain-adjacent, exempt) + w1 "오늘" (ok)
    # + w2 "그" (uncertain-adjacent short word with missing raw_end -> raw_boundary_missing_guard).
    mixed_frames: list[PitchFrame] = []
    for i in range(round(duration * sr) // 160 + 1):
        tt = round(i * 0.01, 4)
        if 0.06 <= tt <= 0.08:
            mixed_frames.append(PitchFrame(time=tt, f0_hz=175.0, voiced=True, confidence=0.9))
        elif 0.25 <= tt <= 0.65:
            hz = 165.0 + 30.0 * ((tt - 0.25) / 0.40)
            mixed_frames.append(PitchFrame(time=tt, f0_hz=round(hz, 2), voiced=True, confidence=0.9))
        elif 0.81 <= tt <= 0.83:
            mixed_frames.append(PitchFrame(time=tt, f0_hz=180.0, voiced=True, confidence=0.9))
        else:
            mixed_frames.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))

    mixed_align = AlignmentAnalysis(
        transcript="제 오늘 그 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="제", status="aligned", start=0.05, end=0.15, confidence=0.93),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.25, end=0.65, confidence=0.95),
            AlignedWord(id="w2", text="그", status="aligned", start=0.80, end=0.90, confidence=0.92),
            AlignedWord(id="w3", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="제", status="aligned", start=0.05, end=0.15,
                raw_start=0.05, raw_end=0.15, raw_confidence=0.93,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.25, end=0.65,
                raw_start=0.25, raw_end=0.65, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="그", status="aligned", start=0.80, end=0.90,
                raw_start=0.80, raw_end=None, raw_confidence=0.92,
                diagnostic_code="align_ok", diagnostic_note="부분 누락",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="미확인", status="uncertain", raw_confidence=None,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
        ],
        reason="혼합 부분 정렬",
    )
    res_mixed = synthesize_and_verify_prosody(wav, mixed_align, mixed_frames)
    assert res_mixed.status == "uncertain" and res_mixed.audio_changed is False
    assert res_mixed.diagnostics is not None
    assert res_mixed.diagnostics.excluded_short_word_count == 1
    assert res_mixed.diagnostics.denominator_word_count == 2
    assert res_mixed.diagnostics.passed_word_count == 1
    assert res_mixed.diagnostics.decision_code == "raw_boundary_missing_guard"
    assert res_mixed.diagnostics.words[0].reason_code == "kept_short_unadjustable_f0"
    assert res_mixed.diagnostics.words[2].reason_code == "raw_boundary_missing_guard"


def test_p2_sentence_raw_boundary_guard_preserved_across_all_paths_and_api():
    sr = 16000
    duration = 2.4
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # w0: "하루만" [0.10..0.48], w1: "오늘" [0.55..0.95], w2: "설명을" [1.05..1.55], w3: "미확인" [1.65..2.20]
    for s0, s1 in ((0.10, 0.48), (0.55, 0.95), (1.05, 1.55), (1.65, 2.20)):
        m = (t >= s0) & (t <= s1)
        y[m] = (
            0.25 * np.sin(2 * np.pi * 175.0 * t[m])
            + 0.09 * np.sin(2 * np.pi * 350.0 * t[m])
            + 0.04 * np.sin(2 * np.pi * 525.0 * t[m])
        )
    wav = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    b64 = base64.b64encode(wav).decode("ascii")
    y_src = read_wav(wav)

    legacy_partial_4 = AlignmentAnalysis(
        transcript="하루만 오늘 설명을 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.10, end=0.48, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.55, end=0.95, confidence=0.95),
            AlignedWord(id="w2", text="설명을", status="aligned", start=1.05, end=1.55, confidence=0.95),
            AlignedWord(id="w3", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=None,
        reason="이전 워커 부분 정렬",
    )

    # (a) Low global F0 (< 10 voiced frames) + legacy worker partial:
    # primary decision_code stays global_f0_insufficient, while sentence summary & notice preserve worker update warning.
    low_f0 = _sparse_low_voiced_f0(duration=duration, voiced_count=4)
    res_low = synthesize_and_verify_prosody(wav, legacy_partial_4, low_f0)
    assert res_low.status == "uncertain" and res_low.audio_changed is False
    assert res_low.diagnostics is not None
    assert res_low.diagnostics.decision_code == "global_f0_insufficient"
    assert res_low.diagnostics.raw_boundary_guarded_word_count == 1
    assert res_low.diagnostics.raw_boundary_guard_note is not None
    assert "원시 경계" in res_low.diagnostics.raw_boundary_guard_note
    assert "워커" in res_low.diagnostics.raw_boundary_guard_note
    assert "4/241프레임" in res_low.reason and "워커" in res_low.reason
    assert "4/241프레임" in res_low.diagnostics.decision_summary
    assert "워커" in res_low.diagnostics.decision_summary

    # (b) Mixed failure where F0 failure majority wins (2 F0 failures vs 1 missing raw boundary vs 1 pass):
    # primary decision_code stays f0_insufficient_words while missing raw-boundary notice stays preserved.
    mixed_fail_f0: list[PitchFrame] = []
    for i in range(round(duration * sr) // 160 + 1):
        tt = round(i * 0.01, 4)
        # w0 ("개발자", natural slope >= 2.2 st/s -> kept natural) passes;
        # w1 & w2 fail F0; w3 (right_unc & missing raw_end) -> raw_boundary_missing_guard
        if 0.10 <= tt <= 0.48:
            hz = 165.0 + 30.0 * ((tt - 0.10) / 0.38)
            mixed_fail_f0.append(PitchFrame(time=tt, f0_hz=round(hz, 2), voiced=True, confidence=0.9))
        elif 1.05 <= tt <= 1.55:
            mixed_fail_f0.append(PitchFrame(time=tt, f0_hz=175.0, voiced=True, confidence=0.9))
        elif 0.56 <= tt <= 0.57:
            mixed_fail_f0.append(PitchFrame(time=tt, f0_hz=175.0, voiced=True, confidence=0.9))
        else:
            mixed_fail_f0.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))

    mixed_fail_align = AlignmentAnalysis(
        transcript="개발자 오늘 내일 설명을 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="개발자", status="aligned", start=0.10, end=0.48, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.55, end=0.75, confidence=0.95),
            AlignedWord(id="w2", text="내일", status="aligned", start=0.80, end=1.00, confidence=0.95),
            AlignedWord(id="w3", text="설명을", status="aligned", start=1.05, end=1.55, confidence=0.95),
            AlignedWord(id="w4", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="개발자", status="aligned", start=0.10, end=0.48,
                raw_start=0.10, raw_end=0.48, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.55, end=0.75,
                raw_start=0.55, raw_end=0.75, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="내일", status="aligned", start=0.80, end=1.00,
                raw_start=0.80, raw_end=1.00, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="설명을", status="aligned", start=1.05, end=1.55,
                raw_start=1.05, raw_end=None, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="원시 종료 누락",
            ),
            AlignmentWordDiagnostic(
                word_id="w4", text="미확인", status="uncertain", raw_confidence=None,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )
    res_mixed_f0 = synthesize_and_verify_prosody(wav, mixed_fail_align, mixed_fail_f0)
    assert res_mixed_f0.status == "uncertain" and res_mixed_f0.audio_changed is False
    assert res_mixed_f0.diagnostics is not None
    assert res_mixed_f0.diagnostics.decision_code == "f0_insufficient_words"
    assert res_mixed_f0.diagnostics.passed_word_count == 1
    assert res_mixed_f0.diagnostics.denominator_word_count == 4
    assert res_mixed_f0.diagnostics.raw_boundary_guarded_word_count == 1
    assert res_mixed_f0.diagnostics.words[3].reason_code == "raw_boundary_missing_guard"
    assert "유효 음정(F0) 구간이 부족해" in res_mixed_f0.reason and "워커" in res_mixed_f0.reason
    assert "워커" in res_mixed_f0.diagnostics.decision_summary

    # (c) Partial adjustment succeeds on >=60% safe words while uncertain-adjacent w2 has missing raw boundary,
    # verified end-to-end over FastAPI /voice/prosody/v2/analyze!
    partial_with_missing_w2 = AlignmentAnalysis(
        transcript="하루만 오늘 설명을 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="하루만", status="aligned", start=0.10, end=0.48, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.55, end=0.95, confidence=0.95),
            AlignedWord(id="w2", text="설명을", status="aligned", start=1.05, end=1.55, confidence=0.95),
            AlignedWord(id="w3", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="하루만", status="aligned", start=0.10, end=0.48,
                raw_start=0.10, raw_end=0.48, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.55, end=0.95,
                raw_start=0.55, raw_end=0.95, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="설명을", status="aligned", start=1.05, end=1.55,
                raw_start=1.05, raw_end=None, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="원시 종료 누락",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="미확인", status="uncertain", raw_confidence=None,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )
    trusted_w2 = partial_with_missing_w2.model_copy(
        update={
            "diagnostic_words": [
                *(partial_with_missing_w2.diagnostic_words[:2]),
                AlignmentWordDiagnostic(
                    word_id="w2", text="설명을", status="aligned", start=1.05, end=1.55,
                    raw_start=1.05, raw_end=1.55, raw_confidence=0.95,
                    diagnostic_code="align_ok", diagnostic_note="정상",
                ),
                partial_with_missing_w2.diagnostic_words[3],
            ]
        }
    )

    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        # Run 1: partial_applied coexisting with missing raw_end on w2
        t1 = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=partial_with_missing_w2.model_dump(mode="json"))
            )
        )
        api_server.app.state.model_client = t1
        try:
            r_mixed = client.post(
                "/voice/prosody/v2/analyze",
                json={
                    "schema_version": 2,
                    "wav_base64": b64,
                    "transcript": "하루만 오늘 설명을 미확인",
                    "tone": "부드럽게",
                    "purpose": "기한 연장 부탁",
                },
            )
            assert r_mixed.status_code == 200
            wire_mixed = r_mixed.json()
            assert wire_mixed["status"] == "partial"
            assert wire_mixed["audio_changed"] is True
            assert wire_mixed["word_plans"][0]["applied"] is True
            assert wire_mixed["word_plans"][2]["applied"] is False
            out_pcm = read_wav(base64.b64decode(wire_mixed["wav_base64"]))
            # Entire unverified w2 + uncertain w3 stay 100% bit-exact original
            assert np.array_equal(out_pcm[int(1.05 * sr) :], y_src[int(1.05 * sr) :])
            diag_m = wire_mixed["diagnostics"]
            assert diag_m["decision_code"] == "partial_applied"
            assert diag_m["passed_word_count"] == 2 and diag_m["required_word_count"] == 2
            assert diag_m["raw_boundary_guarded_word_count"] == 1
            assert "원시 경계" in diag_m["raw_boundary_guard_note"]
            assert "워커" in diag_m["raw_boundary_guard_note"]
            assert "워커" in wire_mixed["reason"]
            assert "워커" in diag_m["decision_summary"]
            assert diag_m["words"][2]["reason_code"] == "raw_boundary_missing_guard"
        finally:
            client.portal.call(t1.aclose)

        # (d) Normal trusted-boundary control omits the guard notice keys on the wire
        t2 = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=trusted_w2.model_dump(mode="json"))
            )
        )
        api_server.app.state.model_client = t2
        try:
            r_ok = client.post(
                "/voice/prosody/v2/analyze",
                json={
                    "schema_version": 2,
                    "wav_base64": b64,
                    "transcript": "하루만 오늘 설명을 미확인",
                    "tone": "부드럽게",
                    "purpose": "기한 연장 부탁",
                },
            )
            assert r_ok.status_code == 200
            wire_ok = r_ok.json()
            assert wire_ok["status"] == "partial"
            assert wire_ok["audio_changed"] is True
            assert "raw_boundary_guarded_word_count" not in wire_ok["diagnostics"]
            assert "raw_boundary_guard_note" not in wire_ok["diagnostics"]
            assert "워커" not in wire_ok["reason"]
        finally:
            client.portal.call(t2.aclose)


def test_p2_long_sentence_summary_preserves_all_outcomes_and_guard_notice_within_limits(monkeypatch):
    from app.prosody_analysis import _compose_outcome_summary, _raw_boundary_guard_notice

    long_adj = [f"아주긴억양조정대상어절번호{i:02d}입니다" for i in range(10)]
    long_tempo = [f"길게늘어진말빠르기어절{i}" for i in range(4)]
    long_reverted = [f"검증실패로원복된어절{i}" for i in range(3)]
    guard_note = _raw_boundary_guard_notice(2)

    summary_300 = _compose_outcome_summary(
        is_partial=True,
        has_uncertain_english=False,
        adjusted_words_list=long_adj,
        pauses_shortened=2,
        total_pause_removed_ms=540,
        tempo_words_list=long_tempo,
        reverted_words_list=long_reverted,
        raw_guard_note=guard_note,
        max_len=300,
    )
    reason_500 = _compose_outcome_summary(
        is_partial=True,
        has_uncertain_english=False,
        adjusted_words_list=long_adj,
        pauses_shortened=2,
        total_pause_removed_ms=540,
        tempo_words_list=long_tempo,
        reverted_words_list=long_reverted,
        raw_guard_note=guard_note,
        max_len=500,
    )
    assert len(summary_300) <= 300 and len(reason_500) <= 500
    for text in (summary_300, reason_500):
        assert "10어절" in text or "외 " in text
        assert "2곳" in text and "540ms" in text
        assert "속도 4어절" in text or "말 빠르기" in text
        assert "검증 원복 3어절" in text or "검증 기준 미달" in text
        assert "원시 경계" in text and "워커" in text

    # Truthfulness check: unperformed outcomes are never fabricated into the summary
    pitch_only = _compose_outcome_summary(
        is_partial=False,
        has_uncertain_english=False,
        adjusted_words_list=long_adj,
        pauses_shortened=0,
        total_pause_removed_ms=0,
        tempo_words_list=[],
        reverted_words_list=[],
        raw_guard_note=None,
        max_len=300,
    )
    assert len(pitch_only) <= 300 and "외 8어절" in pitch_only
    assert "쉼" not in pitch_only and "속도" not in pitch_only and "원복" not in pitch_only and "워커" not in pitch_only

    # End-to-end synthesize_and_verify_prosody + JSON wire round-trip with pause + tempo + pitch + revert + missing raw
    sr = 16000
    duration = 4.2
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # w0 [0.10..0.55]: long adjusted word; w1 [1.35..2.50]: 2-syl stretched word ("오늘", 1.15s=575ms/syl -> tempo!),
    # (silent pause [0.55..1.35] = 0.80s -> pause_shortened!);
    # w2 [2.60..3.00]: reverted verification failure word (keep 25ms gap so isolated);
    # w3 [3.10..3.50]: uncertain-adjacent with missing raw_end -> raw_boundary_missing_guard;
    # w4 [3.60..4.05]: uncertain
    for s0, s1 in ((0.10, 0.55), (1.35, 2.50), (2.60, 3.00), (3.10, 3.50), (3.60, 4.05)):
        m = (t >= s0) & (t <= s1)
        y[m] = (
            0.25 * np.sin(2 * np.pi * 175.0 * t[m])
            + 0.09 * np.sin(2 * np.pi * 350.0 * t[m])
            + 0.04 * np.sin(2 * np.pi * 525.0 * t[m])
        )
    wav = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    base_f0 = source_pitch(wav)

    long_w0 = "아주길고복잡한억양조정대상어절일이삼사오육칠팔구십부분은"
    long_w2 = "검증실패로원본복귀해야하는길고긴어절일이삼사오육칠입니다"
    long_w3 = "미확인인접원시경계누락된매우긴어절일이삼사오육칠팔구십"
    e2e_align = AlignmentAnalysis(
        transcript=f"{long_w0} 오늘 {long_w2} {long_w3} 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text=long_w0, status="aligned", start=0.10, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=1.35, end=2.50, confidence=0.95),
            AlignedWord(id="w2", text=long_w2, status="aligned", start=2.60, end=3.00, confidence=0.95),
            AlignedWord(id="w3", text=long_w3, status="aligned", start=3.10, end=3.50, confidence=0.95),
            AlignedWord(id="w4", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text=long_w0, status="aligned", start=0.10, end=0.55,
                raw_start=0.10, raw_end=0.55, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=1.35, end=2.50,
                raw_start=1.35, raw_end=2.50, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text=long_w2, status="aligned", start=2.60, end=3.00,
                raw_start=2.60, raw_end=3.00, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text=long_w3, status="aligned", start=3.10, end=3.50,
                raw_start=3.10, raw_end=None, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="원시 종료 누락",
            ),
            AlignmentWordDiagnostic(
                word_id="w4", text="미확인", status="uncertain", raw_confidence=None,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )
    custom_p = [
        WordProsodyPlan(word_id="w0", text=long_w0, action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w1", text="오늘", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w2", text=long_w2, action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w3", text=long_w3, action="keep", reason="보류"),
        WordProsodyPlan(word_id="w4", text="미확인", action="keep", reason="미확인"),
    ]
    real_source_pitch = prosody.source_pitch

    def mock_sp_revert_w2(wav_bytes: bytes) -> list[PitchFrame]:
        out_f = real_source_pitch(wav_bytes)
        # Drop F0 inside w2 [2.60..3.00] on the pitch-resynthesized attempt (dur == 4.2s)
        # so w2 rolls back to original while w0 stays applied!
        if abs(len(read_wav(wav_bytes)) / sr - duration) < 1e-3:
            return [
                f.model_copy(update={"f0_hz": None, "voiced": False, "issue": "unvoiced"})
                if 2.60 <= f.time <= 3.00
                else f
                for f in out_f
            ]
        return out_f

    monkeypatch.setattr(prosody, "source_pitch", mock_sp_revert_w2)
    res_e2e = synthesize_and_verify_prosody(
        wav,
        e2e_align,
        base_f0,
        custom_plans=custom_p,
        shorten_pauses=True,
        adjust_tempo=True,
    )
    wire_e2e = res_e2e.model_dump(mode="json")
    ProsodyAnalysis.model_validate(wire_e2e)
    assert wire_e2e["status"] == "partial" and wire_e2e["audio_changed"] is True
    diag_e2e = wire_e2e["diagnostics"]
    assert diag_e2e["pauses_shortened"] == 1
    assert diag_e2e["tempo_adjusted_words"] >= 1
    assert diag_e2e["reverted_word_count"] == 1
    assert diag_e2e["raw_boundary_guarded_word_count"] == 1
    assert len(wire_e2e["reason"]) <= 500
    assert len(diag_e2e["decision_summary"]) <= 300
    for txt in (wire_e2e["reason"], diag_e2e["decision_summary"]):
        assert "ms" in txt
        assert ("속도" in txt or "말 빠르기" in txt)
        assert ("원복" in txt or "검증" in txt)
        assert "원시 경계" in txt and "워커" in txt

    # Kept natural + missing raw boundary: summary & reason preserve worker update notice within 300/500
    kept_frames: list[PitchFrame] = []
    for i in range(round(duration * sr) // 160 + 1):
        tt = round(i * 0.01, 4)
        if 0.10 <= tt <= 0.55:
            hz = 165.0 + 30.0 * ((tt - 0.10) / 0.45)
            kept_frames.append(PitchFrame(time=tt, f0_hz=round(hz, 2), voiced=True, confidence=0.9))
        elif 1.35 <= tt <= 1.80:
            hz = 165.0 + 25.0 * ((tt - 1.35) / 0.45)
            kept_frames.append(PitchFrame(time=tt, f0_hz=round(hz, 2), voiced=True, confidence=0.9))
        else:
            kept_frames.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))

    monkeypatch.setattr(prosody, "source_pitch", real_source_pitch)
    kept_align = e2e_align.model_copy(
        update={
            "words": [
                AlignedWord(id="w0", text=long_w0, status="aligned", start=0.10, end=0.55, confidence=0.95),
                AlignedWord(id="w1", text="오늘", status="aligned", start=1.35, end=1.80, confidence=0.95),
                e2e_align.words[3],
                e2e_align.words[4],
            ],
            "diagnostic_words": [
                e2e_align.diagnostic_words[0],
                AlignmentWordDiagnostic(
                    word_id="w1", text="오늘", status="aligned", start=1.35, end=1.80,
                    raw_start=1.35, raw_end=1.80, raw_confidence=0.95,
                    diagnostic_code="align_ok", diagnostic_note="정상",
                ),
                e2e_align.diagnostic_words[3],
                e2e_align.diagnostic_words[4],
            ],
            "transcript": f"{long_w0} 오늘 {long_w3} 미확인",
        }
    )
    res_kept = synthesize_and_verify_prosody(wav, kept_align, kept_frames)
    wire_kept = res_kept.model_dump(mode="json")
    assert wire_kept["status"] == "kept"
    assert wire_kept["diagnostics"]["decision_code"] == "kept_natural"
    assert wire_kept["diagnostics"]["raw_boundary_guarded_word_count"] == 1
    assert len(wire_kept["diagnostics"]["decision_summary"]) <= 300 and len(wire_kept["reason"]) <= 500
    assert "원시 경계" in wire_kept["reason"] and "워커" in wire_kept["diagnostics"]["decision_summary"]

    # Partial baseline holdback (18/25 frames, 2/3 passed) + missing raw boundary:
    # preserves both "실측 18프레임 / 필요 25프레임" and worker notice within limits
    hold_frames: list[PitchFrame] = []
    for i in range(round(duration * sr) // 160 + 1):
        tt = round(i * 0.01, 4)
        if (0.11 <= tt <= 0.19) or (1.36 <= tt <= 1.44):
            hold_frames.append(PitchFrame(time=tt, f0_hz=175.0, voiced=True, confidence=0.9))
        else:
            hold_frames.append(PitchFrame(time=tt, f0_hz=None, voiced=False, confidence=0.1, issue="unvoiced"))

    hold_align = AlignmentAnalysis(
        transcript=f"{long_w0} 오늘 {long_w3} 하나 둘 셋 넷",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text=long_w0, status="aligned", start=0.10, end=0.22, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=1.35, end=1.47, confidence=0.95),
            AlignedWord(id="w2", text=long_w3, status="aligned", start=3.10, end=3.50, confidence=0.95),
            AlignedWord(id="w3", text="하나", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w4", text="둘", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w5", text="셋", status="uncertain", start=None, end=None, confidence=0.0),
            AlignedWord(id="w6", text="넷", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text=long_w0, status="aligned", start=0.10, end=0.22,
                raw_start=0.10, raw_end=0.22, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=1.35, end=1.47,
                raw_start=1.35, raw_end=1.47, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text=long_w3, status="aligned", start=3.10, end=3.50,
                raw_start=3.10, raw_end=None, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="원시 종료 누락",
            ),
            *[
                AlignmentWordDiagnostic(
                    word_id=f"w{k}", text=tok, status="uncertain", raw_confidence=None,
                    diagnostic_code="align_uncertain", diagnostic_note="미확인",
                )
                for k, tok in ((3, "하나"), (4, "둘"), (5, "셋"), (6, "넷"))
            ],
        ],
        reason="부분 정렬",
    )
    res_hold = synthesize_and_verify_prosody(wav, hold_align, hold_frames)
    wire_hold = res_hold.model_dump(mode="json")
    assert wire_hold["status"] == "uncertain"
    assert wire_hold["diagnostics"]["decision_code"] == "partial_baseline_f0_insufficient"
    assert wire_hold["diagnostics"]["raw_boundary_guarded_word_count"] == 1
    assert len(wire_hold["diagnostics"]["decision_summary"]) <= 300 and len(wire_hold["reason"]) <= 500
    assert "실측 18프레임 / 필요 25프레임" in wire_hold["reason"]
    assert "원시 경계" in wire_hold["diagnostics"]["decision_summary"]
    assert "워커" in wire_hold["diagnostics"]["decision_summary"]


def test_p2_reverted_pitch_vs_tempo_applied_consistency_and_api_wire(monkeypatch):
    """Distinguish pitch-rollback vs tempo-applied across summary, word diag, word_plans, and API."""
    from app.prosody_analysis import _compose_outcome_summary

    sr = 16000
    duration = 4.2
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    y = np.zeros_like(t, dtype=np.float64)
    # 5-word audio with median 225ms/syl so w1 and w2 ("오늘", 500ms/syl) trigger tempo cleanly,
    # while w0 ("설명", 225ms/syl), w3 ("마무리", 150ms/syl), w4 ("이야기", 150ms/syl) stay unstretched/unrushed:
    # w0 [0.10..0.55]: "설명" -> pitch applied (no tempo)
    # w1 [0.65..1.65]: "오늘" -> tempo-only
    # w2 [1.75..2.75]: "오늘" -> pitch reverted on retry + tempo applied
    # w3 [2.85..3.30]: "마무리" -> pitch reverted ONLY (no tempo)
    # w4 [3.40..3.85]: "이야기" -> kept natural
    spans = ((0.10, 0.55), (0.65, 1.65), (1.75, 2.75), (2.85, 3.30), (3.40, 3.85))
    for s0, s1 in spans:
        m = (t >= s0) & (t <= s1)
        y[m] = (
            0.25 * np.sin(2 * np.pi * 175.0 * t[m])
            + 0.09 * np.sin(2 * np.pi * 350.0 * t[m])
            + 0.04 * np.sin(2 * np.pi * 525.0 * t[m])
        )
    wav = audio_pipeline.wav_bytes(np.clip(y * 32768.0, -32768, 32767).astype("<i2").tobytes())
    base_f0 = source_pitch(wav)
    real_source_pitch = prosody.source_pitch

    # 1) Same word pitch-reverted + tempo-applied (w0 pitch applied, w2="오늘" pitch-reverted + tempo-applied)
    same_word_align = AlignmentAnalysis(
        transcript="설명 말하기 오늘",
        duration_seconds=duration,
        status="candidate",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="설명", status="aligned", start=0.10, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="말하기", status="aligned", start=0.70, end=1.15, confidence=0.95),
            AlignedWord(id="w2", text="오늘", status="aligned", start=1.90, end=2.95, confidence=0.95),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="설명", status="aligned", start=0.10, end=0.55,
                raw_start=0.10, raw_end=0.55, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="말하기", status="aligned", start=0.70, end=1.15,
                raw_start=0.70, raw_end=1.15, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="오늘", status="aligned", start=1.90, end=2.95,
                raw_start=1.90, raw_end=2.95, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
        ],
        reason="전체 후보",
    )
    y_same = np.zeros_like(t, dtype=np.float64)
    for s0, s1 in ((0.10, 0.55), (0.70, 1.15), (1.90, 2.95)):
        m = (t >= s0) & (t <= s1)
        y_same[m] = (
            0.25 * np.sin(2 * np.pi * 175.0 * t[m])
            + 0.09 * np.sin(2 * np.pi * 350.0 * t[m])
            + 0.04 * np.sin(2 * np.pi * 525.0 * t[m])
        )
    wav_same = audio_pipeline.wav_bytes(np.clip(y_same * 32768.0, -32768, 32767).astype("<i2").tobytes())
    base_same_f0 = source_pitch(wav_same)

    calls_same = {"n": 0}

    def mock_sp_revert_w2_same(wav_bytes: bytes) -> list[PitchFrame]:
        out_f = real_source_pitch(wav_bytes)
        if abs(len(read_wav(wav_bytes)) / sr - duration) < 1e-3:
            calls_same["n"] += 1
            if calls_same["n"] == 1:
                # Force w2 [1.90..2.95] to fail first pitch verification attempt -> partial retry rollback
                return [
                    f.model_copy(update={"f0_hz": None, "voiced": False, "issue": "unvoiced"})
                    if 1.90 <= f.time <= 2.95
                    else f
                    for f in out_f
                ]
        return out_f

    monkeypatch.setattr(prosody, "source_pitch", mock_sp_revert_w2_same)
    custom_same = [
        WordProsodyPlan(word_id="w0", text="설명", action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w1", text="말하기", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w2", text="오늘", action="emphasize", target_semitones=1.5, reason="강조"),
    ]
    res_same = synthesize_and_verify_prosody(
        wav_same,
        same_word_align,
        base_same_f0,
        custom_plans=custom_same,
        adjust_tempo=True,
    )
    wire_same = res_same.model_dump(mode="json")
    ProsodyAnalysis.model_validate(wire_same)
    assert wire_same["status"] == "applied" and wire_same["audio_changed"] is True
    diag_same = wire_same["diagnostics"]
    assert diag_same["reverted_word_count"] == 1
    assert diag_same["tempo_adjusted_words"] == 1
    assert diag_same["applied_word_count"] == 2
    w2_diag = diag_same["words"][2]
    assert w2_diag["outcome"] == "reverted_verification_failed"
    assert w2_diag["tempo_applied"] is True
    assert w2_diag["tempo_rate"] > 1.0
    assert "억양만 원본으로 복귀" in w2_diag["reason_detail"]
    assert "말 빠르기 조절" in w2_diag["reason_detail"]
    assert "원본 음성을 유지했습니다" not in w2_diag["reason_detail"]
    assert "원본을 유지했습니다" not in w2_diag["reason_detail"]
    w2_plan = wire_same["word_plans"][2]
    assert w2_plan["action"] == "keep" and w2_plan["applied"] is False
    assert "억양은 원본으로 복귀" in w2_plan["reason"]
    assert "말 빠르기 조절" in w2_plan["reason"]
    assert len(wire_same["reason"]) <= 500 and len(diag_same["decision_summary"]) <= 300
    for txt in (wire_same["reason"], diag_same["decision_summary"]):
        assert "억양만 원본으로 복귀하고 말 빠르기만 다듬었습니다" in txt
        assert "어절(오늘)은 원본을 유지했습니다" not in txt

    # Verify same scenario over FastAPI /voice/prosody/v2/analyze
    calls_same["n"] = 0
    monkeypatch.setattr(prosody, "plan_word_prosody", lambda _w, _f, tone, purpose: custom_same)
    b64_same = base64.b64encode(wav_same).decode()
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        transport = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=same_word_align.model_dump(mode="json"))
            )
        )
        api_server.app.state.model_client = transport
        try:
            api_res = client.post(
                "/voice/prosody/v2/analyze",
                json={
                    "schema_version": 2,
                    "wav_base64": b64_same,
                    "transcript": same_word_align.transcript,
                    "tone": "부드럽게",
                    "purpose": "자기소개",
                    "adjust_tempo": True,
                },
            )
            assert api_res.status_code == 200
            api_wire = api_res.json()
            ProsodyAnalysis.model_validate(api_wire)
            assert api_wire["diagnostics"]["words"][2]["tempo_applied"] is True
            assert "억양만 원본으로 복귀" in api_wire["diagnostics"]["words"][2]["reason_detail"]
            assert "억양만 원본으로 복귀하고 말 빠르기만 다듬었습니다" in api_wire["diagnostics"]["decision_summary"]
        finally:
            client.portal.call(transport.aclose)

    monkeypatch.setattr(prosody, "source_pitch", real_source_pitch)

    # 2) Pitch-reverted ONLY (w2 has no tempo edit)
    calls_rev_only = {"n": 0}

    def mock_sp_rev_only(wav_bytes: bytes) -> list[PitchFrame]:
        out_f = real_source_pitch(wav_bytes)
        if abs(len(read_wav(wav_bytes)) / sr - duration) < 1e-3:
            calls_rev_only["n"] += 1
            if calls_rev_only["n"] == 1:
                return [
                    f.model_copy(update={"f0_hz": None, "voiced": False, "issue": "unvoiced"})
                    if 1.90 <= f.time <= 2.95
                    else f
                    for f in out_f
                ]
        return out_f

    monkeypatch.setattr(prosody, "source_pitch", mock_sp_rev_only)
    res_rev_only = synthesize_and_verify_prosody(
        wav_same,
        same_word_align,
        base_same_f0,
        custom_plans=custom_same,
        adjust_tempo=False,
    )
    wire_rev_only = res_rev_only.model_dump(mode="json")
    assert wire_rev_only["diagnostics"]["applied_word_count"] == 1
    assert wire_rev_only["diagnostics"]["reverted_word_count"] == 1
    assert wire_rev_only["diagnostics"]["tempo_adjusted_words"] == 0
    assert wire_rev_only["diagnostics"]["words"][2]["tempo_applied"] is False
    assert "원본" in wire_rev_only["diagnostics"]["words"][2]["reason_detail"]
    assert "어절(오늘)은 원본을 유지했습니다" in wire_rev_only["reason"]
    assert "말 빠르기" not in wire_rev_only["reason"]

    monkeypatch.setattr(prosody, "source_pitch", real_source_pitch)

    # 3) Multi-word with duplicate word text ("오늘" tempo-only at w1, "오늘" pitch-reverted+tempo at w2,
    #    and "마무리" pitch-reverted-only at w3)
    multi_align = AlignmentAnalysis(
        transcript="설명 오늘 오늘 마무리 이야기",
        duration_seconds=duration,
        status="candidate",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="설명", status="aligned", start=0.10, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.65, end=1.65, confidence=0.95),
            AlignedWord(id="w2", text="오늘", status="aligned", start=1.75, end=2.75, confidence=0.95),
            AlignedWord(id="w3", text="마무리", status="aligned", start=2.85, end=3.30, confidence=0.95),
            AlignedWord(id="w4", text="이야기", status="aligned", start=3.40, end=3.85, confidence=0.95),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="설명", status="aligned", start=0.10, end=0.55,
                raw_start=0.10, raw_end=0.55, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.65, end=1.65,
                raw_start=0.65, raw_end=1.65, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="오늘", status="aligned", start=1.75, end=2.75,
                raw_start=1.75, raw_end=2.75, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="마무리", status="aligned", start=2.85, end=3.30,
                raw_start=2.85, raw_end=3.30, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w4", text="이야기", status="aligned", start=3.40, end=3.85,
                raw_start=3.40, raw_end=3.85, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
        ],
        reason="전체 후보",
    )
    calls_multi = {"n": 0}

    def mock_sp_multi(wav_bytes: bytes) -> list[PitchFrame]:
        out_f = real_source_pitch(wav_bytes)
        if abs(len(read_wav(wav_bytes)) / sr - duration) < 1e-3:
            calls_multi["n"] += 1
            if calls_multi["n"] == 1:
                return [
                    f.model_copy(update={"f0_hz": None, "voiced": False, "issue": "unvoiced"})
                    if (1.75 <= f.time <= 2.75 or 2.85 <= f.time <= 3.30)
                    else f
                    for f in out_f
                ]
        return out_f

    monkeypatch.setattr(prosody, "source_pitch", mock_sp_multi)
    custom_multi = [
        WordProsodyPlan(word_id="w0", text="설명", action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w1", text="오늘", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w2", text="오늘", action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w3", text="마무리", action="fall_end", target_semitones=-1.5, reason="내림"),
        WordProsodyPlan(word_id="w4", text="이야기", action="keep", reason="유지"),
    ]
    res_multi = synthesize_and_verify_prosody(
        wav,
        multi_align,
        base_f0,
        custom_plans=custom_multi,
        adjust_tempo=True,
    )
    wire_multi = res_multi.model_dump(mode="json")
    ProsodyAnalysis.model_validate(wire_multi)
    diag_multi = wire_multi["diagnostics"]
    assert diag_multi["reverted_word_count"] == 2
    assert diag_multi["tempo_adjusted_words"] == 2
    assert diag_multi["applied_word_count"] == 3  # w0 pitch + w1 tempo + w2 tempo
    assert diag_multi["words"][1]["outcome"] == "adjusted"
    assert diag_multi["words"][1]["tempo_applied"] is True
    assert diag_multi["words"][2]["outcome"] == "reverted_verification_failed"
    assert diag_multi["words"][2]["tempo_applied"] is True
    assert "억양만 원본으로 복귀" in diag_multi["words"][2]["reason_detail"]
    assert diag_multi["words"][3]["outcome"] == "reverted_verification_failed"
    assert diag_multi["words"][3]["tempo_applied"] is False
    assert diag_multi["words"][4]["outcome"] == "kept_natural"
    assert diag_multi["words"][4]["tempo_applied"] is False
    assert wire_multi["word_plans"][0]["applied"] is True and wire_multi["word_plans"][0]["reason"] == "강조"
    assert wire_multi["word_plans"][1]["applied"] is False
    assert wire_multi["word_plans"][1]["reason"] == "억양은 원본을 유지하고 말 빠르기 조절(1.28x)만 적용했습니다."
    assert wire_multi["word_plans"][2]["applied"] is False
    assert wire_multi["word_plans"][2]["reason"] == "출력 음정 검증 기준 미달로 억양은 원본으로 복귀하고 말 빠르기 조절(1.28x)만 적용했습니다."
    assert "말 빠르기" not in wire_multi["word_plans"][3]["reason"]
    assert "원본을 유지했습니다" in wire_multi["word_plans"][3]["reason"]
    assert wire_multi["word_plans"][4]["reason"] == "유지"
    assert "말 빠르기(오늘)를 음높이 유지 상태로 다듬었습니다." in wire_multi["reason"]
    assert "어절(오늘)은 억양만 원본으로 복귀하고 말 빠르기만 다듬었습니다." in wire_multi["reason"]
    assert "억양·속도 미조정 어절과 무성음은 원본을 보존했습니다." in wire_multi["reason"]
    assert "비대상 어절과 무성음은 원본을 보존했습니다." not in wire_multi["reason"]
    assert "어절(마무리)은 원본을 유지했습니다." in wire_multi["reason"]

    monkeypatch.setattr(prosody, "source_pitch", real_source_pitch)

    # 3b) Same word has BOTH pitch applied AND tempo applied (w1 emphasized + stretched):
    # refreshed plan reason and word diagnostic detail append tempo rate ONCE without duplication.
    calls_both = {"n": 0}

    def mock_sp_ok(wav_bytes: bytes) -> list[PitchFrame]:
        calls_both["n"] += 1
        return real_source_pitch(wav_bytes)

    monkeypatch.setattr(prosody, "source_pitch", mock_sp_ok)
    custom_both = [
        WordProsodyPlan(word_id="w0", text="설명", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w1", text="오늘", action="emphasize", target_semitones=1.5, reason="핵심 강조"),
        WordProsodyPlan(word_id="w2", text="오늘", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w3", text="마무리", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w4", text="이야기", action="keep", reason="유지"),
    ]
    res_both = synthesize_and_verify_prosody(
        wav,
        multi_align,
        base_f0,
        custom_plans=custom_both,
        adjust_tempo=True,
    )
    wire_both = res_both.model_dump(mode="json")
    ProsodyAnalysis.model_validate(wire_both)
    assert wire_both["word_plans"][1]["applied"] is True
    assert wire_both["word_plans"][1]["reason"].count("말 빠르기 조절(1.28x)") == 1
    assert wire_both["diagnostics"]["words"][1]["tempo_applied"] is True
    assert wire_both["diagnostics"]["words"][1]["reason_detail"].count("말 빠르기 조절(1.28x)") == 1
    assert wire_both["word_plans"][0]["reason"] == "유지"
    assert "말 빠르기 조절" in wire_both["word_plans"][2]["reason"]

    # 3c) Full-alignment tempo-only sentence (pitch_applied=False): tempo-adjusted WordProsodyPlan updates
    # reason while untouched kept words preserve their plan reasons and summary omits pitch rollback.
    custom_tempo_only = [
        WordProsodyPlan(word_id="w0", text="설명", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w1", text="오늘", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w2", text="오늘", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w3", text="마무리", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w4", text="이야기", action="keep", reason="유지"),
    ]
    res_tempo_only = synthesize_and_verify_prosody(
        wav,
        multi_align,
        base_f0,
        custom_plans=custom_tempo_only,
        adjust_tempo=True,
    )
    wire_tempo_only = res_tempo_only.model_dump(mode="json")
    ProsodyAnalysis.model_validate(wire_tempo_only)
    assert wire_tempo_only["status"] == "applied"
    assert wire_tempo_only["diagnostics"]["applied_word_count"] == 2
    assert wire_tempo_only["diagnostics"]["reverted_word_count"] == 0
    assert wire_tempo_only["word_plans"][0]["reason"] == "유지"
    assert wire_tempo_only["word_plans"][1]["reason"] == "억양은 원본을 유지하고 말 빠르기 조절(1.28x)만 적용했습니다."
    assert wire_tempo_only["word_plans"][2]["reason"] == "억양은 원본을 유지하고 말 빠르기 조절(1.28x)만 적용했습니다."
    assert "원복" not in wire_tempo_only["reason"]

    monkeypatch.setattr(prosody, "source_pitch", real_source_pitch)

    # 3d) Partial-alignment mixed sentence over /voice/prosody/v2/analyze API with all 5 states
    partial_mix_align = AlignmentAnalysis(
        transcript="설명 오늘 오늘 마무리 이야기 미확인",
        duration_seconds=duration,
        status="partial",
        method="ctc-viterbi-candidate-v1",
        model_revision="a" * 40,
        words=[
            AlignedWord(id="w0", text="설명", status="aligned", start=0.10, end=0.55, confidence=0.95),
            AlignedWord(id="w1", text="오늘", status="aligned", start=0.65, end=1.65, confidence=0.95),
            AlignedWord(id="w2", text="오늘", status="aligned", start=1.75, end=2.75, confidence=0.95),
            AlignedWord(id="w3", text="마무리", status="aligned", start=2.85, end=3.30, confidence=0.95),
            AlignedWord(id="w4", text="이야기", status="aligned", start=3.40, end=3.85, confidence=0.95),
            AlignedWord(id="w5", text="미확인", status="uncertain", start=None, end=None, confidence=0.0),
        ],
        diagnostic_words=[
            AlignmentWordDiagnostic(
                word_id="w0", text="설명", status="aligned", start=0.10, end=0.55,
                raw_start=0.10, raw_end=0.55, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w1", text="오늘", status="aligned", start=0.65, end=1.65,
                raw_start=0.65, raw_end=1.65, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w2", text="오늘", status="aligned", start=1.75, end=2.75,
                raw_start=1.75, raw_end=2.75, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w3", text="마무리", status="aligned", start=2.85, end=3.30,
                raw_start=2.85, raw_end=3.30, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w4", text="이야기", status="aligned", start=3.40, end=3.85,
                raw_start=3.40, raw_end=3.85, raw_confidence=0.95,
                diagnostic_code="align_ok", diagnostic_note="정상",
            ),
            AlignmentWordDiagnostic(
                word_id="w5", text="미확인", status="uncertain", raw_confidence=None,
                diagnostic_code="align_uncertain", diagnostic_note="미확인",
            ),
        ],
        reason="부분 정렬",
    )
    calls_pmix = {"n": 0}

    def mock_sp_pmix(wav_bytes: bytes) -> list[PitchFrame]:
        out_f = real_source_pitch(wav_bytes)
        if abs(len(read_wav(wav_bytes)) / sr - duration) < 1e-3:
            calls_pmix["n"] += 1
            if calls_pmix["n"] == 1:
                return [
                    f.model_copy(update={"f0_hz": None, "voiced": False, "issue": "unvoiced"})
                    if (1.75 <= f.time <= 2.75 or 2.85 <= f.time <= 3.30)
                    else f
                    for f in out_f
                ]
        return out_f

    custom_pmix = [
        WordProsodyPlan(word_id="w0", text="설명", action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w1", text="오늘", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w2", text="오늘", action="emphasize", target_semitones=1.5, reason="강조"),
        WordProsodyPlan(word_id="w3", text="마무리", action="fall_end", target_semitones=-1.5, reason="내림"),
        WordProsodyPlan(word_id="w4", text="이야기", action="keep", reason="유지"),
        WordProsodyPlan(word_id="w5", text="미확인", action="keep", reason="미확인"),
    ]
    monkeypatch.setattr(prosody, "source_pitch", mock_sp_pmix)
    monkeypatch.setattr(prosody, "plan_word_prosody", lambda _w, _f, tone, purpose: custom_pmix)
    b64_pmix = base64.b64encode(wav).decode()
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + "a" * 32}) as client:
        transport = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json=partial_mix_align.model_dump(mode="json"))
            )
        )
        api_server.app.state.model_client = transport
        try:
            pmix_res = client.post(
                "/voice/prosody/v2/analyze",
                json={
                    "schema_version": 2,
                    "wav_base64": b64_pmix,
                    "transcript": partial_mix_align.transcript,
                    "tone": "부드럽게",
                    "purpose": "자기소개",
                    "adjust_tempo": True,
                },
            )
            assert pmix_res.status_code == 200
            pmix_wire = pmix_res.json()
            ProsodyAnalysis.model_validate(pmix_wire)
            assert pmix_wire["status"] == "partial"
            assert pmix_wire["word_plans"][0]["applied"] is True
            assert "억양은 원본을 유지하고 말 빠르기 조절" in pmix_wire["word_plans"][1]["reason"]
            assert "억양은 원본으로 복귀하고 말 빠르기 조절" in pmix_wire["word_plans"][2]["reason"]
            assert "말 빠르기" not in pmix_wire["word_plans"][3]["reason"]
            assert pmix_wire["diagnostics"]["words"][5]["outcome"] == "kept_uncertain"
            assert "확인된 구간(설명)만 억양을 조정했습니다." in pmix_wire["reason"]
            assert "말 빠르기(오늘)를 음높이 유지 상태로 다듬었습니다." in pmix_wire["reason"]
            assert "어절(오늘)은 억양만 원본으로 복귀하고 말 빠르기만 다듬었습니다." in pmix_wire["reason"]
            assert "어절(마무리)은 원본을 유지했습니다." in pmix_wire["reason"]
        finally:
            client.portal.call(transport.aclose)

    monkeypatch.setattr(prosody, "source_pitch", real_source_pitch)

    # 4) Compact long-sentence Tier 2 summary with BOTH reverted-only and reverted+tempo within 300/500
    from app.prosody_analysis import _raw_boundary_guard_notice

    compact_mixed_300 = _compose_outcome_summary(
        is_partial=True,
        has_uncertain_english=False,
        adjusted_words_list=[f"아주긴억양조정대상어절번호{i:02d}입니다" for i in range(6)],
        pauses_shortened=1,
        total_pause_removed_ms=350,
        tempo_words_list=["짧은속도대상어절"],
        reverted_words_list=["긴원복만어절번호01", "긴원복만어절번호02"],
        reverted_with_tempo_words_list=["원복속도겸용어절"],
        raw_guard_note=_raw_boundary_guard_notice(2),
        max_len=300,
    )
    assert len(compact_mixed_300) <= 300
    assert "속도 2어절 조정" in compact_mixed_300
    assert "억양 검증 원복 3어절(중 1어절 속도 적용)" in compact_mixed_300
    assert "원시 경계" in compact_mixed_300 and "워커" in compact_mixed_300

    compact_full_tempo_tier2 = _compose_outcome_summary(
        is_partial=False,
        has_uncertain_english=False,
        adjusted_words_list=[f"아주긴억양조정대상어절번호{i:02d}입니다" for i in range(8)],
        pauses_shortened=1,
        total_pause_removed_ms=350,
        tempo_words_list=["짧은속도대상어절"],
        reverted_words_list=[],
        reverted_with_tempo_words_list=[],
        raw_guard_note=None,
        max_len=160,
    )
    assert len(compact_full_tempo_tier2) <= 160
    assert "미조정 어절·무성음 원본 보존." in compact_full_tempo_tier2
    assert "비대상·무성음 원본 보존." not in compact_full_tempo_tier2

    # 5) Tempo-only summary/diagnostic never mentions pitch rollback
    tempo_only_summary = _compose_outcome_summary(
        is_partial=False,
        has_uncertain_english=False,
        adjusted_words_list=[],
        pauses_shortened=0,
        total_pause_removed_ms=0,
        tempo_words_list=["오늘"],
        reverted_words_list=[],
        reverted_with_tempo_words_list=[],
        raw_guard_note=None,
        max_len=300,
    )
    assert "말 빠르기(오늘)" in tempo_only_summary
    assert "원복" not in tempo_only_summary and "검증" not in tempo_only_summary
