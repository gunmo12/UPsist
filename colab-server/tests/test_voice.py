import base64
import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.voice import VoiceError, measure_voice, read_wav, shift_voice


def wav_bytes(samples=None, rate=16000, channels=1):
    if samples is None:
        t = np.arange(32000) / 16000
        samples = (np.sin(2 * np.pi * 200 * t) * 10000).astype("<i2")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return stream.getvalue()


def test_wav_validation():
    assert len(read_wav(wav_bytes())) == 32000
    for data in [b"invalid", wav_bytes(rate=44100), wav_bytes(channels=2),
                 wav_bytes(np.zeros(8000, dtype="<i2")), b"x" * 640045,
                 wav_bytes()[:-10]]:
        with pytest.raises(VoiceError):
            read_wav(data)


def test_zero_shift_preserves_original_pcm_bytes():
    raw = wav_bytes()
    assert base64.b64decode(shift_voice(raw, 0)['wav_base64']) == raw


def test_manual_pitch_preserves_silence_and_duration():
    t = np.arange(16000) / 16000
    tone = (np.sin(2 * np.pi * 180 * t) * 9000).astype('<i2')
    silence = np.zeros(4000, dtype='<i2')
    raw = wav_bytes(np.concatenate([silence, tone, silence]))
    changed = base64.b64decode(shift_voice(raw, 2)['wav_base64'])
    output = read_wav(changed)
    original = read_wav(raw)
    assert len(changed) == len(raw)
    np.testing.assert_array_equal(output[:3200], original[:3200])
    np.testing.assert_array_equal(output[-3200:], original[-3200:])
    assert np.max(np.abs(np.diff(output))) < 0.15


def test_known_pitch_and_pace():
    result = measure_voice(wav_bytes(), "안녕하세요")
    assert result["duration_seconds"] == 2
    assert result["syllables_per_second"] == 2.5
    assert result["pitch_median_hz"] == pytest.approx(200, abs=5)
    assert result["pause_count"] == 0
    assert result["pitch_range_semitones"] < 1
    assert len(result["warnings"]) >= 2


def test_silence_rejected():
    with pytest.raises(VoiceError, match="말소리"):
        measure_voice(wav_bytes(np.zeros(32000, dtype="<i2")), "안녕")


def test_internal_pause_excludes_edges():
    t = np.arange(16000) / 16000
    tone = (np.sin(2 * np.pi * 200 * t) * 10000).astype("<i2")
    silence = np.zeros(8000, dtype="<i2")
    result = measure_voice(wav_bytes(np.concatenate([silence, tone, silence, tone, silence])), "안녕하세요")
    assert result["pause_count"] == 1
    assert result["quiet_ratio"] == pytest.approx(0.2, abs=0.03)
    assert measure_voice(wav_bytes(), "hello")["syllables_per_second"] is None


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("UPSIST_ACCESS_TOKEN", "voice-test")
    monkeypatch.setenv("REQUEST_LIMIT", "100")
    monkeypatch.setattr("app.main.initialize_model", lambda: None)
    with TestClient(app, headers={"Authorization": "Bearer voice-test"}) as client:
        yield client


def test_voice_endpoint(api):
    response = api.post("/voice/analyze", json={"wav_base64": base64.b64encode(wav_bytes()).decode(), "transcript": "안녕하세요"})
    assert response.status_code == 200
    assert response.json()["duration_seconds"] == 2


def test_voice_endpoint_rejects_bad_requests(api):
    assert api.post("/voice/analyze", json={"wav_base64": "***", "transcript": "안녕"}).status_code == 422
    assert api.post("/voice/analyze", content=b"x" * 900001).status_code == 413
    assert api.post("/voice/analyze", headers={"Authorization": "Bearer wrong"}, json={}).status_code == 401
    assert api.post("/voice/analyze", json={"wav_base64": base64.b64encode(b"bad").decode(), "transcript": "안녕"}).status_code == 422


def test_busy_voice_rejected(api):
    from app.main import _voice_lock

    # Fixture runs the ASGI event loop, but Lock.acquire without contention is synchronous.
    import asyncio
    asyncio.run(_voice_lock.acquire())
    try:
        response = api.post("/voice/analyze", json={"wav_base64": base64.b64encode(wav_bytes()).decode(), "transcript": "안녕"})
        assert response.status_code == 503
    finally:
        _voice_lock.release()
