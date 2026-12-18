import asyncio
import base64
import io
import wave

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import api_server, local_llm, model_server
from app.schemas import EvaluationResponse, PitchRequest, RefineRequest, RewriteRequest
from app.voice import VoiceError, read_wav, shift_voice

APP_TOKEN = "app-token-for-test-" + "a" * 32
MODEL_TOKEN = "model-token-for-test-" + "b" * 32
PAYLOAD = {"message": "교수님, 하루 연장해 주실 수 있을까요?", "recipient": "교수님", "purpose": "부탁", "tone": "정중하게"}
RUBRIC = {"politeness": 27, "clarity": 28, "naturalness": 18, "context_fit": 18,
          "summary": "요청이 명확하고 배려가 담겼어요.", "strengths": ["요청을 질문형으로 부드럽게 전했어요."],
          "suggestions": []}


@pytest.fixture(autouse=True)
def configure(monkeypatch):
    monkeypatch.setenv("UPSIST_ACCESS_TOKEN", APP_TOKEN)
    monkeypatch.setenv("UPSIST_MODEL_TOKEN", MODEL_TOKEN)
    monkeypatch.setenv("UPSIST_MODEL_URL", "https://test-worker.trycloudflare.com")
    monkeypatch.setenv("REQUEST_LIMIT", "1000")
    api_server._requests.clear()


def audio_bytes():
    y = (np.sin(2 * np.pi * 200 * np.arange(32000) / 16000) * 10000).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(y.tobytes())
    return out.getvalue()


def test_evaluation_returns_rubric_sum_without_rewriting(monkeypatch):
    calls = []
    def generate(prompt, data, _):
        calls.append(prompt)
        assert data["message"] == PAYLOAD["message"]
        return RUBRIC
    monkeypatch.setattr(local_llm, "_generate", generate)
    result = asyncio.run(local_llm.evaluate_text(RewriteRequest(**PAYLOAD)))
    assert result.score == 91
    assert "corrected" not in result.model_dump()
    assert calls == [local_llm.EVALUATE_PROMPT]


@pytest.mark.parametrize("change", [{"politeness": 31}, {"clarity": True}, {"naturalness": 2.5},
                                    {"strengths": []}, {"corrected": "unsolicited rewrite"}])
def test_rejects_invalid_or_unsolicited_evaluation(monkeypatch, change):
    monkeypatch.setattr(local_llm, "_generate", lambda *_: {**RUBRIC, **change})
    with pytest.raises(local_llm.ModelError):
        asyncio.run(local_llm.evaluate_text(RewriteRequest(**PAYLOAD)))


def test_evaluation_total_must_match_rubric():
    with pytest.raises(ValidationError):
        EvaluationResponse(**RUBRIC, score=80)


def test_refinement_carries_original_latest_text_and_instruction(monkeypatch):
    def generate(prompt, data, _):
        assert prompt == local_llm.REFINE_PROMPT
        assert data["message"] == PAYLOAD["message"]
        assert data["current_text"] == "교수님, 하루 연장 가능할까요?"
        assert data["instruction"] == "좀 더 짧게"
        return {"corrected": "교수님, 하루 연장 부탁드립니다.", "reason": "짧게 정리했습니다."}
    monkeypatch.setattr(local_llm, "_generate", generate)
    result = asyncio.run(local_llm.refine_text(RefineRequest(**PAYLOAD,
        current_text="교수님, 하루 연장 가능할까요?", instruction="좀 더 짧게")))
    assert result.corrected.endswith("부탁드립니다.")


@pytest.mark.parametrize("field,value", [("instruction", "x"), ("instruction", "a" * 501),
                                        ("current_text", ""), ("instruction", "hi\x00")])
def test_refinement_limits(field, value):
    data = {**PAYLOAD, "current_text": "교수님, 부탁드립니다.", "instruction": "더 짧게", field: value}
    with pytest.raises(ValidationError):
        RefineRequest(**data)


def test_new_application_and_worker_routes_agree(monkeypatch):
    def generate(prompt, *_):
        if prompt == local_llm.EVALUATE_PROMPT:
            return RUBRIC
        assert prompt == local_llm.REFINE_PROMPT
        return {"corrected": "더 짧은 문장", "reason": "요청 반영"}
    monkeypatch.setattr(local_llm, "_generate", generate)
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + APP_TOKEN}) as client:
        remote = httpx.AsyncClient(transport=httpx.ASGITransport(app=model_server.app))
        api_server.app.state.model_client = remote
        try:
            assert client.post("/evaluate", json=PAYLOAD).json()["score"] == 91
            result = client.post("/refine", json={**PAYLOAD, "current_text": "현재 문장", "instruction": "짧게 해줘"})
            assert result.status_code == 200 and result.json()["corrected"] == "더 짧은 문장"
            for path in ["/evaluate", "/refine", "/voice/transform"]:
                assert client.post(path, headers={"Authorization": "Bearer wrong"}, json={}).status_code == 401
        finally:
            client.portal.call(remote.aclose)


@pytest.mark.parametrize("steps", [-4, 0, 4])
def test_pitch_shift_changes_frequency_not_duration(steps):
    original = audio_bytes()
    result = shift_voice(original, steps)
    output = base64.b64decode(result["wav_base64"])
    y = read_wav(output)
    assert len(output) == len(original) and len(y) == 32000
    assert result["duration_seconds"] == 2 and result["semitones"] == steps
    assert np.isfinite(y).all() and np.max(np.abs(y)) <= 0.981
    middle = y[4000:-4000]
    spectrum = np.abs(np.fft.rfft(middle))
    measured = np.fft.rfftfreq(len(middle), 1 / 16000)[np.argmax(spectrum)]
    assert measured == pytest.approx(200 * 2 ** (steps / 12), abs=3)


@pytest.mark.parametrize("steps", [-5, 5, True, 1.5])
def test_pitch_limits(steps):
    with pytest.raises(ValidationError):
        PitchRequest(wav_base64="eA==", semitones=steps)
    with pytest.raises(VoiceError):
        shift_voice(audio_bytes(), steps)


def test_pitch_endpoint_stays_on_cpu_and_bounds_input(monkeypatch):
    async def forbidden(*_):
        raise AssertionError("Audio must not be sent to the model")
    monkeypatch.setattr(api_server, "request_model", forbidden)
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + APP_TOKEN}) as client:
        data = {"wav_base64": base64.b64encode(audio_bytes()).decode(), "semitones": 2}
        r = client.post("/voice/transform", json=data)
        assert r.status_code == 200 and r.json()["semitones"] == 2
        assert client.post("/voice/transform", content=b"x" * 900001).status_code == 413
        for bad in [{**data, "semitones": 99}, {**data, "wav_base64": "not base64"},
                    {**data, "wav_base64": base64.b64encode(b"bad wav").decode()}]:
            assert client.post("/voice/transform", json=bad).status_code == 422
