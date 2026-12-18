import base64
import io
import json
import sys
import wave
import zipfile
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import api_server, model_server
from app.remote_model import model_connection

APP_TOKEN = "application-test-token-" + "a" * 32
MODEL_TOKEN = "inference-test-token-" + "b" * 32
CHOICES = {"recipients": ["교수님", "친구", "선배"], "purposes": ["부탁", "질문", "사과"],
           "tones": ["정중하게", "부드럽게", "간단하게"]}
REWRITE = {"message": "하루만 미뤄주시면 안돼요?", "recipient": "교수님", "purpose": "부탁", "tone": "정중하게"}


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setenv("UPSIST_ACCESS_TOKEN", APP_TOKEN)
    monkeypatch.setenv("UPSIST_MODEL_TOKEN", MODEL_TOKEN)
    monkeypatch.setenv("UPSIST_MODEL_URL", "https://test-worker.trycloudflare.com")
    monkeypatch.setenv("LLM_MODEL_PATH", str(Path(__file__).resolve().parent))
    monkeypatch.delenv("UPSIST_ASR_MODEL_PATH", raising=False)
    monkeypatch.setenv("REQUEST_LIMIT", "100")
    monkeypatch.delenv("UPSIST_ALLOW_LOCAL_MODEL", raising=False)
    monkeypatch.setattr(model_server, "initialize_model", lambda: None)
    monkeypatch.setattr(model_server, "is_model_ready", lambda: True)
    api_server._requests.clear()


@contextmanager
def app_client(handler):
    """Real API routes + transport, with only the remote GPU socket replaced."""
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + APP_TOKEN}) as client:
        remote = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        api_server.app.state.model_client = remote
        try:
            yield client
        finally:
            client.portal.call(remote.aclose)


def test_gateway_forwards_only_model_token_and_validated_payload():
    def remote(request):
        assert request.headers["authorization"] == "Bearer " + MODEL_TOKEN
        assert APP_TOKEN not in str(request.headers)
        assert request.url.path == "/infer/analyze"
        assert json.loads(request.content) == {"situation": "", "message": "안녕하세요"}
        return httpx.Response(200, json=CHOICES)

    with app_client(remote) as client:
        assert client.post("/analyze", json={"message": "안녕하세요"}).json() == CHOICES


@pytest.mark.parametrize("path", ["/analyze", "/rewrite", "/evaluate", "/refine"])
def test_text_body_limit_counts_streamed_bytes_before_json_parsing(path):
    with app_client(lambda _: pytest.fail("Oversized request reached the worker")) as client:
        response = client.post(
            path, content=iter([b" " * 32768, b" " * 32768, b"{"]),
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 413


@pytest.mark.parametrize("status,expected", [(401, 503), (403, 503), (429, 503), (503, 503), (502, 503), (302, 503)])
def test_gateway_upstream_errors_are_safe(status, expected):
    with app_client(lambda _: httpx.Response(status, text="private model log and secret")) as client:
        r = client.post("/rewrite", json=REWRITE)
        assert r.status_code == expected
        assert "private" not in r.text and MODEL_TOKEN not in r.text


@pytest.mark.parametrize("path", ["/evaluate", "/rewrite"])
def test_json_502_from_text_inference_returns_invalid_sentence_message(path):
    with app_client(
        lambda _: httpx.Response(502, json={"detail": "private model failure"})
    ) as client:
        r = client.post(path, json=REWRITE)
        assert r.status_code == 503
        assert r.json()["detail"] == "올바른 문장이 입력되지 않았습니다. 다시 시도해 주세요."
        assert "private" not in r.text


@pytest.mark.parametrize("failure,expected", [(httpx.ConnectError, 503), (httpx.ReadTimeout, 504)])
def test_offline_or_timeout_does_not_break_api_liveness(failure, expected):
    def remote(request):
        raise failure("private failure", request=request)
    with app_client(remote) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == expected


@pytest.mark.parametrize("body", [b"not json", b"x" * 40_000, b'{"corrected":""}'],
                         ids=["non-json", "oversized", "invalid-schema"])
def test_rejects_invalid_model_response(body):
    with app_client(lambda _: httpx.Response(200, content=body)) as client:
        assert client.post("/rewrite", json=REWRITE).status_code == 502


def test_app_auth_validation_health_and_rewrite():
    def remote(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "Qwen/Qwen3.5-4B"})
        assert request.url.path == "/infer/rewrite"
        return httpx.Response(200, json={"corrected": "연장해 주실 수 있을까요?", "reason": "정중한 요청"})
    with app_client(remote) as client:
        assert client.get("/health", headers={"Authorization": "Bearer " + MODEL_TOKEN}).status_code == 401
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/rewrite", json={**REWRITE, "model_url": "http://localhost"}).status_code == 422
        assert client.post("/rewrite", json=REWRITE).status_code == 200


def test_voice_does_not_call_colab(monkeypatch):
    def forbidden(_):
        raise AssertionError("Audio must never reach the model worker")
    monkeypatch.setattr("app.voice_api.measure_voice", lambda *_: {"duration_seconds": 1.0})
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)
    with app_client(forbidden) as client:
        assert client.post("/voice/analyze", json={"wav_base64": base64.b64encode(audio.getvalue()).decode(),
                                                 "transcript": "안녕하세요"}).status_code == 200
        assert client.post("/voice/analyze", content=b"x" * 900001).status_code == 413


def test_quota_is_shared_not_forwarded_ip(monkeypatch):
    monkeypatch.setenv("REQUEST_LIMIT", "1")
    with TestClient(api_server.app, headers={"Authorization": "Bearer " + APP_TOKEN}) as client:
        assert client.post("/analyze", json={"message": "x"}).status_code == 422
        assert client.post("/analyze", json={"message": "x"}, headers={"X-Forwarded-For": "other"}).status_code == 429


@pytest.mark.parametrize("url", ["http://test.trycloudflare.com", "https://test.trycloudflare.com.evil.com",
                                "https://user:secret@test.trycloudflare.com", "https://test.trycloudflare.com/path",
                                "https://test.trycloudflare.com?q=secret", "https://127.0.0.1", "http://localhost:8000",
                                "https://test.trycloudflare.com:8080"])
def test_bad_worker_urls_rejected(url, monkeypatch):
    monkeypatch.setenv("UPSIST_MODEL_URL", url)
    with pytest.raises(ValueError):
        model_connection()


def test_local_worker_requires_explicit_development_opt_in(monkeypatch):
    monkeypatch.setenv("UPSIST_MODEL_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("UPSIST_ALLOW_LOCAL_MODEL", "1")
    assert model_connection()[0] == "http://127.0.0.1:8000"


@pytest.mark.parametrize("bad_project", ["", "wrong/project", "12invalid"])
def test_api_startup_requires_explicit_firebase_project(monkeypatch, bad_project):
    monkeypatch.setenv("UPSIST_FIREBASE_PROJECT_ID", bad_project)
    with pytest.raises(RuntimeError):
        with TestClient(api_server.app):
            pass


def test_worker_has_no_app_or_voice_routes(monkeypatch):
    async def analyze(_):
        return CHOICES
    monkeypatch.setattr(model_server, "analyze_context", analyze)
    with TestClient(model_server.app, headers={"Authorization": "Bearer " + MODEL_TOKEN}) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health", headers={"Authorization": "Bearer " + APP_TOKEN}).status_code == 401
        assert client.post("/infer/analyze", json={"message": "안녕하세요"}).json() == CHOICES
        for path in ["/analyze", "/rewrite", "/voice/analyze", "/openapi.json"]:
            assert client.post(path).status_code == 404


def test_worker_refuses_hub_download(monkeypatch):
    monkeypatch.delenv("LLM_MODEL_PATH")
    with pytest.raises(RuntimeError, match="LLM_MODEL_PATH"):
        with TestClient(model_server.app):
            pass


def test_worker_rejects_invalid_configured_whisper_path(monkeypatch, tmp_path):
    monkeypatch.setenv("UPSIST_ASR_MODEL_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="UPSIST_ASR_MODEL_PATH"):
        with TestClient(model_server.app):
            pass


@pytest.mark.parametrize(
    "sample, status, message",
    [(b"\x00\x00", 422, "말소리"), (b"\x00\x20", 502, "Whisper")],
)
def test_transcription_distinguishes_silence_from_unconfigured_model(sample, status, message):
    from app.audio_pipeline import wav_bytes

    # A constant nonzero PCM sample is DC, not speech energy. Use zero-mean
    # alternating samples for the audible/unconfigured-model branch.
    pcm = sample * 16000 if sample == b"\x00\x00" else (sample + b"\x00\xe0") * 8000
    data = {"wav_base64": base64.b64encode(wav_bytes(pcm)).decode()}
    with TestClient(model_server.app), TestClient(
        api_server.app, headers={"Authorization": "Bearer " + APP_TOKEN}
    ) as client:
        remote = httpx.AsyncClient(transport=httpx.ASGITransport(app=model_server.app))
        api_server.app.state.model_client = remote
        try:
            result = client.post("/voice/transcribe", json=data)
            assert result.status_code == status
            assert message in result.json()["detail"]
        finally:
            client.portal.call(remote.aclose)


def test_application_to_worker_contract_end_to_end_without_gpu(monkeypatch):
    async def analyze(_):
        return CHOICES

    async def rewrite(_):
        return {"corrected": "교수님, 하루 연장해 주실 수 있을까요?", "reason": "정중한 부탁"}

    monkeypatch.setattr(model_server, "analyze_context", analyze)
    monkeypatch.setattr(model_server, "rewrite_text", rewrite)
    with TestClient(model_server.app), TestClient(
            api_server.app, headers={"Authorization": "Bearer " + APP_TOKEN}) as client:
        remote = httpx.AsyncClient(transport=httpx.ASGITransport(app=model_server.app))
        api_server.app.state.model_client = remote
        try:
            assert client.get("/health").json()["model"] == "Qwen/Qwen3.5-4B"
            assert client.post("/analyze", json={"message": "안녕하세요"}).json() == CHOICES
            assert client.post("/rewrite", json=REWRITE).json()["corrected"].startswith("교수님")
        finally:
            client.portal.call(remote.aclose)


def test_split_notebook_and_archive_are_safe_and_current():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "UPsist_Colab_Model_Only.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 5
    assert "SERVER_ZIP_B64" not in "\n".join(cells)
    assert "b64decode" not in "\n".join(cells)
    assert "UPsist/UPsist-Drive-Server" in cells[1]
    assert "drive.mount(" in cells[1]
    assert "shutil.copy2" in cells[1]
    assert "unpack_archive" not in cells[1]
    assert "nvidia/*/lib" in cells[1]
    assert "LD_LIBRARY_PATH" in cells[1]
    assert "'UPSIST_ASR_BACKEND', 'faster_whisper'" in cells[1]
    assert "whisper-small" in cells[1]
    for source in cells:
        compile(source, "colab-cell", "exec")
    assert "app.model_server:app" in cells[3]
    assert "nvidia/*/lib" in cells[3]
    assert "LD_LIBRARY_PATH" in cells[3]
    assert "'/infer/rewrite'" in cells[3]
    assert "'/voice/analyze'" not in cells[3]
    assert "getpass(" in cells[3] and "secrets.token_urlsafe" not in cells[3]
    assert "print('앱 접근 토큰:'" not in cells[4]
    assert "UPSIST_MODEL_URL" in cells[4]
    with zipfile.ZipFile(root / "UPsist-Model-Worker.zip") as archive:
        assert "app/voice.py" not in archive.namelist()
        assert "app/api_server.py" not in archive.namelist()
        for name in archive.namelist():
            assert archive.read(name) == (root / name).read_text(encoding="utf-8").encode()
    assert "torch" not in (root / "requirements.txt").read_text()
    # Imported worker dependencies stay lazy; none of these CPU tests load weights.
    assert "torch" not in sys.modules


def _make_1s_voiced_wav_b64() -> str:
    import math
    import struct
    from app.audio_pipeline import wav_bytes

    pcm = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 200 * n / 16000)))
        for n in range(16000)
    )
    return base64.b64encode(wav_bytes(pcm)).decode("ascii")


def test_alignment_v2_allows_large_150_word_mismatch_and_500_word_max_contract():
    from app.schemas import AlignmentAnalysis

    wav_b64 = _make_1s_voiced_wav_b64()

    # 1) 150-word mismatch (uncertain) diagnostic JSON (~43KB > 32,768B) passes through
    #    /voice/prosody/v2/analyze, preserves original audio, and delivers all 150 diagnostic_words.
    transcript_150 = " ".join(f"단어{i}" for i in range(150))
    assert len(transcript_150) <= 1000
    diag_150 = [
        {
            "word_id": f"w{i}",
            "text": f"단어{i}",
            "status": "uncertain",
            "start": None,
            "end": None,
            "raw_confidence": 0.12,
            "local_similarity": 0.15,
            "diagnostic_code": "transcript_mismatch",
            "diagnostic_note": "녹음 발화와 입력 문장이 일치하지 않아 원본 음성을 유지했습니다.",
        }
        for i in range(150)
    ]
    payload_150 = {
        "schema_version": 2,
        "transcript": transcript_150,
        "language": "ko",
        "duration_seconds": 1.0,
        "status": "uncertain",
        "error_code": "alignment_uncertain",
        "method": "wav2vec2_ctc_korean_v2",
        "model_revision": "test-rev",
        "words": [],
        "diagnostic_words": diag_150,
        "global_similarity": 0.18,
        "reason": "발화와 원문 불일치로 원본을 유지합니다.",
    }
    raw_150 = AlignmentAnalysis.model_validate(payload_150).model_dump_json().encode("utf-8")
    assert len(raw_150) > 32_768

    with app_client(
        lambda req: httpx.Response(200, content=raw_150, headers={"content-type": "application/json"})
    ) as client:
        res = client.post(
            "/voice/prosody/v2/analyze",
            json={"schema_version": 2, "wav_base64": wav_b64, "transcript": transcript_150},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["alignment"]["status"] == "uncertain"
    assert len(body["alignment"]["diagnostic_words"]) == 150
    assert body["status"] == "uncertain"
    assert body["audio_changed"] is False
    assert body.get("wav_base64") is None

    # 2) Maximum 500-word contract case: 500 words (matching 999-char transcript) +
    #    500 diagnostic_words (each with 1000-char Korean text and 200-char Korean diagnostic_note,
    #    exceeding the old 1 MiB cap at ~2.6+ MB UTF-8 JSON)
    transcript_500 = " ".join("가" for _ in range(500))
    assert len(transcript_500) == 999
    max_text_ko = "가" * 1000
    max_note_ko = "나" * 200
    max_code = "c" * 64
    max_boundary = "b" * 64
    words_500 = []
    diag_500 = []
    for i in range(500):
        is_aligned = i == 0
        words_500.append(
            {
                "id": f"w{i}",
                "text": "가",
                "status": "aligned" if is_aligned else "uncertain",
                "start": 0.0 if is_aligned else None,
                "end": 0.02 if is_aligned else None,
                "confidence": 0.9 if is_aligned else 0.1,
                "raw_confidence": 0.9 if is_aligned else 0.1,
                "local_similarity": 0.9 if is_aligned else 0.1,
                "phonetic_local_similarity": 0.9 if is_aligned else 0.1,
                "diagnostic_code": max_code,
                "diagnostic_note": max_note_ko,
            }
        )
        diag_500.append(
            {
                "word_id": f"w{i}",
                "text": max_text_ko,
                "status": "aligned" if is_aligned else "uncertain",
                "start": 0.0 if is_aligned else None,
                "end": 0.02 if is_aligned else None,
                "raw_start": 0.0 if is_aligned else None,
                "raw_end": 0.02 if is_aligned else None,
                "raw_confidence": 0.9 if is_aligned else 0.1,
                "local_similarity": 0.9 if is_aligned else 0.1,
                "phonetic_local_similarity": 0.9 if is_aligned else 0.1,
                "diagnostic_code": max_code,
                "diagnostic_note": max_note_ko,
                "boundary_note": max_boundary,
            }
        )
    payload_500 = {
        "schema_version": 2,
        "transcript": transcript_500,
        "language": "ko",
        "duration_seconds": 1.0,
        "status": "partial",
        "method": "wav2vec2_ctc_korean_v2",
        "model_revision": "test-rev",
        "words": words_500,
        "diagnostic_words": diag_500,
        "global_similarity": 0.45,
        "reason": "부분 정렬 진단 결과입니다.",
    }
    raw_500 = AlignmentAnalysis.model_validate(payload_500).model_dump_json().encode("utf-8")
    assert len(raw_500) > 2_000_000
    assert len(raw_500) <= 6_291_456

    with app_client(
        lambda req: httpx.Response(200, content=raw_500, headers={"content-type": "application/json"})
    ) as client:
        res500 = client.post(
            "/voice/prosody/v2/analyze",
            json={"schema_version": 2, "wav_base64": wav_b64, "transcript": transcript_500},
        )
    assert res500.status_code == 200
    body500 = res500.json()
    assert body500["alignment"]["status"] == "partial"
    assert len(body500["alignment"]["words"]) == 500
    assert len(body500["alignment"]["diagnostic_words"]) == 500
    assert len(body500["alignment"]["diagnostic_words"][0]["text"]) == 1000

    # 3) 4-byte Unicode UTF-8 (FastAPI/Pydantic default ensure_ascii=False) max diagnostic_words passes within 6 MiB
    payload_4b = {
        **payload_500,
        "diagnostic_words": [
            {**item, "text": "\U0001f600" * 1000, "diagnostic_note": "\U0001f600" * 200}
            for item in diag_500
        ],
    }
    raw_4b = AlignmentAnalysis.model_validate(payload_4b).model_dump_json().encode("utf-8")
    assert len(raw_4b) > 2_500_000
    assert len(raw_4b) <= 6_291_456
    with app_client(
        lambda req: httpx.Response(200, content=raw_4b, headers={"content-type": "application/json"})
    ) as client:
        res4b = client.post(
            "/voice/prosody/v2/analyze",
            json={"schema_version": 2, "wav_base64": wav_b64, "transcript": transcript_500},
        )
    assert res4b.status_code == 200
    assert len(res4b.json()["alignment"]["diagnostic_words"]) == 500


def test_response_size_boundaries_and_streaming_cutoff():
    from app.remote_model import max_response_bytes_for_path
    from app.schemas import AlignmentAnalysis

    align_limit = max_response_bytes_for_path("/infer/alignment/v2")
    default_limit = max_response_bytes_for_path("/infer/rewrite")
    assert align_limit == 6_291_456
    assert default_limit == 32_768

    wav_b64 = _make_1s_voiced_wav_b64()
    base_payload = {
        "schema_version": 2,
        "transcript": "안녕하세요",
        "language": "ko",
        "duration_seconds": 1.0,
        "status": "uncertain",
        "error_code": "alignment_uncertain",
        "method": "wav2vec2_ctc_korean_v2",
        "model_revision": "test-rev",
        "words": [],
        "reason": "불일치",
    }
    base_json = AlignmentAnalysis.model_validate(base_payload).model_dump_json().encode("utf-8")
    # Exact boundary: pad with trailing JSON whitespace to exactly align_limit bytes -> 200
    exact_bytes = base_json + b" " * (align_limit - len(base_json))
    assert len(exact_bytes) == align_limit
    with app_client(
        lambda req: httpx.Response(200, content=exact_bytes, headers={"content-type": "application/json"})
    ) as client:
        ok_res = client.post(
            "/voice/prosody/v2/analyze",
            json={"schema_version": 2, "wav_base64": wav_b64, "transcript": "안녕하세요"},
        )
    assert ok_res.status_code == 200

    # Over align_limit via chunked stream (no Content-Length) -> 502 and stops streaming early
    yielded_chunks = 0

    class _OversizedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal yielded_chunks
            chunk = b" " * 262_144  # 256 KiB per chunk
            for _ in range(40):  # 40 * 256 KiB = 10 MiB (> 6 MiB)
                yielded_chunks += 1
                yield chunk

    with app_client(
        lambda req: httpx.Response(200, stream=_OversizedStream(), headers={"content-type": "application/json"})
    ) as client:
        over_res = client.post(
            "/voice/prosody/v2/analyze",
            json={"schema_version": 2, "wav_base64": wav_b64, "transcript": "안녕하세요"},
        )
    assert over_res.status_code == 502
    assert yielded_chunks <= 26, f"Expected early stream cutoff near 6 MiB, got {yielded_chunks} chunks"

    # Non-alignment endpoint (/rewrite) MUST still enforce strict 32,768B cap (+1 byte -> 502)
    rewrite_base = json.dumps({"corrected": "교정문", "reason": "이유"}).encode("utf-8")
    rewrite_over = rewrite_base + b" " * (default_limit - len(rewrite_base) + 1)
    assert len(rewrite_over) == default_limit + 1
    with app_client(
        lambda req: httpx.Response(200, content=rewrite_over, headers={"content-type": "application/json"})
    ) as client:
        assert client.post("/rewrite", json=REWRITE).status_code == 502
