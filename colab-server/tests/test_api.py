from fastapi.testclient import TestClient
import pytest

from app.main import app

TEST_TOKEN = "upsist-test-token"
client = TestClient(app, headers={"Authorization": f"Bearer {TEST_TOKEN}"})


@pytest.fixture(autouse=True)
def configure_auth(monkeypatch):
    monkeypatch.setenv("UPSIST_ACCESS_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("REQUEST_LIMIT", "100")
    monkeypatch.setattr("app.main.initialize_model", lambda: None)
    monkeypatch.setattr("app.main.is_model_ready", lambda: True)


def test_health_reports_local_model() -> None:
    assert client.get("/health").json()["model"] == "Qwen/Qwen3.5-4B"


def test_health_rejects_unready_model(monkeypatch) -> None:
    monkeypatch.setattr("app.main.is_model_ready", lambda: False)
    assert client.get("/health").status_code == 503


def test_startup_rejects_missing_token(monkeypatch) -> None:
    monkeypatch.delenv("UPSIST_ACCESS_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="UPSIST_ACCESS_TOKEN"):
        with TestClient(app):
            pass


def test_busy_model_returns_retryable_error(monkeypatch) -> None:
    from app.local_llm import ModelBusyError

    async def busy(_payload):
        raise ModelBusyError("처리 중입니다.")

    monkeypatch.setattr("app.main.rewrite_text", busy)
    assert client.post("/rewrite", json=valid_payload()).status_code == 503


def test_missing_server_token_fails_closed(monkeypatch) -> None:
    monkeypatch.delenv("UPSIST_ACCESS_TOKEN", raising=False)
    response = client.get("/health")
    assert response.status_code == 503


@pytest.mark.parametrize("path", ["/health", "/analyze", "/rewrite"])
def test_rejects_missing_or_invalid_client_token(path) -> None:
    with TestClient(app) as unauthenticated:
        for headers in ({}, {"Authorization": "Bearer incorrect"}):
            response = (
                unauthenticated.get(path, headers=headers)
                if path == "/health"
                else unauthenticated.post(path, headers=headers, json=valid_payload())
            )
            assert response.status_code == 401


def valid_payload() -> dict[str, str]:
    return {
        "situation": "교수님께 과제 제출 기한 연장을 부탁해야 합니다.",
        "message": "교수님 하루만 미뤄주시면 안돼요?",
        "recipient": "교수님",
        "purpose": "부탁",
        "tone": "정중하게",
    }


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_rewrite_accepts_empty_situation(monkeypatch) -> None:
    async def fake_rewrite(_payload):
        return {"corrected": "교정 문장", "reason": "수정 이유"}

    monkeypatch.setattr("app.main.rewrite_text", fake_rewrite)
    payload = valid_payload()
    payload["situation"] = ""
    response = client.post("/rewrite", json=payload)
    assert response.status_code == 200


def test_rewrite_rejects_unknown_field() -> None:
    payload = valid_payload()
    payload["api_key"] = "must-not-be-accepted"
    response = client.post("/rewrite", json=payload)
    assert response.status_code == 422


def test_rewrite_returns_mocked_result(monkeypatch) -> None:
    async def fake_rewrite(_payload):
        return {"corrected": "정중한 문장입니다.", "reason": "표현을 완화했습니다."}

    monkeypatch.setattr("app.main.rewrite_text", fake_rewrite)
    response = client.post("/rewrite", json=valid_payload())
    assert response.status_code == 200
    assert response.json()["corrected"] == "정중한 문장입니다."


def test_analyze_returns_three_choices(monkeypatch) -> None:
    async def fake_analyze(_payload):
        return {
            "recipients": ["교수님", "조교님", "담당자"],
            "purposes": ["부탁", "문의", "일정 조율"],
            "tones": ["정중하게", "간결하게", "부드럽게"],
        }

    monkeypatch.setattr("app.main.analyze_context", fake_analyze)
    response = client.post("/analyze", json={"situation": "", "message": "하루만 미뤄주세요"})
    assert response.status_code == 200
    assert len(response.json()["recipients"]) == 3


def test_removed_audio_upload_endpoint() -> None:
    assert client.post("/transcribe").status_code == 404


def test_analyze_rejects_overlong_message() -> None:
    response = client.post("/analyze", json={"message": "가" * 1001})
    assert response.status_code == 422
