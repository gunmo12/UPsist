"""Identity boundary tests: offline SDK doubles, never a production bypass."""

import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient
from firebase_admin import auth
from starlette.requests import Request

from app import firebase_security as security, api_server

REAL_VERIFY = security._verify


def client_for_identity():
    app = FastAPI()

    @app.get("/protected", dependencies=[Depends(security.require_user)])
    def protected(request: Request):
        return {"uid": request.state.user_uid}

    return TestClient(app)


def test_real_verifier_uses_explicit_project_and_sdk(monkeypatch):
    import firebase_admin
    sentinel = object()
    monkeypatch.setattr(firebase_admin, "get_app", lambda name: sentinel if name == "upsist-upsist" else None)
    calls = []

    def verify(token, *, app, check_revoked):
        calls.append((token, app, check_revoked))
        return {"uid": "verified-user"}

    monkeypatch.setattr(auth, "verify_id_token", verify)
    assert REAL_VERIFY("signed-id-token") == {"uid": "verified-user"}
    assert calls == [("signed-id-token", sentinel, False)]


@pytest.mark.parametrize("error", [auth.InvalidIdTokenError, auth.ExpiredIdTokenError])
def test_invalid_jwt_rejected_without_leaking_details(monkeypatch, error):
    def reject(_):
        if error is auth.ExpiredIdTokenError:
            raise error("private credential detail", None)
        raise error("private credential detail")
    monkeypatch.setattr(security, "_verify", reject)
    with client_for_identity() as client:
        response = client.get("/protected", headers={"Authorization": "Bearer retired-shared-token"})
    assert response.status_code == 401
    assert "private" not in response.text and "retired-shared-token" not in response.text


def test_certificate_outage_is_retryable(monkeypatch):
    def unavailable(_):
        raise auth.CertificateFetchError("private connection detail", None)
    monkeypatch.setattr(security, "_verify", unavailable)
    with client_for_identity() as client:
        response = client.get("/protected", headers={"Authorization": "Bearer token"})
    assert response.status_code == 503 and "private" not in response.text


@pytest.mark.parametrize("uid", [None, "", "x" * 129, 123])
def test_invalid_uid_is_rejected(monkeypatch, uid):
    monkeypatch.setattr(security, "_verify", lambda _: {"uid": uid})
    with client_for_identity() as client:
        assert client.get("/protected", headers={"Authorization": "Bearer token"}).status_code == 401


def test_unsigned_emulator_disabled(monkeypatch):
    monkeypatch.setenv("FIREBASE_AUTH_EMULATOR_HOST", "localhost:9099")
    with pytest.raises(RuntimeError, match="unsigned"):
        security.project_id()


def test_uid_quota_independent_but_global_ceiling_shared(monkeypatch):
    monkeypatch.setenv("USER_REQUEST_LIMIT", "1")
    monkeypatch.setenv("REQUEST_LIMIT", "2")
    api_server._requests.clear()
    api_server._user_requests.clear()

    def request(uid):
        r = Request({"type": "http"})
        r.state.user_uid = uid
        return r

    api_server.rate_limit(request("one"))
    with pytest.raises(Exception) as limited:
        api_server.rate_limit(request("one"))
    assert limited.value.status_code == 429
    api_server.rate_limit(request("two"))
    with pytest.raises(Exception) as global_limit:
        api_server.rate_limit(request("three"))
    assert global_limit.value.status_code == 429
    api_server._requests.clear()


def test_missing_auth_never_calls_verifier(monkeypatch):
    def forbidden(_):
        raise AssertionError("Must not verify missing credentials")
    monkeypatch.setattr(security, "_verify", forbidden)
    with client_for_identity() as client:
        assert client.get("/protected").status_code == 401
