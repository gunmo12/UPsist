"""Offline identity fixture for existing application/worker contract tests.

The real production verifier is tested separately in test_firebase_security.py.
No test authentication mode or shared-token fallback exists in the API itself.
"""
import os
import pytest


@pytest.fixture(autouse=True)
def offline_application_identity(monkeypatch):
    from app import api_server, firebase_security
    monkeypatch.setenv("UPSIST_FIREBASE_PROJECT_ID", "upsist")
    monkeypatch.setenv("USER_REQUEST_LIMIT", "100")
    monkeypatch.delenv("FIREBASE_AUTH_EMULATOR_HOST", raising=False)
    api_server._user_requests.clear()

    def verify(token):
        expected = os.environ.get("UPSIST_ACCESS_TOKEN", "")
        if not expected or token != expected:
            from firebase_admin import auth
            raise auth.InvalidIdTokenError("test identity rejected")
        return {"uid": "offline-test-user"}

    monkeypatch.setattr(firebase_security, "_verify", verify)
