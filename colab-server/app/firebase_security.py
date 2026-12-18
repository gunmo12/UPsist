"""Application API identity; never accepts the retired shared APP credential."""
import asyncio
import os
import re
from threading import Lock

from fastapi import Header, HTTPException, Request
from .thread_jobs import run_thread_job

_app_lock = Lock()
_verification_slots = asyncio.Semaphore(4)


def project_id():
    value = os.getenv("UPSIST_FIREBASE_PROJECT_ID", "").strip()
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", value):
        raise RuntimeError("UPSIST_FIREBASE_PROJECT_ID must be an explicit Firebase project ID")
    if os.getenv("FIREBASE_AUTH_EMULATOR_HOST"):
        raise RuntimeError("Production API must not use unsigned Auth emulator tokens")
    return value


def _verify(token):
    import firebase_admin
    from firebase_admin import auth
    name = "upsist-" + project_id()
    with _app_lock:
        try:
            app = firebase_admin.get_app(name)
        except ValueError:
            app = firebase_admin.initialize_app(
                options={"projectId": project_id(), "httpTimeout": 10}, name=name)
    # Admin SDK checks signature, algorithm, expiry, issuer and audience. Cloud Run
    # uses its service identity (ADC); no service-account key is shipped to the app.
    # Revocation lookup is not enabled: ID tokens can remain valid until expiration.
    return auth.verify_id_token(token, app=app, check_revoked=False)


async def require_user(request: Request, authorization: str | None = Header(default=None)):
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token or len(token) > 8192:
        raise HTTPException(401, "앱 자동 인증이 필요합니다.",
                            headers={"WWW-Authenticate": "Bearer"})
    if _verification_slots.locked():
        raise HTTPException(503, "인증 요청을 처리 중입니다. 잠시 후 다시 시도하세요.")
    async with _verification_slots:
        try:
            claims = await run_thread_job(_verify, token)
        except Exception as exc:
            # Do not reveal JWTs, personal claims, upstream errors or credentials.
            from firebase_admin import auth
            if not isinstance(exc, (auth.InvalidIdTokenError, ValueError)):
                raise HTTPException(503, "인증 서버에 연결하지 못했습니다.") from exc
            raise HTTPException(401, "앱 인증이 만료되었거나 올바르지 않습니다.",
                                headers={"WWW-Authenticate": "Bearer"}) from exc
    uid = claims.get("uid")
    if not isinstance(uid, str) or not uid or len(uid) > 128:
        raise HTTPException(401, "앱 인증 정보가 올바르지 않습니다.")
    request.state.user_uid = uid
