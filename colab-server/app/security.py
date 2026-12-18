import hmac
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import Header, HTTPException, Request, status

from .config import get_settings

_requests: dict[str, deque[float]] = defaultdict(deque)
_lock = Lock()


def require_access_token(authorization: str | None = Header(default=None)) -> None:
    expected = get_settings().access_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="서버에 앱 접근 토큰이 설정되지 않았습니다.",
        )

    scheme, _, supplied = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="앱 접근 토큰이 올바르지 않습니다.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def enforce_rate_limit(request: Request) -> None:
    settings = get_settings()
    client_key = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - settings.request_window_seconds

    with _lock:
        timestamps = _requests[client_key]
        while timestamps and timestamps[0] < cutoff:
            timestamps.popleft()
        if len(timestamps) >= settings.request_limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
            )
        timestamps.append(now)
