"""Bounded HTTPS transport from the application API to its configured worker."""
import asyncio
import json
import os
import re
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ValidationError

_SAFE_TRANSCRIBE_422_DETAILS = {
    "올바른 1~20초 음성을 보내 주세요.",
    "말소리가 너무 작거나 없어요. 다시 녹음해 주세요.",
    "인식할 수 없는 외국 문자가 포함되어 있어요. 원본을 듣고 실제 발화를 확인하거나 다시 녹음해 주세요.",
    "받아쓴 말이 너무 짧아요. 문장으로 다시 말해 주세요.",
    "받아쓴 문장이 너무 길어요. 짧게 나눠 말해 주세요.",
}
_DEFAULT_MAX_RESPONSE_BYTES = 32_768
# /infer/alignment/v2 wire limit for FastAPI/Pydantic default compact UTF-8 JSON
# (ensure_ascii=False, serialized per instance by _prosody_lock):
# - words (<=500, text bound to transcript<=1000, note<=200, code<=64) +
#   diagnostic_words (<=500, text<=1000, note<=200, code/boundary<=64)
#   fit within 6 MiB even for worst-case 4-byte UTF-8 Unicode (~3.6 MiB).
# Excessive ASCII \uXXXX escapes or redundant whitespace exceeding 6 MiB are
# intentionally rejected with 502 rather than expanding the transport limit.
_PATH_MAX_RESPONSE_BYTES = {
    "/infer/alignment/v2": 6_291_456,  # 6 MiB
}


def max_response_bytes_for_path(path: str) -> int:
    return _PATH_MAX_RESPONSE_BYTES.get(path, _DEFAULT_MAX_RESPONSE_BYTES)


def model_connection() -> tuple[str, str]:
    url = os.getenv("UPSIST_MODEL_URL", "").strip().rstrip("/")
    token = os.getenv("UPSIST_MODEL_TOKEN", "").strip()
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    # Operator-controlled configuration only, not a URL provided in an app request.
    local = os.getenv("UPSIST_ALLOW_LOCAL_MODEL") == "1" and host in {"localhost", "127.0.0.1"}
    cloudflare = re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.trycloudflare\.com", host)
    if (not ((parsed.scheme == "https" and cloudflare and parsed.port in {None, 443})
             or (local and parsed.scheme == "http"))
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path not in {"", "/"}):
        raise ValueError("UPSIST_MODEL_URL must be an HTTPS trycloudflare.com origin")
    if len(token) < 32:
        raise ValueError("UPSIST_MODEL_TOKEN must contain at least 32 characters")
    return url, token


async def request_model(client: httpx.AsyncClient, path: str, schema: type[BaseModel],
                        payload: BaseModel | None = None) -> BaseModel:
    url, token = model_connection()
    timeout = 5 if payload is None else 75
    try:
        # Includes the entire response stream, not just individual socket read timeouts.
        async with asyncio.timeout(timeout):
            async with client.stream("GET" if payload is None else "POST", url + path,
                                     headers={"Authorization": "Bearer " + token},
                                     json=payload.model_dump() if payload is not None else None,
                                     timeout=httpx.Timeout(timeout, connect=5), follow_redirects=False) as response:
                if path == "/infer/transcribe":
                    if response.status_code == 422:
                        detail = "말소리가 없거나 받아쓴 말이 너무 짧거나 길어요. 다시 녹음해 주세요."
                        if response.headers.get("content-type", "").lower().startswith("application/json"):
                            err_body = bytearray()
                            async for chunk in response.aiter_bytes(chunk_size=1024):
                                if len(err_body) + len(chunk) > 4096:
                                    break
                                err_body.extend(chunk)
                            if len(err_body) <= 4096:
                                try:
                                    parsed_err = json.loads(err_body)
                                    candidate = parsed_err.get("detail") if isinstance(parsed_err, dict) else None
                                    if isinstance(candidate, str) and candidate in _SAFE_TRANSCRIBE_422_DETAILS:
                                        detail = candidate
                                except (ValueError, UnicodeDecodeError):
                                    pass
                        raise HTTPException(422, detail)
                    if response.status_code == 502:
                        raise HTTPException(502, "음성 받아쓰기에 실패했어요. Colab의 Whisper 모델 준비 상태를 확인해 주세요.")
                if path == "/infer/alignment/v2":
                    if response.status_code in {404, 410, 422}:
                        raise HTTPException(502, "시간 정렬 v2 요청을 처리하지 못했습니다. 앱·API·Colab 버전과 녹음을 확인해 주세요.")
                if (
                    path in {"/infer/evaluate", "/infer/rewrite", "/infer/refine", "/infer/analyze"}
                    and response.status_code == 502
                    and response.headers.get("content-type", "").lower().startswith("application/json")
                ):
                    raise HTTPException(503, "올바른 문장이 입력되지 않았습니다. 다시 시도해 주세요.")
                if response.status_code in {429, 503}:
                    raise HTTPException(503, "모델 서버가 처리 중이거나 준비되지 않았습니다. 잠시 후 다시 시도하세요.")
                if response.status_code != 200:
                    raise HTTPException(503, "모델 서버에 연결할 수 없습니다. 운영자에게 문의해 주세요.")
                max_bytes = max_response_bytes_for_path(path)
                declared_length = response.headers.get("content-length")
                if declared_length is not None:
                    try:
                        if int(declared_length.strip()) > max_bytes:
                            raise HTTPException(502, "모델 응답 크기가 제한을 넘었습니다.")
                    except ValueError:
                        pass
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=4096):
                    if len(body) + len(chunk) > max_bytes:
                        raise HTTPException(502, "모델 응답 크기가 제한을 넘었습니다.")
                    body.extend(chunk)
                return schema.model_validate_json(body)
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(504, "모델 응답 시간이 초과됐습니다. 잠시 후 다시 시도하세요.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, "모델 서버가 오프라인입니다. 운영자에게 문의해 주세요.") from exc
    except (ValidationError, ValueError) as exc:
        raise HTTPException(502, "모델 응답 형식이 올바르지 않습니다.") from exc
