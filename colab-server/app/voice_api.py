"""CPU voice endpoint shared by the standalone application API."""
import asyncio
import base64
import binascii
import json

from fastapi import HTTPException, Request

from .schemas import VoiceRequest
from .voice import MAX_AUDIO_BYTES, VoiceError, measure_voice
from .voice import shift_voice
from .schemas import PitchRequest
from .thread_jobs import run_thread_job

_voice_lock = asyncio.Lock()


async def analyze_voice(request: Request) -> dict:
    # Bound the actual streamed body, including clients without Content-Length.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 900_000:
            raise HTTPException(413, "녹음 요청이 너무 큽니다.")
        body.extend(chunk)
    try:
        payload = VoiceRequest.model_validate(json.loads(body))
        data = base64.b64decode(payload.wav_base64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(422, "음성 요청 형식이 올바르지 않습니다.") from exc
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "녹음은 최대 20초입니다.")
    if _voice_lock.locked():
        raise HTTPException(503, "다른 녹음을 분석 중입니다. 잠시 후 다시 시도하세요.")
    async with _voice_lock:
        try:
            return await run_thread_job(measure_voice, data, payload.transcript)
        except VoiceError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, "음성 분석에 실패했습니다.") from exc


async def transform_voice(request: Request) -> dict:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 900_000:
            raise HTTPException(413, "녹음 요청이 너무 큽니다.")
        body.extend(chunk)
    try:
        payload = PitchRequest.model_validate(json.loads(body))
        data = base64.b64decode(payload.wav_base64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(422, "음정 변환 요청 형식이 올바르지 않습니다.") from exc
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "녹음은 최대 20초입니다.")
    if _voice_lock.locked():
        raise HTTPException(503, "다른 녹음을 처리 중입니다. 잠시 후 다시 시도하세요.")
    async with _voice_lock:
        try:
            return await run_thread_job(shift_voice, data, payload.semitones)
        except VoiceError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, "음정 변환에 실패했습니다.") from exc
