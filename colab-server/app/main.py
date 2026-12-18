import asyncio
import base64
import binascii
import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from .config import get_settings
from .local_llm import ModelBusyError, ModelError, analyze_context, initialize_model, is_model_ready, rewrite_text
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    RewriteRequest,
    RewriteResponse,
)
from .security import enforce_rate_limit, require_access_token
from .voice import MAX_AUDIO_BYTES, VoiceError, measure_voice
from .schemas import VoiceRequest

_voice_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not get_settings().access_token:
        raise RuntimeError("UPSIST_ACCESS_TOKEN is required before starting the server")
    await asyncio.to_thread(initialize_model)
    yield


app = FastAPI(
    title="UPsist API",
    description="상황 기반 한국어 말투 교정 API",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.exception_handler(ModelError)
async def model_error_handler(_: Request, exc: ModelError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE if isinstance(exc, ModelBusyError) else status.HTTP_502_BAD_GATEWAY,
        content={"detail": str(exc)},
    )


@app.get("/health", response_model=HealthResponse, dependencies=[Depends(require_access_token)])
async def health() -> HealthResponse:
    if not is_model_ready():
        raise HTTPException(status_code=503, detail="모델이 아직 준비되지 않았습니다.")
    return HealthResponse(model=get_settings().model_id)


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    dependencies=[Depends(require_access_token), Depends(enforce_rate_limit)],
)
async def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
    return await analyze_context(payload)


@app.post("/voice/analyze", dependencies=[Depends(require_access_token), Depends(enforce_rate_limit)])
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
        job = asyncio.create_task(asyncio.to_thread(measure_voice, data, payload.transcript))
        try:
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            # Do not release capacity while a cancelled client's CPU job is still running.
            await job
            raise
        except VoiceError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, "음성 분석에 실패했습니다.") from exc


@app.post(
    "/rewrite",
    response_model=RewriteResponse,
    dependencies=[Depends(require_access_token), Depends(enforce_rate_limit)],
)
async def rewrite(payload: RewriteRequest) -> RewriteResponse:
    try:
        return await rewrite_text(payload)
    except ModelError:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="서버 내부 오류가 발생했습니다.",
        ) from exc
