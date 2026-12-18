"""Colab-only inference worker. Never expose application or audio endpoints here."""

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .schemas import AudioInput, Transcript, ProsodyAnalysisInput, AlignmentAnalysis
from .speech_worker import (
    SpeechInputError,
    configured_asr_path,
    lookup_recent_transcript,
    transcribe,
)
from .thread_jobs import run_thread_job

from .config import get_settings
from .local_llm import (
    ModelBusyError,
    ModelError,
    analyze_context,
    initialize_model,
    is_model_ready,
    rewrite_text,
)
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    RewriteRequest,
    RewriteResponse,
)
from .schemas import EvaluationResponse, RefineRequest
from .local_llm import evaluate_text, refine_text

_alignment_lock = Lock()
logger = logging.getLogger("uvicorn.error")


def require_model_token(authorization: str | None = Header(default=None)) -> None:
    expected = os.getenv("UPSIST_MODEL_TOKEN", "").strip()
    if not expected:
        raise HTTPException(503, "모델 서버 인증이 설정되지 않았습니다.")
    scheme, _, supplied = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            401,
            "모델 서버 인증에 실패했습니다.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    if len(os.getenv("UPSIST_MODEL_TOKEN", "").strip()) < 32:
        raise RuntimeError("UPSIST_MODEL_TOKEN must contain at least 32 characters")
    if not get_settings().model_path:
        raise RuntimeError("LLM_MODEL_PATH is required; prepare the Drive model first")
    configured_asr_path()
    await asyncio.to_thread(initialize_model)
    if os.getenv("UPSIST_ALIGNMENT_MODEL_PATH", "").strip():
        from .alignment import load_alignment

        try:
            await run_thread_job(load_alignment)
            logger.info("Korean alignment model ready")
        except Exception:
            logger.warning("Korean alignment model could not be loaded")
    yield


app = FastAPI(
    title="UPsist inference worker",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
    dependencies=[Depends(require_model_token)],
)


@app.exception_handler(ModelError)
async def model_error_handler(_: Request, exc: ModelError) -> JSONResponse:
    return JSONResponse(
        status_code=503 if isinstance(exc, ModelBusyError) else 502,
        content={
            "detail": "모델이 처리 중이거나 추론에 실패했습니다. 다시 시도해 주세요."
        },
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    if not is_model_ready():
        raise HTTPException(503, "모델이 아직 준비되지 않았습니다.")
    return HealthResponse(model=get_settings().model_id)


@app.post("/infer/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
    return await analyze_context(payload)


@app.post("/infer/rewrite", response_model=RewriteResponse)
async def rewrite(payload: RewriteRequest) -> RewriteResponse:
    return await rewrite_text(payload)


@app.post("/infer/evaluate", response_model=EvaluationResponse)
async def evaluate(payload: RewriteRequest) -> EvaluationResponse:
    return await evaluate_text(payload)


@app.post("/infer/refine", response_model=RewriteResponse)
async def refine(payload: RefineRequest) -> RewriteResponse:
    return await refine_text(payload)


@app.post("/infer/transcribe", response_model=Transcript)
async def transcribe_recording(payload: AudioInput):
    try:
        return await run_thread_job(transcribe, payload.wav_base64)
    except SpeechInputError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/infer/prosody")
async def retired_prosody():
    raise HTTPException(410, "네 구간 억양 계획은 중단했습니다. v2 시간 정렬 분석을 사용해 주세요.")


def _align_recording(payload):
    from .alignment import align_local, configured_alignment_backend
    from .speech_worker import _read_audio

    y = _read_audio(payload.wav_base64)
    align_dir = os.getenv("UPSIST_ALIGNMENT_MODEL_PATH", "").strip()
    is_qwen3 = False
    if align_dir:
        try:
            is_qwen3 = configured_alignment_backend(Path(align_dir)) == "qwen3_forced_aligner"
        except Exception:
            is_qwen3 = False

    if not is_qwen3:
        if not _alignment_lock.acquire(blocking=False):
            raise ModelBusyError("시간 정렬 처리 중입니다.")
        try:
            return align_local(y, payload.transcript)
        finally:
            _alignment_lock.release()

    ref_text = None
    if configured_asr_path() is not None:
        ref_text = lookup_recent_transcript(payload.wav_base64)
        if ref_text is None:
            try:
                asr_out = transcribe(payload.wav_base64)
                ref_text = asr_out["text"] if isinstance(asr_out, dict) else str(asr_out)
            except SpeechInputError:
                ref_text = ""

    if not _alignment_lock.acquire(blocking=False):
        raise ModelBusyError("시간 정렬 처리 중입니다.")
    try:
        return align_local(y, payload.transcript, reference_transcript=ref_text)
    finally:
        _alignment_lock.release()


@app.post("/infer/alignment/v2", response_model=AlignmentAnalysis)
async def align_recording(payload: ProsodyAnalysisInput):
    try:
        return await run_thread_job(_align_recording, payload)
    except SpeechInputError as exc:
        raise HTTPException(422, str(exc)) from exc
