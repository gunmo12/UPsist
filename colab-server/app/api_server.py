"""CPU-only application API for Cloud Run; does not import torch or load weights."""

import os
import time
from collections import deque
from contextlib import asynccontextmanager
from threading import Lock

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.routing import APIRoute

from .audio_pipeline import import_audio, transcribe_audio, correct_prosody, analyze_prosody
from .schemas import ProsodyAnalysis

from .remote_model import model_connection, request_model
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    RewriteRequest,
    RewriteResponse,
)
from .firebase_security import require_user, project_id
from .voice_api import analyze_voice
from .voice_api import transform_voice
from .schemas import EvaluationResponse, RefineRequest

_requests: deque[float] = deque()
_user_requests: dict[str, deque[float]] = {}
_rate_lock = Lock()
_TEXT_BODY_LIMIT = 64 * 1024


class BoundedTextRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def bounded_handler(request: Request):
            size = 0

            async def receive():
                nonlocal size
                message = await request.receive()
                if message["type"] == "http.request":
                    size += len(message.get("body", b""))
                    if size > _TEXT_BODY_LIMIT:
                        raise HTTPException(413, "문장 요청이 너무 큽니다.")
                return message

            return await handle(Request(request.scope, receive=receive))

        return bounded_handler


def rate_limit(request: Request) -> None:
    # Per-instance global ceiling plus per-verified-user quota. Neither trusts XFF.
    now = time.monotonic()
    limit = max(1, int(os.getenv("REQUEST_LIMIT", "30")))
    user_limit = max(1, int(os.getenv("USER_REQUEST_LIMIT", "10")))
    uid = request.state.user_uid
    with _rate_lock:
        while _requests and _requests[0] <= now - 60:
            _requests.popleft()
        for key in list(_user_requests):
            queue = _user_requests[key]
            while queue and queue[0] <= now - 60:
                queue.popleft()
            if not queue:
                del _user_requests[key]
        queue = _user_requests.get(uid, deque())
        if len(_requests) >= limit or len(queue) >= user_limit:
            raise HTTPException(
                429,
                "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.",
                headers={"Retry-After": "60"},
            )
        _requests.append(now)
        queue.append(now)
        _user_requests[uid] = queue


@asynccontextmanager
async def lifespan(application: FastAPI):
    project_id()
    model_connection()
    async with httpx.AsyncClient(
        trust_env=False, limits=httpx.Limits(max_connections=4)
    ) as client:
        application.state.model_client = client
        yield


app = FastAPI(
    title="UPsist application API",
    version="0.4.2-dev.1",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)
protected = [Depends(require_user), Depends(rate_limit)]
text_routes = APIRouter(route_class=BoundedTextRoute, dependencies=protected)


@app.get("/live")
async def live() -> dict:
    # Liveness is intentionally independent from Colab availability.
    return {"status": "ok", "service": "upsist-api"}


@app.get("/health", response_model=HealthResponse, dependencies=protected)
async def health(request: Request) -> HealthResponse:
    return await request_model(
        request.app.state.model_client, "/health", HealthResponse
    )


@text_routes.post("/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    return await request_model(
        request.app.state.model_client, "/infer/analyze", AnalyzeResponse, payload
    )


@text_routes.post("/rewrite", response_model=RewriteResponse)
async def rewrite(payload: RewriteRequest, request: Request) -> RewriteResponse:
    return await request_model(
        request.app.state.model_client, "/infer/rewrite", RewriteResponse, payload
    )


app.add_api_route(
    "/voice/analyze", analyze_voice, methods=["POST"], dependencies=protected
)


@text_routes.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(payload: RewriteRequest, request: Request) -> EvaluationResponse:
    return await request_model(
        request.app.state.model_client, "/infer/evaluate", EvaluationResponse, payload
    )


@text_routes.post("/refine", response_model=RewriteResponse)
async def refine(payload: RefineRequest, request: Request) -> RewriteResponse:
    return await request_model(
        request.app.state.model_client, "/infer/refine", RewriteResponse, payload
    )


app.include_router(text_routes)


app.add_api_route(
    "/voice/transform", transform_voice, methods=["POST"], dependencies=protected
)

app.add_api_route(
    "/voice/import", import_audio, methods=["POST"], dependencies=protected
)
app.add_api_route(
    "/voice/transcribe", transcribe_audio, methods=["POST"], dependencies=protected
)
app.add_api_route(
    "/voice/prosody", correct_prosody, methods=["POST"], dependencies=protected
)
app.add_api_route(
    "/voice/prosody/v2/analyze", analyze_prosody, methods=["POST"],
    response_model=ProsodyAnalysis, dependencies=protected
)
