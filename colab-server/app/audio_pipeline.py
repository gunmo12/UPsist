"""Bounded audio import and versioned source-prosody diagnostics."""

import asyncio
import base64
import io
import json
import os
import subprocess
import tempfile
import wave

from fastapi import HTTPException, Request
from .schemas import AudioInput, Transcript, ProsodyAnalysisInput, AlignmentAnalysis

from .voice import VoiceError, read_wav
from .voice_api import _voice_lock
from .remote_model import request_model
from .thread_jobs import run_thread_job

_prosody_lock = asyncio.Lock()


def wav_bytes(pcm: bytes) -> bytes:
    with io.BytesIO() as output:
        with wave.open(output, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm)
        return output.getvalue()


async def body_json(request: Request, limit=900_000):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "음성 파일이 너무 큽니다.")
        body.extend(chunk)
    try:
        return json.loads(body)
    except ValueError as exc:
        raise HTTPException(422, "올바른 음성 요청이 아닙니다.") from exc


def _is_isobmff(data: bytes) -> bool:
    return len(data) >= 8 and data[4:8] == b"ftyp"


def normalize_audio(data: bytes):
    if not data or len(data) > 5_000_000:
        raise VoiceError("파일은 5MB 이하로 선택해 주세요.")
    # No shell, user-controlled filenames, network protocols, or permanent recordings.
    output_args = [
        "-t",
        "21",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-fs",
        "672000",
        "pipe:1",
    ]
    try:
        if _is_isobmff(data):
            # ISO BMFF (M4A/MP4) may place moov at EOF and requires seekable input.
            with tempfile.TemporaryDirectory(prefix="upsist-import-") as tmpdir:
                input_path = os.path.join(tmpdir, "input.m4a")
                with open(input_path, "wb") as handle:
                    handle.write(data)
                result = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-protocol_whitelist",
                        "file,pipe",
                        "-f",
                        "mov",
                        "-i",
                        input_path,
                        *output_args,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    check=True,
                )
        else:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "pipe",
                    "-i",
                    "pipe:0",
                    *output_args,
                ],
                input=data,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=True,
            )
    except (subprocess.SubprocessError, FileNotFoundError) as exc:
        raise VoiceError(
            "음성 파일을 읽지 못했습니다. WAV·MP3·M4A 형식과 서버 배포를 확인해 주세요."
        ) from exc
    if not 32000 <= len(result.stdout) <= 640000 or len(result.stdout) % 2:
        raise VoiceError("1초 이상 20초 이하 음성만 업로드해 주세요.")
    return {"wav_base64": base64.b64encode(wav_bytes(result.stdout)).decode()}


async def import_audio(request: Request):
    payload = await body_json(request, 6_700_000)
    try:
        encoded = payload["audio_base64"]
        if not isinstance(encoded, str) or len(encoded) > 6_666_668:
            raise ValueError()
        data = base64.b64decode(encoded, validate=True)
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(422, "음성 파일 형식 오류") from exc
    if _voice_lock.locked():
        raise HTTPException(503, "다른 음성을 처리 중입니다.")
    async with _voice_lock:
        try:
            return await run_thread_job(normalize_audio, data)
        except VoiceError as exc:
            raise HTTPException(422, str(exc)) from exc


async def transcribe_audio(request: Request):
    try:
        payload = AudioInput.model_validate(await body_json(request))
        read_wav(base64.b64decode(payload.wav_base64, validate=True))
    except ValueError as exc:
        raise HTTPException(422, "올바른 1~20초 음성이 아닙니다.") from exc
    return await request_model(
        request.app.state.model_client, "/infer/transcribe", Transcript, payload
    )


async def correct_prosody(request: Request):
    # Both old clients and direct calls must fail explicitly; never four-chunk fallback.
    raise HTTPException(410, "이전 네 구간 억양 변조는 중단했습니다. 앱과 서버를 v2 분석 버전으로 함께 업데이트해 주세요.")


async def analyze_prosody(request: Request):
    from functools import partial
    import inspect
    from .prosody_analysis import source_pitch, synthesize_and_verify_prosody

    try:
        payload = ProsodyAnalysisInput.model_validate(await body_json(request))
        data = base64.b64decode(payload.wav_base64, validate=True)
        y = read_wav(data)
    except ValueError as exc:
        raise HTTPException(422, "v2 음정 분석 요청 형식과 1~20초 녹음을 확인해 주세요.") from exc
    if _prosody_lock.locked():
        raise HTTPException(503, "다른 억양을 분석 중입니다.")
    async with _prosody_lock:
        try:
            pitch_diag: dict = {}

            async def _run_source_pitch():
                async with _voice_lock:
                    if "diagnostics" in inspect.signature(source_pitch).parameters:
                        return await run_thread_job(
                            partial(source_pitch, data, diagnostics=pitch_diag)
                        )
                    return await run_thread_job(source_pitch, data)

            pitch_task = asyncio.create_task(_run_source_pitch())
            align_task = asyncio.create_task(
                request_model(
                    request.app.state.model_client,
                    "/infer/alignment/v2",
                    AlignmentAnalysis,
                    payload,
                )
            )
            try:
                frames, alignment = await asyncio.gather(pitch_task, align_task)
            except BaseException:
                for task in (pitch_task, align_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(pitch_task, align_task, return_exceptions=True)
                raise
            if (alignment.transcript != payload.transcript
                    or alignment.language != payload.language
                    or abs(alignment.duration_seconds - len(y) / 16000) > 1e-6):
                raise HTTPException(502, "정렬 응답이 요청한 녹음·원문과 다릅니다.")
            async with _voice_lock:
                synth_params = inspect.signature(synthesize_and_verify_prosody).parameters
                synth_kwargs = {}
                if "raw_voiced_mask" in synth_params:
                    synth_kwargs["raw_voiced_mask"] = pitch_diag.get("raw_voiced_mask")
                if "shorten_pauses" in synth_params:
                    synth_kwargs["shorten_pauses"] = payload.shorten_pauses
                if "adjust_tempo" in synth_params:
                    synth_kwargs["adjust_tempo"] = payload.adjust_tempo
                return await run_thread_job(
                    partial(
                        synthesize_and_verify_prosody,
                        data,
                        alignment,
                        frames,
                        payload.tone,
                        payload.purpose,
                        **synth_kwargs,
                    )
                )
        except VoiceError as exc:
            raise HTTPException(422, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, "음정 분석에 실패했습니다. 원본 음성과 문장 교정 결과는 유지됩니다.") from exc
