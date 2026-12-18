"""Colab-only speech recognition. Weights must be prepared in Drive first."""

import base64
from collections import OrderedDict
import gc
import hashlib
import io
import os
import re
from threading import Lock
import unicodedata
import wave
from pathlib import Path

import numpy as np

DEFAULT_ASR_BACKEND = "faster_whisper"
DEFAULT_ASR_COMPUTE_TYPE = "auto"
DEFAULT_ASR_VAD = "1"
DEFAULT_ASR_INITIAL_PROMPT = ""
# Minimal common Korean/product abbreviations only; never include personal names.
DEFAULT_ASR_HOTWORDS = "UPsist AI IT PPT PDF API"

_VAD_OPTIONS = {
    "threshold": 0.35,
    "neg_threshold": 0.22,
    "min_speech_duration_ms": 100,
    "min_silence_duration_ms": 700,
    "speech_pad_ms": 300,
}

_loaded_asr = None
_RECENT_ASR_MAX = 8
_recent_asr_lock = Lock()
_recent_asr_cache: OrderedDict[str, str] = OrderedDict()


def _audio_sha256_from_base64(wav_base64: str) -> str | None:
    if not isinstance(wav_base64, str) or not wav_base64:
        return None
    try:
        raw = base64.b64decode(wav_base64, validate=True)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(raw).hexdigest()


def _remember_recent_transcript(audio_sha: str, text: str) -> None:
    with _recent_asr_lock:
        _recent_asr_cache[audio_sha] = text
        _recent_asr_cache.move_to_end(audio_sha)
        while len(_recent_asr_cache) > _RECENT_ASR_MAX:
            _recent_asr_cache.popitem(last=False)


def lookup_recent_transcript(wav_base64: str) -> str | None:
    audio_sha = _audio_sha256_from_base64(wav_base64)
    if audio_sha is None:
        return None
    with _recent_asr_lock:
        text = _recent_asr_cache.get(audio_sha)
        if text is not None:
            _recent_asr_cache.move_to_end(audio_sha)
        return text


class SpeechInputError(ValueError):
    """The recording cannot produce text long enough for correction."""


def _is_falsy_env(value: str | None) -> bool:
    return (value or "").strip().lower() in {"0", "false", "off", "no"}


def _has_disallowed_script(text: str) -> bool:
    """Check decoded text, never Whisper's byte-encoded vocabulary spelling."""
    for char in text:
        if "A" <= char <= "Z" or "a" <= char <= "z" or "0" <= char <= "9":
            continue
        hangul = (
            "\uac00" <= char <= "\ud7a3"
            or "\u1100" <= char <= "\u11ff"
            or "\u3130" <= char <= "\u318f"
            or "\ua960" <= char <= "\ua97f"
            or "\ud7b0" <= char <= "\ud7ff"
        )
        if unicodedata.category(char)[0] in {"L", "N"} and not hangul:
            return True
    return False


def configured_asr_backend() -> str:
    raw = (
        os.environ.get("UPSIST_ASR_BACKEND", DEFAULT_ASR_BACKEND)
        .strip()
        .lower()
        .replace("-", "_")
    )
    if not raw or raw == "faster_whisper":
        return "faster_whisper"
    if raw == "transformers":
        return "transformers"
    raise RuntimeError(
        "UPSIST_ASR_BACKEND는 'faster_whisper' 또는 'transformers'만 지원합니다."
    )


def configured_asr_vad_enabled() -> bool:
    return not _is_falsy_env(os.environ.get("UPSIST_ASR_VAD", DEFAULT_ASR_VAD))


def configured_asr_hints() -> tuple[str | None, str | None]:
    if _is_falsy_env(os.environ.get("UPSIST_ASR_HINTS", "1")):
        return None, None
    raw_prompt = os.environ.get(
        "UPSIST_ASR_INITIAL_PROMPT", DEFAULT_ASR_INITIAL_PROMPT
    )
    raw_hotwords = os.environ.get("UPSIST_ASR_HOTWORDS", DEFAULT_ASR_HOTWORDS)
    prompt = re.sub(r"[\x00-\x1f\x7f]+", " ", raw_prompt).strip()[:200]
    hotwords = re.sub(r"[\x00-\x1f\x7f]+", " ", raw_hotwords).strip()[:120]
    return (prompt or None), (hotwords or None)


def hangul_suppress_tokens(tokenizer, vocab_size: int, original=()) -> list[int]:
    """Constrain acoustic decoding to Hangul, ASCII English/digits, and punctuation.

    Preserve special tokens and the model's original non-speech suppression.
    Incomplete UTF-8 pieces may decode as U+FFFD individually but are required
    to assemble Hangul tokens; only the completed output rejects U+FFFD.
    """
    blocked = set(original or ())
    special = set(tokenizer.all_special_ids)
    for start in range(0, vocab_size, 512):
        ids = [i for i in range(start, min(start + 512, vocab_size)) if i not in special]
        pieces = tokenizer.batch_decode(
            [[i] for i in ids], skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for token_id, piece in zip(ids, pieces, strict=True):
            if _has_disallowed_script(piece):
                blocked.add(token_id)
    return sorted(blocked)


def hangul_suppress_tokens_hf(hf_tokenizer) -> list[int]:
    """Build suppress_tokens for faster-whisper using its tokenizers.Tokenizer."""
    added = (
        hf_tokenizer.get_added_tokens_decoder()
        if hasattr(hf_tokenizer, "get_added_tokens_decoder")
        else {}
    )
    special = {
        token_id for token_id, token in added.items() if getattr(token, "special", False)
    }
    vocab_size = hf_tokenizer.get_vocab_size()
    blocked: set[int] = set()
    for start in range(0, vocab_size, 512):
        ids = [
            i for i in range(start, min(start + 512, vocab_size)) if i not in special
        ]
        if not ids:
            continue
        pieces = hf_tokenizer.decode_batch(
            [[i] for i in ids], skip_special_tokens=False
        )
        for token_id, piece in zip(ids, pieces, strict=True):
            if piece.startswith("<|") and piece.endswith("|>"):
                continue
            if _has_disallowed_script(piece):
                blocked.add(token_id)
    # Leading -1 instructs faster-whisper to keep its default non-speech tokens.
    return [-1, *sorted(blocked)]


def configured_asr_path() -> Path | None:
    value = os.environ.get("UPSIST_ASR_MODEL_PATH", "").strip()
    if not value:
        return None
    path = Path(value)
    backend = configured_asr_backend()
    if backend == "faster_whisper":
        required = ("model.bin", "config.json", "tokenizer.json")
        if not path.is_dir() or any(not (path / name).is_file() for name in required):
            raise RuntimeError(
                "UPSIST_ASR_MODEL_PATH에 faster-whisper 로컬 모델 파일"
                "(model.bin, config.json, tokenizer.json)이 필요합니다."
            )
        return path
    if not (path / "config.json").is_file():
        raise RuntimeError("UPSIST_ASR_MODEL_PATH의 Whisper config.json을 찾지 못했습니다.")
    return path


def resolve_faster_whisper_runtime(
    requested_device: str | None = None,
    requested_compute_type: str | None = None,
) -> tuple[str, str, dict]:
    """Choose device and compute_type supported by installed CUDA/CTranslate2."""
    import ctranslate2

    req_device = (
        (requested_device if requested_device is not None else os.environ.get("UPSIST_ASR_DEVICE", "auto"))
        .strip()
        .lower()
        or "auto"
    )
    req_compute = (
        (
            requested_compute_type
            if requested_compute_type is not None
            else os.environ.get("UPSIST_ASR_COMPUTE_TYPE", DEFAULT_ASR_COMPUTE_TYPE)
        )
        .strip()
        .lower()
        or "auto"
    )
    if req_device not in {"auto", "cuda", "cpu"}:
        req_device = "auto"

    try:
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda_count = 0

    device = "cuda" if (req_device in {"auto", "cuda"} and cuda_count > 0) else "cpu"
    try:
        supported = set(ctranslate2.get_supported_compute_types(device))
    except Exception:
        supported = {"float32"}

    fallback_reason = None
    if req_device == "cuda" and cuda_count <= 0:
        fallback_reason = "cuda_unavailable"

    preferred = (
        ("int8_float16", "float16", "int8_float32", "float32")
        if device == "cuda"
        else ("int8", "float32")
    )
    if req_compute != "auto":
        if req_compute in supported:
            compute_type = req_compute
        else:
            compute_type = next((c for c in preferred if c in supported), "float32")
            fallback_reason = (
                f"requested_compute_type_unsupported:{req_compute}->{compute_type}"
            )
    else:
        compute_type = next((c for c in preferred if c in supported), "float32")

    return device, compute_type, {
        "device": device,
        "compute_type": compute_type,
        "cuda_count": cuda_count,
        "supported_compute_types": sorted(supported),
        "fallback_reason": fallback_reason,
    }


def unload_asr() -> None:
    """Release cached ASR model handles so benchmark presets measure cold loads cleanly."""
    global _loaded_asr
    _loaded_asr = None
    with _recent_asr_lock:
        _recent_asr_cache.clear()
    gc.collect()
    import sys

    torch = sys.modules.get("torch")
    if (
        torch is not None
        and hasattr(torch, "cuda")
        and callable(getattr(torch.cuda, "is_available", None))
        and torch.cuda.is_available()
    ):
        torch.cuda.empty_cache()


def _read_audio(wav_base64):
    try:
        raw = base64.b64decode(wav_base64, validate=True)
        if len(raw) > 640044:
            raise ValueError("audio size")
        with wave.open(io.BytesIO(raw), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError("audio format")
            frames = wav.getnframes()
            if not 16000 <= frames <= 320000:
                raise ValueError("audio duration")
            samples = wav.readframes(frames)
            if len(samples) != frames * 2:
                raise ValueError("truncated audio")
    except (ValueError, EOFError, wave.Error) as exc:
        raise SpeechInputError("올바른 1~20초 음성을 보내 주세요.") from exc

    y = np.frombuffer(samples, dtype="<i2").astype(np.float32) / 32768
    # Remove microphone DC bias before the silence check; do not amplify DC/noise
    # into apparent speech. Only a bounded gain is applied to quiet, valid speech.
    y = y - np.mean(y)
    rms = float(np.sqrt(np.mean(y * y)))
    if rms < 0.005:
        raise SpeechInputError("말소리가 너무 작거나 없어요. 다시 녹음해 주세요.")
    peak = float(np.max(np.abs(y)))
    gain = min(3.0, 0.05 / rms, 0.95 / max(peak, 1e-6))
    if gain > 1.0:
        y = y * gain
    return y


def _detect_speech_chunks(y: np.ndarray, sample_rate: int = 16000) -> list[dict]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = np.ascontiguousarray(y, dtype=np.float32)
    return get_speech_timestamps(
        audio,
        vad_options=VadOptions(**_VAD_OPTIONS),
        sampling_rate=sample_rate,
    )


def _extract_speech_for_asr(
    y: np.ndarray, sample_rate: int = 16000
) -> tuple[np.ndarray, dict]:
    """Run Silero VAD on an ASR-only copy; never mutate or trim original waveforms."""
    y_copy = np.array(y, dtype=np.float32, copy=True)
    if not configured_asr_vad_enabled():
        return y_copy, {
            "vad_applied": False,
            "chunk_count": 1,
            "speech_seconds": len(y_copy) / sample_rate,
        }
    chunks = _detect_speech_chunks(y_copy, sample_rate=sample_rate)
    if not chunks:
        raise SpeechInputError("말소리가 너무 작거나 없어요. 다시 녹음해 주세요.")
    bridge = np.zeros(int(sample_rate * 0.15), dtype=np.float32)
    pieces: list[np.ndarray] = []
    speech_samples = 0
    for idx, chunk in enumerate(chunks):
        start = max(0, int(chunk["start"]))
        end = min(len(y_copy), int(chunk["end"]))
        if end <= start:
            continue
        if pieces:
            pieces.append(bridge)
        segment = y_copy[start:end]
        pieces.append(segment)
        speech_samples += len(segment)
    if not pieces:
        raise SpeechInputError("말소리가 너무 작거나 없어요. 다시 녹음해 주세요.")
    return np.concatenate(pieces), {
        "vad_applied": True,
        "chunk_count": len(chunks),
        "speech_seconds": speech_samples / sample_rate,
    }


def _transcribe_transformers(path: Path, y_asr: np.ndarray) -> str:
    global _loaded_asr
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    cached = _loaded_asr
    if (
        isinstance(cached, tuple)
        and len(cached) == 4
        and cached[0] == path
    ):
        _, processor, model, suppressed = cached
    elif (
        isinstance(cached, tuple)
        and len(cached) == 5
        and cached[0] == "transformers"
        and cached[1] == path
    ):
        _, _, processor, model, suppressed = cached
    else:
        processor = AutoProcessor.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        model = (
            WhisperForConditionalGeneration.from_pretrained(
                path, dtype=torch.float16, local_files_only=True,
                trust_remote_code=False, use_safetensors=True,
            )
            .to("cuda")
            .eval()
        )
        suppressed = hangul_suppress_tokens(
            processor.tokenizer, model.config.vocab_size,
            model.generation_config.suppress_tokens,
        )
        _loaded_asr = ("transformers", path, processor, model, suppressed)
    inputs = processor(
        y_asr, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
    )
    features = inputs.input_features.to("cuda", dtype=torch.float16)
    attention_mask = inputs.attention_mask.to("cuda")
    with torch.inference_mode():
        ids = model.generate(
            features, attention_mask=attention_mask, language="ko",
            task="transcribe", max_new_tokens=256, num_beams=3, do_sample=False,
            suppress_tokens=suppressed, return_timestamps=False,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _transcribe_faster_whisper(path: Path, y_asr: np.ndarray) -> str:
    global _loaded_asr
    from faster_whisper import WhisperModel

    device, compute_type, _runtime = resolve_faster_whisper_runtime()
    cached = _loaded_asr
    if (
        isinstance(cached, tuple)
        and len(cached) == 6
        and cached[0] == "faster_whisper"
        and cached[1] == path
        and cached[2] == device
        and cached[3] == compute_type
    ):
        _, _, _, _, model, suppressed = cached
    else:
        try:
            model = WhisperModel(
                str(path),
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        except RuntimeError:
            if device != "cuda" or compute_type == "float16":
                raise
            compute_type = "float16"
            model = WhisperModel(
                str(path),
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        suppressed = hangul_suppress_tokens_hf(model.hf_tokenizer)
        _loaded_asr = ("faster_whisper", path, device, compute_type, model, suppressed)

    initial_prompt, hotwords = configured_asr_hints()
    kwargs = {
        "language": "ko",
        "task": "transcribe",
        "beam_size": 3,
        "best_of": 3,
        "temperature": (0.0, 0.2),
        "condition_on_previous_text": False,
        "vad_filter": False,
        "without_timestamps": True,
        "max_new_tokens": 256,
        "no_speech_threshold": 0.75,
        "log_prob_threshold": -1.2,
        "compression_ratio_threshold": 2.6,
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 0,
        "suppress_blank": True,
        "suppress_tokens": suppressed,
    }
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    if hotwords:
        kwargs["hotwords"] = hotwords
    segments, _info = model.transcribe(y_asr, **kwargs)
    return " ".join(
        segment.text.strip() for segment in segments if segment.text.strip()
    ).strip()


def transcribe(wav_base64):
    from .local_llm import ModelBusyError, ModelError, _generation_lock

    y = _read_audio(wav_base64)
    if not _generation_lock.acquire(blocking=False):
        raise ModelBusyError("모델 처리 중입니다.")
    try:
        backend = configured_asr_backend()
        path = configured_asr_path()
        if path is None:
            raise ModelError("Colab Whisper 모델을 준비해 주세요.")

        y_asr, _vad_meta = _extract_speech_for_asr(y)
        if backend == "faster_whisper":
            text = _transcribe_faster_whisper(path, y_asr)
        else:
            text = _transcribe_transformers(path, y_asr)

        if _has_disallowed_script(text) or "\ufffd" in text:
            raise SpeechInputError(
                "인식할 수 없는 외국 문자가 포함되어 있어요. 원본을 듣고 실제 발화를 확인하거나 다시 녹음해 주세요."
            )
        if len(text) < 2:
            raise SpeechInputError("받아쓴 말이 너무 짧아요. 문장으로 다시 말해 주세요.")
        if len(text) > 1000:
            raise SpeechInputError("받아쓴 문장이 너무 길어요. 짧게 나눠 말해 주세요.")
        audio_sha = _audio_sha256_from_base64(wav_base64)
        if audio_sha is not None:
            _remember_recent_transcript(audio_sha, text)
        return {"text": text}
    except (ModelError, SpeechInputError):
        raise
    except Exception as exc:
        raise ModelError(
            "Whisper 모델을 로드하거나 음성을 받아쓰지 못했습니다."
        ) from exc
    finally:
        _generation_lock.release()
