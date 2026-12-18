"""Offline unit tests for Qwen3-ForcedAligner backend, safety guards, cache, and worker integration.

Runs on CPU without torch, transformers, or soynlp installed by mocking ML modules via monkeypatch.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import types
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import alignment, model_server, speech_worker
from app.local_llm import ModelBusyError

REV_HEX = "a" * 40


@pytest.fixture(autouse=True)
def _reset_alignment_and_asr_state(monkeypatch):
    monkeypatch.setattr(alignment, "_loaded_alignment", None)
    speech_worker.unload_asr()
    yield
    alignment._loaded_alignment = None
    speech_worker.unload_asr()


def _speech_wave(
    duration: float = 2.0,
    active_spans: list[tuple[float, float]] | None = None,
    sr: int = 16000,
) -> np.ndarray:
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    y = np.zeros(n, dtype=np.float32)
    spans = active_spans if active_spans is not None else [(0.05, duration - 0.05)]
    for start, end in spans:
        mask = (t >= start) & (t <= end)
        y = np.where(mask, np.float32(0.25) * np.sin(2.0 * math.pi * 220.0 * t), y).astype(np.float32)
    return y


def _wav_base64_from_array(y: np.ndarray, sr: int = 16000) -> str:
    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype("<i2").tobytes()
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes(pcm)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_model_dir(tmp_path, *, config: dict | None = None, revision: str = REV_HEX, index_only: bool = False):
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "upsist-model-revision.txt").write_text(revision + "\n", encoding="utf-8")
    if index_only:
        (model_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    else:
        (model_dir / "model.safetensors").write_bytes(b"fake-safetensors")
    if config is not None:
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return model_dir


class _FakeTensor:
    def __init__(self, data, *, is_float: bool):
        self.data = data
        self._is_float = is_float
        self.moved_to: list[tuple[object, object]] = []

    def is_floating_point(self) -> bool:
        return self._is_float

    def to(self, device=None, dtype=None):
        self.moved_to.append((device, dtype))
        return self


def _install_fake_torch(monkeypatch, *, cuda_available: bool = False):
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.inference_mode = contextlib.nullcontext
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: cuda_available,
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return fake_torch


def _install_qwen_runtime(
    monkeypatch,
    tmp_path,
    decoded_items: list[dict],
    *,
    infer_error: Exception | None = None,
    recorded_tensors: dict | None = None,
):
    _install_fake_torch(monkeypatch, cuda_available=False)
    model_dir = _make_model_dir(
        tmp_path,
        config={"model_type": "qwen3_forced_aligner", "timestamp_token_id": 151705},
    )
    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("UPSIST_ALIGNMENT_BACKEND", "qwen3_forced_aligner")

    class FakeProcessor:
        def prepare_forced_aligner_inputs(self, *, audio, transcript, language):
            assert language == "Korean"
            input_ids = _FakeTensor([[1, 2, 3]], is_float=False)
            features = _FakeTensor([0.1, 0.2], is_float=True)
            if recorded_tensors is not None:
                recorded_tensors["input_ids"] = input_ids
                recorded_tensors["features"] = features
            return {"input_ids": input_ids, "input_features": features}, [transcript.split()]

        def decode_forced_alignment(self, *, logits, input_ids, word_lists, timestamp_token_id):
            assert timestamp_token_id == 151705
            return [decoded_items]

    class FakeModel:
        device = "cuda:0"
        dtype = "fp16"
        config = SimpleNamespace(timestamp_token_id=151705)

        def __call__(self, **inputs):
            if infer_error is not None:
                raise infer_error
            return SimpleNamespace(logits="fake_logits")

    key = (model_dir.resolve(), REV_HEX, "auto", "qwen3_forced_aligner")
    monkeypatch.setattr(alignment, "load_alignment", lambda: (key, FakeProcessor(), FakeModel()))
    return model_dir


# --------------------------------------------------------------------------- 1. Backend detection
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model_type": "qwen3_asr"}, "qwen3_forced_aligner"),
        ({"model_type": "qwen3_forced_aligner"}, "qwen3_forced_aligner"),
        ({"model_type": "custom", "timestamp_token_id": 151705}, "qwen3_forced_aligner"),
        ({"model_type": "wav2vec2"}, "wav2vec2_ctc"),
        (None, "wav2vec2_ctc"),
    ],
)
def test_configured_alignment_backend_auto_detection(tmp_path, monkeypatch, config, expected):
    monkeypatch.delenv("UPSIST_ALIGNMENT_BACKEND", raising=False)
    model_dir = _make_model_dir(tmp_path, config=config)
    assert alignment.configured_alignment_backend(model_dir) == expected


@pytest.mark.parametrize(
    ("env_val", "expected"),
    [
        ("qwen3", "qwen3_forced_aligner"),
        ("qwen3-forced-aligner", "qwen3_forced_aligner"),
        ("ctc", "wav2vec2_ctc"),
        ("wav2vec2", "wav2vec2_ctc"),
        ("wav2vec2_ctc", "wav2vec2_ctc"),
    ],
)
def test_configured_alignment_backend_explicit_and_invalid(monkeypatch, env_val, expected):
    monkeypatch.setenv("UPSIST_ALIGNMENT_BACKEND", env_val)
    assert alignment.configured_alignment_backend(None) == expected

    monkeypatch.setenv("UPSIST_ALIGNMENT_BACKEND", "unsupported_xyz")
    with pytest.raises(alignment.AlignmentUncertain, match="지원하지 않는 정렬 백엔드"):
        alignment.configured_alignment_backend(None)


# --------------------------------------------------------------------------- 2. Offline loader
def test_load_alignment_qwen3_offline_dtype_and_cuda_fallback(tmp_path, monkeypatch):
    _install_fake_torch(monkeypatch, cuda_available=True)
    model_dir = _make_model_dir(
        tmp_path,
        config={"model_type": "qwen3_forced_aligner", "timestamp_token_id": 151705},
        index_only=True,
    )
    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("UPSIST_ALIGNMENT_BACKEND", "auto")
    monkeypatch.setenv("UPSIST_ALIGNMENT_DEVICE", "auto")

    proc_calls = []
    model_calls = []

    class FakeModel:
        def __init__(self, dtype_used):
            self.dtype_used = dtype_used
            self.device_used = None
            self.eval_called = False

        def to(self, dev):
            if dev == "cuda":
                raise RuntimeError("cuda oom")
            self.device_used = dev
            return self

        def eval(self):
            self.eval_called = True
            return self

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(path, **kwargs):
            proc_calls.append((path, kwargs))
            return SimpleNamespace(name="qwen_proc")

    class FakeAutoTokenCls:
        @staticmethod
        def from_pretrained(path, **kwargs):
            model_calls.append((path, dict(kwargs)))
            if "dtype" in kwargs:
                raise TypeError("unexpected keyword argument 'dtype'")
            return FakeModel(kwargs["torch_dtype"])

    class FakeWav2Vec2:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise AssertionError("Wav2Vec2ForCTC must not be called for Qwen3")

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor = FakeAutoProcessor
    fake_tf.AutoModelForTokenClassification = FakeAutoTokenCls
    fake_tf.Wav2Vec2ForCTC = FakeWav2Vec2
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    key, proc, model = alignment.load_alignment()
    assert key == (model_dir.resolve(), REV_HEX, "auto", "qwen3_forced_aligner")
    assert proc.name == "qwen_proc"
    assert model.device_used == "cpu"
    assert model.dtype_used == "fp32"
    assert model.eval_called is True
    assert proc_calls[0][1] == {"local_files_only": True, "trust_remote_code": False}
    # First attempt (fp16) hit dtype->torch_dtype fallback then CUDA RuntimeError -> CPU fp32 fallback.
    assert any("dtype" in c[1] for c in model_calls)
    assert any("torch_dtype" in c[1] for c in model_calls)
    for _p, kw in model_calls:
        assert kw["local_files_only"] is True
        assert kw["use_safetensors"] is True
        assert kw["trust_remote_code"] is False


def test_load_alignment_wav2vec2_rollback_and_pinning_errors(tmp_path, monkeypatch):
    _install_fake_torch(monkeypatch, cuda_available=False)
    model_dir = _make_model_dir(tmp_path, config={"model_type": "wav2vec2"})
    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("UPSIST_ALIGNMENT_BACKEND", "wav2vec2_ctc")

    wav2vec_called = []

    class FakeWavModel:
        def to(self, dev):
            return self

        def eval(self):
            return self

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor = SimpleNamespace(from_pretrained=lambda p, **kw: SimpleNamespace(kind="ctc"))
    fake_tf.Wav2Vec2ForCTC = SimpleNamespace(
        from_pretrained=lambda p, **kw: (wav2vec_called.append(kw), FakeWavModel())[1]
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    key, proc, _model = alignment.load_alignment()
    assert key[3] == "wav2vec2_ctc"
    assert proc.kind == "ctc"
    assert len(wav2vec_called) == 1

    # Bad 40-hex revision must fail with AlignmentUncertain.
    bad_dir = _make_model_dir(tmp_path / "bad_rev", revision="not-40-hex")
    monkeypatch.setenv("UPSIST_ALIGNMENT_MODEL_PATH", str(bad_dir))
    with pytest.raises(alignment.AlignmentUncertain, match="고정 리비전"):
        alignment.load_alignment()


# --------------------------------------------------------------------------- 3. Punctuation + subtokens
def test_qwen3_punctuation_and_multi_subtoken_merge(tmp_path, monkeypatch):
    transcript = "안녕하세요, 테스트 문장입니다. 괜찮아요?"
    decoded = [
        {"text": "안녕", "start_time": 0.10, "end_time": 0.28},
        {"text": "하세요", "start_time": 0.28, "end_time": 0.50},
        {"text": "테스트", "start_time": 0.60, "end_time": 0.90},
        {"text": "문장", "start_time": 1.00, "end_time": 1.18},
        {"text": "입니다", "start_time": 1.18, "end_time": 1.40},
        {"text": "괜찮", "start_time": 1.50, "end_time": 1.68},
        {"text": "아요", "start_time": 1.68, "end_time": 1.88},
    ]
    recorded_tensors = {}
    _install_qwen_runtime(monkeypatch, tmp_path, decoded, recorded_tensors=recorded_tensors)

    y = _speech_wave(duration=2.0)
    res = alignment.align_local(y, transcript, reference_transcript="안녕하세요 테스트 문장입니다 괜찮아요")
    assert res.status == "candidate"
    assert res.method == alignment.QWEN_ALIGNER_METHOD
    assert res.model_revision == f"{alignment.QWEN_ALIGNER_MODEL_ID}@{REV_HEX}"
    assert [w.text for w in res.words] == transcript.split()
    assert all(w.status == "aligned" and w.confidence >= 0.75 for w in res.words)
    assert res.words[0].start == pytest.approx(0.10) and res.words[0].end == pytest.approx(0.50)
    assert res.words[3].start == pytest.approx(1.50) and res.words[3].end == pytest.approx(1.88)
    # Integer input_ids must NEVER be cast to float16; floating features receive model dtype.
    assert recorded_tensors["input_ids"].moved_to == [("cuda:0", None)]
    assert recorded_tensors["features"].moved_to == [("cuda:0", "fp16")]


# --------------------------------------------------------------------------- 4. Safety guards
def test_qwen3_global_silence_blocked(tmp_path, monkeypatch):
    decoded = [{"text": "테스트", "start_time": 0.1, "end_time": 0.4}, {"text": "문장", "start_time": 0.5, "end_time": 0.8}]
    _install_qwen_runtime(monkeypatch, tmp_path, decoded)

    y_silent = np.zeros(32000, dtype=np.float32)
    res = alignment.align_local(y_silent, "테스트 문장", reference_transcript="테스트 문장")
    assert res.status == "uncertain"
    assert res.error_code == "alignment_uncertain"
    assert res.words == []
    assert res.diagnostic_words is not None
    assert {d.diagnostic_code for d in res.diagnostic_words} == {"align_silent_audio"}


def test_qwen3_zero_length_short_silent_span_and_punctuation_only(tmp_path, monkeypatch):
    # 5 words: w0 ok, w1 zero-length (invalid), w2 <20ms (short), w3 silent audio span, w4 ok
    transcript = "하나 둘 셋 넷 다섯"
    decoded = [
        {"text": "하나", "start_time": 0.10, "end_time": 0.35},
        {"text": "둘", "start_time": 0.40, "end_time": 0.40},       # zero length
        {"text": "셋", "start_time": 0.50, "end_time": 0.515},      # 15ms < 20ms
        {"text": "넷", "start_time": 0.80, "end_time": 1.10},       # silent audio span
        {"text": "다섯", "start_time": 1.40, "end_time": 1.80},     # ok
    ]
    _install_qwen_runtime(monkeypatch, tmp_path, decoded)
    # Speech active in [0.05..0.55] and [1.35..1.85], completely silent around [0.75..1.15].
    y = _speech_wave(duration=2.0, active_spans=[(0.05, 0.55), (1.35, 1.85)])
    res = alignment.align_local(y, transcript, reference_transcript=transcript)
    assert res.status == "partial"
    assert [w.status for w in res.words] == ["aligned", "uncertain", "uncertain", "uncertain", "aligned"]
    assert [w.diagnostic_code for w in res.words] == [
        "qwen3_aligned_ok",
        "align_invalid_span",
        "align_short_span",
        "align_silent_span",
        "qwen3_aligned_ok",
    ]

    # Standalone punctuation token becomes align_punctuation_only while neighbors align.
    decoded_punct = [
        {"text": "안녕하세요", "start_time": 0.10, "end_time": 0.60},
        {"text": "반갑습니다", "start_time": 1.00, "end_time": 1.60},
    ]
    _install_qwen_runtime(monkeypatch, tmp_path / "punct", decoded_punct)
    y2 = _speech_wave(duration=2.0)
    res_punct = alignment.align_local(y2, "안녕하세요 ... 반갑습니다", reference_transcript="안녕하세요 반갑습니다")
    assert res_punct.status == "partial"
    assert [w.status for w in res_punct.words] == ["aligned", "uncertain", "aligned"]
    assert res_punct.words[1].diagnostic_code == "align_punctuation_only"


def test_qwen3_continuous_speech_passes_and_silent_span_rejected(tmp_path, monkeypatch):
    transcript = "하나 둘 셋"
    decoded = [
        {"text": "하나", "start_time": 0.10, "end_time": 0.55},
        {"text": "둘", "start_time": 0.65, "end_time": 1.10},
        {"text": "셋", "start_time": 1.40, "end_time": 1.85},
    ]
    _install_qwen_runtime(monkeypatch, tmp_path, decoded)

    # Continuous full-duration speech (p10 ~= p90) must not be falsely rejected by energy_floor.
    y_cont = _speech_wave(duration=2.0, active_spans=[(0.0, 2.0)])
    res_cont = alignment.align_local(y_cont, transcript, reference_transcript=transcript)
    assert res_cont.status == "candidate"
    assert [w.status for w in res_cont.words] == ["aligned", "aligned", "aligned"]
    assert [w.diagnostic_code for w in res_cont.words] == [
        "qwen3_aligned_ok",
        "qwen3_aligned_ok",
        "qwen3_aligned_ok",
    ]

    # Front-voiced / back-silent audio must still reject the silent trailing word.
    y_half = _speech_wave(duration=2.0, active_spans=[(0.05, 1.15)])
    res_half = alignment.align_local(y_half, transcript, reference_transcript=transcript)
    assert res_half.status == "partial"
    assert [w.status for w in res_half.words] == ["aligned", "aligned", "uncertain"]
    assert [w.diagnostic_code for w in res_half.words] == [
        "qwen3_aligned_ok",
        "qwen3_aligned_ok",
        "align_silent_span",
    ]
    assert res_half.words[2].start is None and res_half.words[2].end is None


def test_qwen3_rejects_inverted_overlapping_and_out_of_range_without_interpolation(tmp_path, monkeypatch):
    transcript = "하나 둘 셋 넷 다섯"
    decoded = [
        {"text": "하나", "start_time": 0.10, "end_time": 0.50},     # ok
        {"text": "둘", "start_time": 0.70, "end_time": 0.60},       # inverted
        {"text": "셋", "start_time": 0.30, "end_time": 0.80},       # overlapping w0
        {"text": "넷", "start_time": 1.00, "end_time": 2.60},       # exceeds duration+0.25 (2.25)
        {"text": "다섯", "start_time": 1.30, "end_time": 1.70},     # ok
    ]
    _install_qwen_runtime(monkeypatch, tmp_path, decoded)
    y = _speech_wave(duration=2.0)
    res = alignment.align_local(y, transcript, reference_transcript=transcript)
    assert res.status == "partial"
    assert [w.status for w in res.words] == ["aligned", "uncertain", "uncertain", "uncertain", "aligned"]
    assert [w.diagnostic_code for w in res.words[1:4]] == [
        "align_invalid_span",
        "align_invalid_span",
        "align_invalid_span",
    ]
    assert all(w.start is None and w.end is None for w in res.words[1:4])


# --------------------------------------------------------------------------- 5. ASR mismatch gate
@pytest.mark.parametrize(
    ("ref_text", "expect_zero_sim"),
    [
        ("오늘 날씨는 매우 맑고 화창합니다", False),
        ("", True),
    ],
)
def test_qwen3_asr_mismatch_and_empty_reference_blocked(tmp_path, monkeypatch, ref_text, expect_zero_sim):
    decoded = [
        {"text": "안녕하세요", "start_time": 0.1, "end_time": 0.5},
        {"text": "테스트", "start_time": 0.6, "end_time": 0.9},
        {"text": "문장입니다", "start_time": 1.0, "end_time": 1.5},
    ]
    _install_qwen_runtime(monkeypatch, tmp_path, decoded)
    y = _speech_wave(duration=2.0)
    res = alignment.align_local(y, "안녕하세요 테스트 문장입니다", reference_transcript=ref_text)
    assert res.status == "uncertain"
    assert res.error_code == "alignment_uncertain"
    assert res.words == []
    assert res.diagnostic_words is not None
    assert {d.diagnostic_code for d in res.diagnostic_words} == {"align_transcript_mismatch"}
    if expect_zero_sim:
        assert res.global_similarity == 0.0
    else:
        assert res.global_similarity is not None and res.global_similarity < 0.55


# --------------------------------------------------------------------------- 6. Cache & model_server
def test_speech_worker_recent_transcript_lru_cache_and_unload(tmp_path, monkeypatch):
    asr_dir = tmp_path / "asr"
    asr_dir.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (asr_dir / name).write_text("x", encoding="utf-8")
    monkeypatch.setenv("UPSIST_ASR_BACKEND", "faster_whisper")
    monkeypatch.setenv("UPSIST_ASR_MODEL_PATH", str(asr_dir))

    counter = {"n": 0}

    def fake_fw(path, y_asr):
        counter["n"] += 1
        return f"테스트 문장 {counter['n']}"

    monkeypatch.setattr(speech_worker, "_extract_speech_for_asr", lambda y: (y, {}))
    monkeypatch.setattr(speech_worker, "_transcribe_faster_whisper", fake_fw)

    assert speech_worker.lookup_recent_transcript("not-valid-base64!!!") is None

    clips = []
    for i in range(9):
        y = _speech_wave(duration=1.2)
        y[0] = np.float32(0.01 * (i + 1))
        b64 = _wav_base64_from_array(y)
        clips.append(b64)
        out = speech_worker.transcribe(b64)
        assert out["text"] == f"테스트 문장 {i + 1}"
        # Touch clip 0 right before inserting clip 8 so clip 1 (not clip 0) is LRU-evicted.
        if i == 7:
            assert speech_worker.lookup_recent_transcript(clips[0]) == "테스트 문장 1"

    assert speech_worker.lookup_recent_transcript(clips[0]) == "테스트 문장 1"
    assert speech_worker.lookup_recent_transcript(clips[1]) is None
    assert speech_worker.lookup_recent_transcript(clips[8]) == "테스트 문장 9"

    speech_worker.unload_asr()
    assert speech_worker.lookup_recent_transcript(clips[0]) is None
    assert speech_worker.lookup_recent_transcript(clips[8]) is None


def test_model_server_align_recording_cache_hit_miss_lock_order_and_errors(tmp_path, monkeypatch):
    asr_dir = tmp_path / "asr"
    asr_dir.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (asr_dir / name).write_text("x", encoding="utf-8")
    monkeypatch.setenv("UPSIST_ASR_BACKEND", "faster_whisper")
    monkeypatch.setenv("UPSIST_ASR_MODEL_PATH", str(asr_dir))

    decoded = [
        {"text": "안녕하세요", "start_time": 0.1, "end_time": 0.6},
        {"text": "반갑습니다", "start_time": 0.8, "end_time": 1.4},
    ]
    _install_qwen_runtime(monkeypatch, tmp_path, decoded)

    y = _speech_wave(duration=2.0)
    b64 = _wav_base64_from_array(y)
    payload = SimpleNamespace(wav_base64=b64, transcript="안녕하세요 반갑습니다")

    # (a) Cache HIT -> transcribe called 0 times.
    sha = speech_worker._audio_sha256_from_base64(b64)
    speech_worker._remember_recent_transcript(sha, "안녕하세요 반갑습니다")
    transcribe_calls = []

    def fail_if_called(_b64):
        transcribe_calls.append("called")
        return {"text": "should not run"}

    monkeypatch.setattr(model_server, "transcribe", fail_if_called)
    res_hit = model_server._align_recording(payload)
    assert transcribe_calls == []
    assert res_hit.status == "candidate"

    # (b) Cache MISS -> transcribe called BEFORE _alignment_lock is acquired.
    speech_worker.unload_asr()
    lock_state_during_transcribe = []

    def fake_transcribe(_b64):
        lock_state_during_transcribe.append(model_server._alignment_lock.locked())
        return {"text": "안녕하세요 반갑습니다"}

    monkeypatch.setattr(model_server, "transcribe", fake_transcribe)
    res_miss = model_server._align_recording(payload)
    assert lock_state_during_transcribe == [False]
    assert not model_server._alignment_lock.locked()
    assert res_miss.status == "candidate"

    # (c) SpeechInputError on cache miss -> reference_transcript="" -> uncertain safely.
    speech_worker.unload_asr()

    def raise_speech_err(_b64):
        raise speech_worker.SpeechInputError("받아쓴 말이 너무 짧아요.")

    monkeypatch.setattr(model_server, "transcribe", raise_speech_err)
    res_err = model_server._align_recording(payload)
    assert res_err.status == "uncertain"
    assert res_err.words == []
    assert res_err.diagnostic_words is not None
    assert {d.diagnostic_code for d in res_err.diagnostic_words} == {"align_transcript_mismatch"}

    # (d) ModelBusyError propagates unchanged.
    speech_worker.unload_asr()

    def raise_busy(_b64):
        raise ModelBusyError("모델 처리 중입니다.")

    monkeypatch.setattr(model_server, "transcribe", raise_busy)
    with pytest.raises(ModelBusyError):
        model_server._align_recording(payload)


# --------------------------------------------------------------------------- 7. Privacy
def test_qwen3_execution_error_leaks_no_transcript_path_or_token(tmp_path, monkeypatch, caplog):
    secret_transcript = "비밀발화문장 개인식별어절"
    secret_token = "SECRET_TOKEN_999888777"
    secret_path = "/private/drive/secret_user_dir/model.safetensors"
    _install_qwen_runtime(
        monkeypatch,
        tmp_path,
        decoded_items=[],
        infer_error=RuntimeError(f"boom {secret_transcript} {secret_path} {secret_token}"),
    )

    y = _speech_wave(duration=2.0)
    with caplog.at_level(logging.DEBUG, logger="uvicorn.error"):
        res = alignment.align_local(y, secret_transcript, reference_transcript=secret_transcript)

    assert res.status == "failed"
    assert res.error_code == "model_execution_error"
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    for blob in (res.reason, combined_logs):
        assert secret_transcript not in blob
        assert "비밀발화문장" not in blob
        assert secret_token not in blob
        assert secret_path not in blob
        assert "secret_user_dir" not in blob
    dumped = res.model_dump_json()
    assert secret_token not in dumped
    assert secret_path not in dumped
    assert "secret_user_dir" not in dumped
    assert "boom" not in dumped


# --------------------------------------------------------------------------- 8. Fail-Closed without ASR reference
def test_qwen3_missing_asr_reference_fails_closed(tmp_path, monkeypatch):
    decoded = [
        {"text": "안녕하세요", "start_time": 0.10, "end_time": 0.60},
        {"text": "반갑습니다", "start_time": 0.80, "end_time": 1.40},
    ]
    _install_qwen_runtime(monkeypatch, tmp_path, decoded)
    y = _speech_wave(duration=2.0)

    # (a) Direct align_local call without reference_transcript must Fail-Closed.
    res_direct = alignment.align_local(y, "안녕하세요 반갑습니다")
    assert res_direct.status == "uncertain"
    assert res_direct.error_code == "alignment_uncertain"
    assert res_direct.words == []
    assert res_direct.diagnostic_words is not None
    assert {d.diagnostic_code for d in res_direct.diagnostic_words} == {"align_asr_reference_missing"}

    # (b) model_server._align_recording with ASR unconfigured must also Fail-Closed without calling transcribe.
    monkeypatch.delenv("UPSIST_ASR_MODEL_PATH", raising=False)
    transcribe_calls = []

    def fail_if_called(_b64):
        transcribe_calls.append("called")
        return {"text": "should not run"}

    monkeypatch.setattr(model_server, "transcribe", fail_if_called)
    payload = SimpleNamespace(wav_base64=_wav_base64_from_array(y), transcript="안녕하세요 반갑습니다")
    res_server = model_server._align_recording(payload)
    assert transcribe_calls == []
    assert res_server.status == "uncertain"
    assert res_server.error_code == "alignment_uncertain"
    assert res_server.words == []
    assert res_server.diagnostic_words is not None
    assert {d.diagnostic_code for d in res_server.diagnostic_words} == {"align_asr_reference_missing"}


# --------------------------------------------------------------------------- 9. Drive staging symlink & path safety
def _load_drive_staging_helpers() -> dict[str, object]:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "model_cells" / "02_install_from_drive.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    wanted = {"_ensure_safe_local_dir", "_copy_alignment_file_staged", "_stage_qwen3_aligner"}
    fn_nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in fn_nodes} == wanted

    namespace: dict[str, object] = {
        "os": os,
        "Path": Path,
        "re": re,
        "shutil": shutil,
        "stat": stat,
        "tempfile": tempfile,
    }
    module_ast = ast.Module(body=fn_nodes, type_ignores=[])
    exec(compile(module_ast, str(script_path), "exec"), namespace)
    return namespace


def test_drive_staging_rejects_symlinks_and_root_escape(tmp_path, monkeypatch):
    local_base = tmp_path / "local_qwen3"
    helpers = _load_drive_staging_helpers()
    ensure_safe_local_dir = helpers["_ensure_safe_local_dir"]
    copy_staged = helpers["_copy_alignment_file_staged"]
    stage_qwen3 = helpers["_stage_qwen3_aligner"]

    allowed_root = tmp_path / "drive_model"
    dest_dir = tmp_path / "dest"
    allowed_root.mkdir()
    dest_dir.mkdir()

    valid_src = allowed_root / "config.json"
    valid_src.write_text('{"model_type":"qwen3_forced_aligner"}', encoding="utf-8")
    valid_dst = dest_dir / "config.json"

    # (a) Regular file inside allowed_root and allowed_dest_root copies atomically without leaving .part files.
    copy_staged(valid_src, valid_dst, allowed_root=allowed_root, allowed_dest_root=dest_dir)
    assert valid_dst.read_bytes() == valid_src.read_bytes()
    assert list(dest_dir.glob("*.part")) == []

    # (b) Source file outside allowed_root is rejected.
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside-secret")
    escape_dst = dest_dir / "outside.safetensors"
    with pytest.raises(ValueError, match="모델 디렉터리 밖"):
        copy_staged(outside, escape_dst, allowed_root=allowed_root, allowed_dest_root=dest_dir)
    assert not escape_dst.exists()

    # (c) Destination parent outside allowed_dest_root is rejected.
    outside_dest_dir = tmp_path / "outside_dest"
    outside_dest_dir.mkdir()
    with pytest.raises(ValueError, match="허용된 스테이징 경계"):
        copy_staged(valid_src, outside_dest_dir / "config.json", allowed_root=allowed_root, allowed_dest_root=dest_dir)
    assert not (outside_dest_dir / "config.json").exists()

    # (d) Source symlink is rejected.
    orig_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == valid_src or orig_is_symlink(self))
    with pytest.raises(ValueError, match="허용되지 않는 모델 파일 형식"):
        copy_staged(valid_src, dest_dir / "from_symlink.json", allowed_root=allowed_root, allowed_dest_root=dest_dir)
    assert not (dest_dir / "from_symlink.json").exists()

    # (e) Destination parent symlink is rejected.
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == dest_dir or orig_is_symlink(self))
    with pytest.raises(ValueError, match="대상 디렉터리가 유효하지 않거나 심볼릭 링크"):
        copy_staged(valid_src, dest_dir / "in_symlink_parent.json", allowed_root=allowed_root)
    assert not (dest_dir / "in_symlink_parent.json").exists()

    # (f) Destination file symlink is rejected.
    dst_link = dest_dir / "dst_link.json"
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == dst_link or orig_is_symlink(self))
    with pytest.raises(ValueError, match="심볼릭 링크"):
        copy_staged(valid_src, dst_link, allowed_root=allowed_root, allowed_dest_root=dest_dir)
    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)

    # (g) Prepare Drive model folder and verify local staging base/revision directory symlink rejection.
    drive_root = tmp_path / "drive_root"
    qwen_drive = drive_root / "MyDrive" / "UPsist" / "models" / "Qwen3-ForcedAligner-0.6B-hf"
    qwen_drive.mkdir(parents=True)
    (qwen_drive / "upsist-model-revision.txt").write_text(REV_HEX + "\n", encoding="utf-8")
    (qwen_drive / "config.json").write_text('{"model_type":"qwen3_forced_aligner"}', encoding="utf-8")
    (qwen_drive / "model.safetensors").write_bytes(b"fake-weights")

    symlink_base = tmp_path / "symlink_local_base"
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == symlink_base or orig_is_symlink(self))
    with pytest.raises(ValueError, match="로컬 스테이징 디렉터리가 심볼릭 링크"):
        ensure_safe_local_dir(symlink_base, REV_HEX)
    with pytest.raises(ValueError, match="로컬 스테이징 디렉터리가 심볼릭 링크"):
        stage_qwen3(drive_root, local_base=symlink_base)
    assert not symlink_base.exists()

    rev_link_base = tmp_path / "rev_link_base"
    rev_link_dir = rev_link_base / REV_HEX
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == rev_link_dir or orig_is_symlink(self))
    with pytest.raises(ValueError, match="로컬 스테이징 리비전 디렉터리가 심볼릭 링크"):
        ensure_safe_local_dir(rev_link_base, REV_HEX)
    with pytest.raises(ValueError, match="로컬 스테이징 리비전 디렉터리가 심볼릭 링크"):
        stage_qwen3(drive_root, local_base=rev_link_base)
    assert not rev_link_dir.exists()
    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)

    # (h) _stage_qwen3_aligner rejects symlink entries and stages clean regular files under local_base.
    extra_entry = qwen_drive / "extra.json"
    extra_entry.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == extra_entry or orig_is_symlink(self))
    with pytest.raises(ValueError, match="허용되지 않는 모델 파일 형식"):
        stage_qwen3(drive_root, local_base=local_base)
    assert not (local_base / REV_HEX / "extra.json").exists()

    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)
    extra_entry.unlink()

    real_link = qwen_drive / "real_symlink.json"
    try:
        os.symlink(outside, real_link)
    except (OSError, NotImplementedError):
        real_link = None
    if real_link is not None:
        with pytest.raises(ValueError, match="허용되지 않는 모델 파일 형식"):
            stage_qwen3(drive_root, local_base=local_base)
        real_link.unlink()

    staged_dir = stage_qwen3(drive_root, local_base=local_base)
    assert staged_dir == local_base / REV_HEX
    assert (staged_dir / "config.json").is_file()
    assert (staged_dir / "model.safetensors").read_bytes() == b"fake-weights"
    assert list(staged_dir.glob("*.part")) == []
