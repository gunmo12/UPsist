from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import pytest

from app import local_llm
from app.schemas import AnalyzeRequest, RewriteRequest


@pytest.mark.parametrize("content", ['{"corrected":"문장","reason":"이유"}',
                                    '```json\n{"corrected":"문장","reason":"이유"}\n```'])
def test_parses_json_and_fenced_json(content):
    assert local_llm.parse_model_json(content)["corrected"] == "문장"


@pytest.mark.parametrize("content", ["설명만 있는 응답", "[]", '"문장"', "{broken}"])
def test_rejects_invalid_model_output(content):
    with pytest.raises(local_llm.ModelError):
        local_llm.parse_model_json(content)


def test_busy_generation_is_rejected_without_queueing():
    local_llm._generation_lock.acquire()
    try:
        with pytest.raises(local_llm.ModelBusyError):
            local_llm._generate("prompt", {}, 10)
    finally:
        local_llm._generation_lock.release()


def test_unready_model_releases_lock(monkeypatch):
    monkeypatch.setattr(local_llm, "_model", None)
    monkeypatch.setattr(local_llm, "_tokenizer", None)
    with pytest.raises(local_llm.ModelError, match="준비"):
        local_llm._generate("prompt", {}, 10)
    assert local_llm._generation_lock.acquire(blocking=False)
    local_llm._generation_lock.release()


def configure_fake_gpu(monkeypatch, *, input_length=4, output=None):
    calls = {}

    class Inputs(dict):
        def to(self, device):
            calls["device"] = device
            return self

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(self, messages, **kwargs):
            calls["messages"] = messages
            calls["template"] = kwargs
            return Inputs(input_ids=SimpleNamespace(shape=(1, input_length)))

        def decode(self, tokens, **kwargs):
            calls["decoded_tokens"] = tokens
            return output or '{"corrected":"정중한 문장","reason":"표현을 완화했습니다."}'

    class Model:
        def generate(self, **kwargs):
            calls["generation"] = kwargs
            return [[0] * input_length + [10, 11]]

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setattr(local_llm, "_tokenizer", Tokenizer())
    monkeypatch.setattr(local_llm, "_model", Model())
    return calls


def test_generation_disables_thinking_and_decodes_only_answer(monkeypatch):
    calls = configure_fake_gpu(monkeypatch)
    result = local_llm._generate("system", {"message": "안녕하세요"}, 384)
    assert result["corrected"] == "정중한 문장"
    assert calls["template"]["enable_thinking"] is False
    assert calls["generation"]["do_sample"] is False
    assert calls["generation"]["max_new_tokens"] == 384
    assert calls["generation"]["pad_token_id"] == 0
    assert calls["decoded_tokens"] == [10, 11]
    assert json.loads(calls["messages"][1]["content"])["message"] == "안녕하세요"


def test_generation_rejects_overlong_context_before_gpu_work(monkeypatch):
    calls = configure_fake_gpu(monkeypatch, input_length=3073)
    with pytest.raises(local_llm.ModelError, match="문맥"):
        local_llm._generate("system", {}, 384)
    assert "generation" not in calls


def test_load_once_uses_t4_compatible_quantization(monkeypatch):
    calls = []

    class Model:
        def eval(self):
            calls.append("eval")

    def load_model(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return Model()

    fake_torch = SimpleNamespace(float16="fp16", cuda=SimpleNamespace(
        is_available=lambda: True, get_device_name=lambda _: "T4",
        memory_allocated=lambda: 1, empty_cache=lambda: None,
    ))
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()),
        BitsAndBytesConfig=lambda **kwargs: kwargs,
        Qwen3_5ForConditionalGeneration=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(local_llm, "_model", None)
    monkeypatch.setattr(local_llm, "_tokenizer", None)
    local_llm.initialize_model()
    local_llm.initialize_model()
    assert len(calls) == 2  # One load and one eval, not two model loads.
    kwargs = calls[0][1]
    assert kwargs["quantization_config"]["load_in_4bit"] is True
    assert kwargs["quantization_config"]["bnb_4bit_compute_dtype"] == "fp16"
    assert kwargs["device_map"] == {"": 0}
    assert kwargs["trust_remote_code"] is False


def test_schema_validation_wraps_invalid_suggestions(monkeypatch):
    configure_fake_gpu(monkeypatch, output='{"recipients":["교수님"]}')
    import asyncio
    with pytest.raises(local_llm.ModelError, match="선택지"):
        asyncio.run(local_llm.analyze_context(AnalyzeRequest(message="하루만 미뤄주세요")))


def test_missing_gpu_is_reported_before_download(monkeypatch):
    monkeypatch.setattr(local_llm, "_model", None)
    monkeypatch.setattr(local_llm, "_tokenizer", None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=None, BitsAndBytesConfig=None, Qwen3_5ForConditionalGeneration=None,
    ))
    with pytest.raises(local_llm.ModelError, match="T4"):
        local_llm.initialize_model()


def test_rewrite_returns_existing_app_contract(monkeypatch):
    configure_fake_gpu(monkeypatch)
    import asyncio
    response = asyncio.run(local_llm.rewrite_text(RewriteRequest(
        message="하루만 미뤄주세요", recipient="교수님", purpose="부탁", tone="정중하게",
    )))
    assert response.corrected == "정중한 문장"
    assert response.reason
