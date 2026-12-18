import asyncio

import pytest
from pydantic import ValidationError

from app import local_llm
from app.schemas import AnalyzeRequest, AnalyzeResponse, RewriteRequest


def choices():
    return {
        "recipients": ["교수님", "친구", "처음 보는 사람"],
        "purposes": ["기한 연장 부탁", "일정 조율", "상황 설명"],
        "tones": ["정중하게", "부드럽게", "간단하게"],
    }


@pytest.mark.parametrize("field", ["recipients", "purposes", "tones"])
@pytest.mark.parametrize("bad", ["陌生인", "친구友", "ともだち", "stranger", "친구\u200b", "후보1", "HR", "ABCDEFGHI 사람"])
def test_rejects_malformed_generated_labels(field, bad):
    result = choices()
    result[field][0] = bad
    with pytest.raises(ValidationError):
        AnalyzeResponse.model_validate(result)


def test_normalizes_spacing_and_allows_korean_with_short_acronyms():
    result = choices()
    result["recipients"] = [" HR   담당자 ", "IT 담당자", "ＡＩ 연구원"]
    assert AnalyzeResponse.model_validate(result).recipients == ["HR 담당자", "IT 담당자", "AI 연구원"]
    result["recipients"][1] = "HR 담당자"
    with pytest.raises(ValidationError):
        AnalyzeResponse.model_validate(result)


def test_user_entered_names_are_not_restricted_to_generated_label_language():
    request = RewriteRequest(message="안녕하세요", recipient="李 선생님", purpose="인사", tone="정중하게")
    assert request.recipient == "李 선생님"


def test_bad_recommendations_are_regenerated_once(monkeypatch):
    calls = []

    def generate(prompt, payload, tokens, seconds):
        calls.append((prompt, payload, tokens, seconds))
        result = choices()
        if len(calls) == 1:
            result["recipients"][2] = "陌生인"
        return result

    monkeypatch.setattr(local_llm, "_generate", generate)
    request = AnalyzeRequest(message="하루만 미뤄주세요")
    result = asyncio.run(local_llm.analyze_context(request))
    assert result.recipients[2] == "처음 보는 사람"
    assert [call[3] for call in calls] == [35, 25]
    assert calls[0][0] != calls[1][0]
    assert all(call[1] == request.model_dump() for call in calls)


def test_persistent_invalid_labels_fail_after_two_attempts(monkeypatch):
    calls = []

    def generate(*args):
        calls.append(args)
        result = choices()
        result["recipients"][0] = "陌生인"
        return result

    monkeypatch.setattr(local_llm, "_generate", generate)
    with pytest.raises(local_llm.ModelError, match="선택지"):
        asyncio.run(local_llm.analyze_context(AnalyzeRequest(message="안녕하세요")))
    assert len(calls) == 2


def test_busy_worker_is_not_retried(monkeypatch):
    calls = []

    def generate(*args):
        calls.append(args)
        raise local_llm.ModelBusyError("busy")

    monkeypatch.setattr(local_llm, "_generate", generate)
    with pytest.raises(local_llm.ModelBusyError):
        asyncio.run(local_llm.analyze_context(AnalyzeRequest(message="안녕하세요")))
    assert len(calls) == 1
