import importlib.util
from pathlib import Path
import sys


def _load_benchmark_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_asr.py"
    spec = importlib.util.spec_from_file_location("benchmark_asr", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cer_normalization_handles_spacing_and_punctuation():
    bm = _load_benchmark_module()
    strict = bm.compute_cer("안녕하세요, AI 개발자입니다!", "안녕하세요 AI 개발자입니다", remove_spaces=False)
    nospace = bm.compute_cer("오늘   미팅 있어요?", "오늘미팅 있어요.", remove_spaces=True)
    assert strict["edits"] == 0
    assert strict["cer"] == 0.0
    assert nospace["edits"] == 0
    assert nospace["cer"] == 0.0

    err = bm.compute_cer("내일 3시에 만나요", "내일 4시에 만나요", remove_spaces=True)
    assert err["edits"] == 1
    assert err["ref_len"] == 8


def test_key_term_hints_and_boundary_drop_metrics():
    bm = _load_benchmark_module()
    kt = bm.evaluate_key_terms(["UPsist", "PPT", "10월"], "오늘 UPsist PPT 10월 일정", "오늘 업시스트 PPT 10월 일정")
    assert kt["checked"] == 3
    assert kt["missed"] == ["UPsist"]

    inserted = bm.detect_false_hint_insertions("UPsist AI PPT", "내일 점심 같이 먹어요", "내일 AI 점심 같이 먹어요")
    assert inserted == ["AI"]

    drop_start, drop_end = bm.detect_boundary_drops("교수님 내일 뵙겠습니다", "내일 뵙겠")
    assert drop_start is True
    assert drop_end is True


def test_score_preset_results_separates_no_speech_and_calculates_aggregates():
    bm = _load_benchmark_module()
    records = [
        {
            "id": "s1",
            "category": "daily_korean",
            "reference": "교수님 하루만 미뤄주세요",
            "key_terms": ["교수님"],
            "hypothesis": "교수님 하루만 미뤄주세요",
            "error": None,
            "latency_ms": 120.0,
            "is_warmup": True,
        },
        {
            "id": "s2",
            "category": "english_mixed",
            "reference": "오늘 AI 미팅",
            "key_terms": ["AI"],
            "hypothesis": "오늘 에이아이 미팅",
            "error": None,
            "latency_ms": 80.0,
            "is_warmup": False,
        },
        {
            "id": "ns1",
            "category": "no_speech",
            "reference": "",
            "key_terms": [],
            "hypothesis": "",
            "error": "말소리가 너무 작거나 없어요.",
            "latency_ms": 40.0,
            "is_warmup": False,
        },
        {
            "id": "ns2",
            "category": "no_speech",
            "reference": "",
            "key_terms": [],
            "hypothesis": "시청해 주셔서 감사합니다",
            "error": None,
            "latency_ms": 90.0,
            "is_warmup": False,
        },
    ]
    summary = bm.score_preset_results(
        "faster_turbo_int8_fp16",
        records,
        model_load_seconds=1.5,
        gpu_baseline_mb=1200,
        gpu_peak_mb=2400,
    )
    assert summary["speech_clip_count"] == 2
    assert summary["no_speech_clip_count"] == 2
    assert summary["no_speech_hallucinations"] == 1
    assert summary["no_speech_hallucination_rate"] == 0.5
    assert summary["key_term_checked"] == 2
    assert summary["key_term_missed"] == 1
    assert summary["latency_mean_ms"] == 70.0  # excludes warmup s1
    assert summary["gpu_delta_mb"] == 1200
    assert "torch" not in sys.modules
