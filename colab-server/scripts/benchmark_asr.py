"""Local benchmark and A/B comparison tool for UPsist ASR backends.

Compares `transformers` (whisper-small) vs `faster_whisper` (large-v3-turbo),
Silero VAD on/off, and minimal hints on/off against 20-30+ real local WAV clips.

CER normalization rules:
1. Unicode NFC normalization + ASCII lowercase.
2. Strip sentence punctuation (`.,?!~·…"'()[]{}`).
3. `cer_strict`: collapse internal whitespace to single spaces, compare char Levenshtein.
4. `cer_no_space`: remove all whitespace before char Levenshtein (isolates Korean
   spacing variance from actual syllable/character recognition errors).
5. Clips with category == "no_speech" (empty reference) are excluded from CER and
   evaluated separately for unspoken hallucination rate.
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

COLAB_SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(COLAB_SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(COLAB_SERVER_ROOT))

from app import speech_worker  # noqa: E402
from app.audio_pipeline import normalize_audio  # noqa: E402

CATEGORIES = (
    "daily_korean",
    "proper_nouns",
    "english_mixed",
    "numbers_dates_time",
    "quiet_voice",
    "silence_noise",
    "stutter_filler",
    "no_speech",
)

_PUNCTUATION_RE = re.compile(r"[.,?!~·…\"'()\[\]{}<>:;“”‘’]+")


def normalize_text(text: str, *, remove_spaces: bool = False) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFC", text or "").lower()
    normalized = _PUNCTUATION_RE.sub(" ", normalized)
    normalized = re.sub(r"\s+", "" if remove_spaces else " ", normalized).strip()
    return normalized


def levenshtein_distance(seq_a: str, seq_b: str) -> int:
    if seq_a == seq_b:
        return 0
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, char_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, char_b in enumerate(seq_b, start=1):
            cost = 0 if char_a == char_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str, *, remove_spaces: bool = True) -> dict[str, float | int]:
    ref_norm = normalize_text(reference, remove_spaces=remove_spaces)
    hyp_norm = normalize_text(hypothesis, remove_spaces=remove_spaces)
    edits = levenshtein_distance(ref_norm, hyp_norm)
    ref_len = len(ref_norm)
    return {
        "edits": edits,
        "ref_len": ref_len,
        "cer": (edits / ref_len) if ref_len > 0 else (0.0 if not hyp_norm else 1.0),
    }


def evaluate_key_terms(key_terms: list[str], reference: str, hypothesis: str) -> dict[str, Any]:
    ref_compact = normalize_text(reference, remove_spaces=True)
    hyp_compact = normalize_text(hypothesis, remove_spaces=True)
    checked = 0
    missed: list[str] = []
    for term in key_terms:
        term_compact = normalize_text(term, remove_spaces=True)
        if not term_compact:
            continue
        if term_compact not in ref_compact:
            continue
        checked += 1
        if term_compact not in hyp_compact:
            missed.append(term)
    return {"checked": checked, "missed": missed, "missed_count": len(missed)}


def detect_false_hint_insertions(
    hotwords_str: str | None, reference: str, hypothesis: str
) -> list[str]:
    if not hotwords_str:
        return []
    ref_norm = normalize_text(reference, remove_spaces=False)
    ref_compact = normalize_text(reference, remove_spaces=True)
    hyp_norm = normalize_text(hypothesis, remove_spaces=False)
    hyp_compact = normalize_text(hypothesis, remove_spaces=True)
    inserted: list[str] = []
    for raw_hint in hotwords_str.split():
        hint_norm = normalize_text(raw_hint, remove_spaces=False)
        hint_compact = normalize_text(raw_hint, remove_spaces=True)
        if not hint_compact or len(hint_compact) < 2:
            continue
        in_ref = bool(re.search(rf"\b{re.escape(hint_norm)}\b", ref_norm)) or (
            len(hint_compact) >= 3 and hint_compact in ref_compact
        )
        in_hyp = bool(re.search(rf"\b{re.escape(hint_norm)}\b", hyp_norm)) or (
            len(hint_compact) >= 3 and hint_compact in hyp_compact
        )
        if in_hyp and not in_ref:
            inserted.append(raw_hint)
    return inserted


def detect_boundary_drops(reference: str, hypothesis: str) -> tuple[bool, bool]:
    """Heuristic check for dropped utterance start or end on speech clips."""
    ref_compact = normalize_text(reference, remove_spaces=True)
    hyp_compact = normalize_text(hypothesis, remove_spaces=True)
    if len(ref_compact) < 4:
        return False, False
    if not hyp_compact:
        return True, True
    ref_tokens = normalize_text(reference, remove_spaces=False).split()
    first_token = ref_tokens[0] if ref_tokens else ref_compact[:2]
    last_token = ref_tokens[-1] if ref_tokens else ref_compact[-2:]
    head_anchor = first_token[:2] if len(first_token) >= 2 else ref_compact[:2]
    tail_anchor = last_token[-2:] if len(last_token) >= 2 else ref_compact[-2:]
    start_window = hyp_compact[: max(4, len(head_anchor) + 2)]
    end_window = hyp_compact[-max(4, len(tail_anchor) + 2) :]
    return (head_anchor not in start_window), (tail_anchor not in end_window)


def _gpu_memory_used_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        values = [int(line.strip()) for line in out.stdout.splitlines() if line.strip()]
        return max(values) if values else None
    except Exception:
        return None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def default_presets() -> dict[str, dict[str, str]]:
    return {
        "transformers_small": {
            "UPSIST_ASR_BACKEND": "transformers",
            "UPSIST_ASR_VAD": "1",
            "UPSIST_ASR_HINTS": "0",
        },
        "faster_turbo_int8_fp16": {
            "UPSIST_ASR_BACKEND": "faster_whisper",
            "UPSIST_ASR_COMPUTE_TYPE": "int8_float16",
            "UPSIST_ASR_VAD": "1",
            "UPSIST_ASR_HINTS": "1",
        },
        "faster_turbo_no_vad": {
            "UPSIST_ASR_BACKEND": "faster_whisper",
            "UPSIST_ASR_COMPUTE_TYPE": "int8_float16",
            "UPSIST_ASR_VAD": "0",
            "UPSIST_ASR_HINTS": "1",
        },
        "faster_turbo_no_hints": {
            "UPSIST_ASR_BACKEND": "faster_whisper",
            "UPSIST_ASR_COMPUTE_TYPE": "int8_float16",
            "UPSIST_ASR_VAD": "1",
            "UPSIST_ASR_HINTS": "0",
        },
    }


def load_wav_b64(audio_path: Path) -> str:
    raw = audio_path.read_bytes()
    if audio_path.suffix.lower() == ".wav":
        try:
            speech_worker._read_audio(base64.b64encode(raw).decode("ascii"))
            return base64.b64encode(raw).decode("ascii")
        except speech_worker.SpeechInputError:
            pass
    return normalize_audio(raw)["wav_base64"]


def score_preset_results(
    preset_name: str,
    records: list[dict[str, Any]],
    *,
    model_load_seconds: float | None = None,
    gpu_baseline_mb: int | None = None,
    gpu_peak_mb: int | None = None,
    hotwords: str | None = speech_worker.DEFAULT_ASR_HOTWORDS,
) -> dict[str, Any]:
    strict_edits = 0
    strict_ref_len = 0
    nospace_edits = 0
    nospace_ref_len = 0
    key_checked = 0
    key_missed = 0
    no_speech_total = 0
    no_speech_hallucinations = 0
    false_hint_count = 0
    length_inflations = 0
    start_drops = 0
    end_drops = 0
    speech_clips = 0
    latencies_ms: list[float] = []
    by_category: dict[str, dict[str, Any]] = {}

    for rec in records:
        category = rec.get("category", "daily_korean")
        ref = rec.get("reference", "")
        hyp = rec.get("hypothesis", "")
        error = rec.get("error")
        latency_ms = rec.get("latency_ms")
        if latency_ms is not None and not rec.get("is_warmup", False):
            latencies_ms.append(float(latency_ms))

        cat_bucket = by_category.setdefault(
            category,
            {"count": 0, "nospace_edits": 0, "nospace_ref_len": 0, "hallucinations": 0},
        )
        cat_bucket["count"] += 1

        if category == "no_speech" or not normalize_text(ref, remove_spaces=True):
            no_speech_total += 1
            if not error and normalize_text(hyp, remove_spaces=True):
                no_speech_hallucinations += 1
                cat_bucket["hallucinations"] += 1
            continue

        speech_clips += 1
        strict = compute_cer(ref, hyp, remove_spaces=False)
        nospace = compute_cer(ref, hyp, remove_spaces=True)
        strict_edits += int(strict["edits"])
        strict_ref_len += int(strict["ref_len"])
        nospace_edits += int(nospace["edits"])
        nospace_ref_len += int(nospace["ref_len"])
        cat_bucket["nospace_edits"] += int(nospace["edits"])
        cat_bucket["nospace_ref_len"] += int(nospace["ref_len"])

        kt = evaluate_key_terms(rec.get("key_terms") or [], ref, hyp)
        key_checked += kt["checked"]
        key_missed += kt["missed_count"]

        inserted_hints = detect_false_hint_insertions(hotwords, ref, hyp)
        false_hint_count += len(inserted_hints)

        ref_compact = normalize_text(ref, remove_spaces=True)
        hyp_compact = normalize_text(hyp, remove_spaces=True)
        if len(hyp_compact) > len(ref_compact) * 1.6 + 8:
            length_inflations += 1

        s_drop, e_drop = detect_boundary_drops(ref, hyp)
        start_drops += int(s_drop)
        end_drops += int(e_drop)

    cat_summary = {
        cat: {
            "count": stats["count"],
            "cer_no_space": (
                round(stats["nospace_edits"] / stats["nospace_ref_len"], 4)
                if stats["nospace_ref_len"] > 0
                else None
            ),
            "hallucinations": stats["hallucinations"],
        }
        for cat, stats in by_category.items()
    }

    return {
        "preset": preset_name,
        "clip_count": len(records),
        "speech_clip_count": speech_clips,
        "no_speech_clip_count": no_speech_total,
        "cer_strict": round(strict_edits / strict_ref_len, 4) if strict_ref_len else None,
        "cer_no_space": round(nospace_edits / nospace_ref_len, 4) if nospace_ref_len else None,
        "key_term_checked": key_checked,
        "key_term_missed": key_missed,
        "key_term_error_rate": round(key_missed / key_checked, 4) if key_checked else None,
        "no_speech_hallucinations": no_speech_hallucinations,
        "no_speech_hallucination_rate": (
            round(no_speech_hallucinations / no_speech_total, 4)
            if no_speech_total
            else None
        ),
        "false_hint_insertions": false_hint_count,
        "length_inflations": length_inflations,
        "start_drops": start_drops,
        "end_drops": end_drops,
        "model_load_seconds": (
            round(model_load_seconds, 3) if model_load_seconds is not None else None
        ),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 1) if latencies_ms else None,
        "latency_median_ms": round(statistics.median(latencies_ms), 1) if latencies_ms else None,
        "latency_p95_ms": (
            round(_percentile(latencies_ms, 95), 1) if latencies_ms else None
        ),
        "gpu_baseline_mb": gpu_baseline_mb,
        "gpu_peak_mb": gpu_peak_mb,
        "gpu_delta_mb": (
            (gpu_peak_mb - gpu_baseline_mb)
            if (gpu_peak_mb is not None and gpu_baseline_mb is not None)
            else None
        ),
        "by_category": cat_summary,
    }


def format_markdown_report(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# UPsist ASR 벤치마크 비교 리포트",
        "",
        "- CER 정규화 기준: Unicode NFC + ASCII 소문자 + 문장부호(`.,?!~·…\"'()[]{}`) 제거",
        "- `CER(공백제외)`는 띄어쓰기 차이를 제외한 실질 음절/영문/숫자 오인식률, `CER(엄격)`은 띄어쓰기 포함 오차율입니다.",
        "- `no_speech` 무음 클립은 CER 모수에서 제외하고 `무음 환각` 항목으로 별도 집계합니다.",
        "",
        "| 프리셋 | 클립 수 | CER(공백제외) | CER(엄격) | 핵심어(이름·숫자·약어) 오류 | 무음 환각 | 힌트 오삽입 | 시작/끝 누락 | 모델 로드(s) | 평균/P95 지연(ms) | GPU 최대(MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        cer_ns = f"{s['cer_no_space'] * 100:.2f}%" if s["cer_no_space"] is not None else "-"
        cer_st = f"{s['cer_strict'] * 100:.2f}%" if s["cer_strict"] is not None else "-"
        kt = (
            f"{s['key_term_missed']}/{s['key_term_checked']} ({s['key_term_error_rate'] * 100:.1f}%)"
            if s["key_term_checked"]
            else "-"
        )
        ns = (
            f"{s['no_speech_hallucinations']}/{s['no_speech_clip_count']}"
            if s["no_speech_clip_count"]
            else "-"
        )
        load_s = f"{s['model_load_seconds']:.2f}" if s["model_load_seconds"] is not None else "-"
        lat = (
            f"{s['latency_mean_ms']:.0f} / {s['latency_p95_ms']:.0f}"
            if s["latency_mean_ms"] is not None and s["latency_p95_ms"] is not None
            else "-"
        )
        gpu = (
            f"{s['gpu_peak_mb']} (+{s['gpu_delta_mb']})"
            if s["gpu_peak_mb"] is not None and s["gpu_delta_mb"] is not None
            else "-"
        )
        lines.append(
            f"| `{s['preset']}` | {s['clip_count']} | {cer_ns} | {cer_st} | {kt} | {ns} | "
            f"{s['false_hint_insertions']} | {s['start_drops']}/{s['end_drops']} | {load_s} | {lat} | {gpu} |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark(
    manifest_path: Path,
    preset_configs: dict[str, dict[str, str]],
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips") if isinstance(manifest, dict) else manifest
    if not isinstance(clips, list) or not clips:
        raise ValueError("평가 매니페스트에 clips 목록이 비어 있습니다.")

    base_env = copy.deepcopy(os.environ)
    all_summaries: list[dict[str, Any]] = []
    all_details: dict[str, list[dict[str, Any]]] = {}

    try:
        for preset_name, env_overrides in preset_configs.items():
            speech_worker.unload_asr()
            for key, value in env_overrides.items():
                os.environ[key] = value
            gpu_baseline = _gpu_memory_used_mb()
            gpu_peak = gpu_baseline
            load_seconds: float | None = None
            records: list[dict[str, Any]] = []
            hotwords = speech_worker.configured_asr_hints()[1]

            for idx, clip in enumerate(clips):
                audio_file = Path(clip["audio"])
                if not audio_file.is_absolute():
                    audio_file = manifest_path.parent / audio_file
                wav_b64 = load_wav_b64(audio_file)

                started = time.perf_counter()
                hyp = ""
                err = None
                was_cold = speech_worker._loaded_asr is None
                try:
                    result = speech_worker.transcribe(wav_b64)
                    hyp = result["text"]
                except speech_worker.SpeechInputError as exc:
                    err = str(exc)
                elapsed_s = time.perf_counter() - started
                if was_cold and speech_worker._loaded_asr is not None and load_seconds is None:
                    load_seconds = elapsed_s

                used_mb = _gpu_memory_used_mb()
                if used_mb is not None:
                    gpu_peak = max(gpu_peak or 0, used_mb)

                records.append(
                    {
                        "id": clip.get("id", f"clip_{idx}"),
                        "category": clip.get("category", "daily_korean"),
                        "reference": clip.get("reference", ""),
                        "key_terms": clip.get("key_terms", []),
                        "hypothesis": hyp,
                        "error": err,
                        "latency_ms": elapsed_s * 1000.0,
                        "is_warmup": idx == 0 and was_cold,
                    }
                )

            all_details[preset_name] = records
            all_summaries.append(
                score_preset_results(
                    preset_name,
                    records,
                    model_load_seconds=load_seconds,
                    gpu_baseline_mb=gpu_baseline,
                    gpu_peak_mb=gpu_peak,
                    hotwords=hotwords,
                )
            )
    finally:
        speech_worker.unload_asr()
        os.environ.clear()
        os.environ.update(base_env)

    return {
        "manifest": str(manifest_path),
        "clip_count": len(clips),
        "summaries": all_summaries,
        "details": all_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="평가용 매니페스트 JSON 경로")
    parser.add_argument(
        "--presets",
        nargs="+",
        default=list(default_presets().keys()),
        help="비교할 프리셋 이름 목록",
    )
    parser.add_argument(
        "--model-paths",
        type=Path,
        help="프리셋별 UPSIST_ASR_MODEL_PATH 매핑 JSON (선택)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=COLAB_SERVER_ROOT / "eval_results",
        help="JSON/Markdown 리포트 출력 디렉터리 (기본: eval_results/)",
    )
    args = parser.parse_args()

    available = default_presets()
    selected: dict[str, dict[str, str]] = {}
    path_map: dict[str, str] = {}
    if args.model_paths is not None:
        path_map = json.loads(args.model_paths.read_text(encoding="utf-8"))

    for name in args.presets:
        if name not in available:
            parser.error(f"알 수 없는 프리셋: {name} (가능: {', '.join(available)})")
        cfg = dict(available[name])
        if name in path_map:
            cfg["UPSIST_ASR_MODEL_PATH"] = path_map[name]
        elif cfg["UPSIST_ASR_BACKEND"] == "transformers" and "transformers" in path_map:
            cfg["UPSIST_ASR_MODEL_PATH"] = path_map["transformers"]
        elif cfg["UPSIST_ASR_BACKEND"] == "faster_whisper" and "faster_whisper" in path_map:
            cfg["UPSIST_ASR_MODEL_PATH"] = path_map["faster_whisper"]
        selected[name] = cfg

    report = run_benchmark(args.manifest, selected)
    markdown = format_markdown_report(report["summaries"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.output_dir / "asr_benchmark_report.json"
    md_out = args.output_dir / "asr_benchmark_report.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Saved JSON: {json_out}")
    print(f"Saved Markdown: {md_out}")


if __name__ == "__main__":
    main()
