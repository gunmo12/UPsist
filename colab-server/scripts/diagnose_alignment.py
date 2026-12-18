"""Local-only alignment & phonological similarity diagnostic helper.

Privacy & safety:
- Never log or commit real user recordings or personal transcripts to Git.
- By default (`--synthetic-demo`), runs on non-PII synthetic Korean phonological pairs
  and prints numeric similarity & opcode statistics only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.alignment import _compare_nfd_pronunciations, normalize_korean_phonetic

_SYNTHETIC_CASES = [
    {
        "label": "liaison_jigeobeun",
        "expected": "직업은",
        "greedy": "지거븐",
    },
    {
        "label": "nasalization_imnida",
        "expected": "개발자입니다",
        "greedy": "개발자임니다",
    },
    {
        "label": "h_deletion_joahamnida",
        "expected": "좋아합니다",
        "greedy": "조아함니다",
    },
    {
        "label": "tensification_isseumnida",
        "expected": "있습니다",
        "greedy": "이씀니다",
    },
    {
        "label": "sentence_mixed_phonology",
        "expected": "제직업은아이티개발자입니다",
        "greedy": "제지거븐아이티개발자임니다",
    },
    {
        "label": "genuine_mismatch_control",
        "expected": "오늘회의일정확인",
        "greedy": "내일점심약속취소",
    },
]


def evaluate_pair(expected: str, greedy: str, *, show_text_diff: bool = False) -> dict:
    raw_sim, phon_sim, effective_sim, diag = _compare_nfd_pronunciations(expected, greedy)
    payload = {
        "raw_similarity": round(raw_sim, 4),
        "phonetic_similarity": round(phon_sim, 4),
        "effective_similarity": round(effective_sim, 4),
        "passes_0_65_gate": effective_sim >= 0.65,
        "diagnostics": diag.model_dump(),
    }
    if show_text_diff:
        payload["expected_phonetic"] = normalize_korean_phonetic(expected)
        payload["greedy_phonetic"] = normalize_korean_phonetic(greedy)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run built-in non-PII Korean phonological comparison pairs.",
    )
    parser.add_argument("--expected", type=str, help="Expected Hangul pronunciation string")
    parser.add_argument("--greedy", type=str, help="Observed CTC greedy Hangul string")
    parser.add_argument(
        "--show-text-diff",
        action="store_true",
        help="Include normalized phonetic strings (omit for privacy-safe numeric output).",
    )
    args = parser.parse_args()

    if args.synthetic_demo or (not args.expected and not args.greedy):
        results = [
            {
                "case": item["label"],
                **evaluate_pair(
                    item["expected"],
                    item["greedy"],
                    show_text_diff=args.show_text_diff,
                ),
            }
            for item in _SYNTHETIC_CASES
        ]
        print(json.dumps({"mode": "synthetic_demo", "results": results}, indent=2, ensure_ascii=False))
        return

    if not args.expected or not args.greedy:
        parser.error("Provide both --expected and --greedy, or use --synthetic-demo.")

    print(
        json.dumps(
            evaluate_pair(args.expected, args.greedy, show_text_diff=args.show_text_diff),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
