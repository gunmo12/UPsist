"""Korean CTC alignment with multi-candidate English verification and safe partial fallback.

Candidate boundaries are acoustic frame estimates. Display transcripts stay
unmodified while internal Hangul pronunciation candidates are verified directly
against acoustic emissions; unverified segments remain `uncertain` and preserve
original audio.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import product
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Literal
import unicodedata

import numpy as np

from .schemas import (
    AlignedWord,
    AlignmentAnalysis,
    AlignmentGlobalDiagnostics,
    AlignmentWordDiagnostic,
)

logger = logging.getLogger("uvicorn.error")

MODEL_ID = "kresnik/wav2vec2-large-xlsr-korean"
QWEN_ALIGNER_MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
QWEN_ALIGNER_METHOD = "qwen3-forced-aligner-candidate-v1"
WILDCARD_TOKEN = -1
_loaded_alignment = None

_ALPHABET_READINGS = {
    "A": "에이",
    "B": "비",
    "C": "씨",
    "D": "디",
    "E": "이",
    "F": "에프",
    "G": "지",
    "H": "에이치",
    "I": "아이",
    "J": "제이",
    "K": "케이",
    "L": "엘",
    "M": "엠",
    "N": "엔",
    "O": "오",
    "P": "피",
    "Q": "큐",
    "R": "알",
    "S": "에스",
    "T": "티",
    "U": "유",
    "V": "브이",
    "W": "더블유",
    "X": "엑스",
    "Y": "와이",
    "Z": "제트",
}

_MULTI_LOANWORD_READINGS: dict[str, tuple[str, ...]] = {
    "sql": ("에스큐엘", "시퀄"),
    "gui": ("지유아이", "구이"),
    "ram": ("램", "알에이엠"),
    "faq": ("에프에이큐", "팩"),
    "asap": ("에이에스에이피", "아삽"),
    "rag": ("래그", "알에이지"),
    "json": ("제이슨", "제이손"),
    "yaml": ("야믈", "와이에이엠엘"),
    "nasa": ("나사", "엔에이에스에이"),
    "url": ("유알엘", "우를"),
}

_LOANWORD_READINGS = {
    "ai": "에이아이",
    "it": "아이티",
    "ppt": "피피티",
    "pdf": "피디에프",
    "api": "에이피아이",
    "ui": "유아이",
    "ux": "유엑스",
    "url": "유알엘",
    "app": "앱",
    "web": "웹",
    "server": "서버",
    "client": "클라이언트",
    "project": "프로젝트",
    "update": "업데이트",
    "meeting": "미팅",
    "coffee": "커피",
    "hello": "헬로",
    "test": "테스트",
    "code": "코드",
    "file": "파일",
    "data": "데이터",
    "model": "모델",
    "demo": "데모",
    "beta": "베타",
    "design": "디자인",
    "flutter": "플러터",
    "android": "안드로이드",
    "colab": "코랩",
    "cloud": "클라우드",
    "firebase": "파이어베이스",
    "google": "구글",
    "github": "깃허브",
    "git": "깃",
    "zoom": "줌",
    "slack": "슬랙",
    "notion": "노션",
    "excel": "엑셀",
    "word": "워드",
    "powerpoint": "파워포인트",
    "capstone": "캡스톤",
    "poster": "포스터",
    "slide": "슬라이드",
    "email": "이메일",
    "mail": "메일",
    "link": "링크",
    "report": "리포트",
    "team": "팀",
    "feedback": "피드백",
    "schedule": "스케줄",
    "deadline": "데드라인",
    "voice": "보이스",
    "pitch": "피치",
    "debug": "디버그",
    "release": "릴리즈",
    "build": "빌드",
    "error": "에러",
    "bug": "버그",
    "fix": "픽스",
    "ok": "오케이",
    "okay": "오케이",
    "upsist": "업시스트",
    "rpm": "알피엠",
    "push": "푸시",
    "pull": "풀",
    "commit": "커밋",
    "merge": "머지",
    "login": "로그인",
    "token": "토큰",
    "admin": "어드민",
    "user": "유저",
    "time": "타임",
    "check": "체크",
    "studio": "스튜디오",
    "sorry": "쏘리",
    "thanks": "땡스",
    "chatgpt": "챗지피티",
    "gpt": "지피티",
    "youtube": "유튜브",
    "wifi": "와이파이",
    "iphone": "아이폰",
    "ipad": "아이패드",
    "mac": "맥",
    "windows": "윈도우",
    "linux": "리눅스",
    "python": "파이썬",
    "java": "자바",
    "kotlin": "코틀린",
    "dart": "다트",
    "docker": "도커",
    "kakao": "카카오",
    "naver": "네이버",
    "insta": "인스타",
    "instagram": "인스타그램",
    "service": "서비스",
    "system": "시스템",
    "program": "프로그램",
    "camera": "카메라",
    "mic": "마이크",
    "audio": "오디오",
    "video": "비디오",
    "ios": "아이오에스",
    "macos": "맥오에스",
    "vscode": "브이에스코드",
    "gemini": "제미나이",
    "claude": "클로드",
    "codex": "코덱스",
    "apk": "에이피케이",
    "wav": "웨이브",
    "usb": "유에스비",
    "hdmi": "에이치디엠아이",
    "qr": "큐알",
    "sns": "에스엔에스",
    "ott": "오티티",
    "appstore": "앱스토어",
    "playstore": "플레이스토어",
    "aws": "에이더블유에스",
    "gcp": "지씨피",
    "llm": "엘엘엠",
    "ide": "아이디이",
    "sdk": "에스디케이",
    "cli": "씨엘아이",
    "mcp": "엠씨피",
    "css": "씨에스에스",
    "html": "에이치티엠엘",
    "react": "리액트",
    "node": "노드",
    "figma": "피그마",
    "cursor": "커서",
    "openai": "오픈에이아이",
    "apple": "애플",
    "samsung": "삼성",
    "lg": "엘지",
    "sk": "에스케이",
    "kt": "케이티",
    "mbti": "엠비티아이",
    "ceo": "씨이오",
    "pm": "피엠",
    "pr": "피알",
    "qa": "큐에이",
    "hr": "에이치알",
    "os": "오에스",
    "kiosk": "키오스크",
}

_SINO_DIGIT_NAMES = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_SINO_DIGIT_UNITS = ("", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_NATIVE_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")
_NATIVE_ONES_DET = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
_SINO_COUNTERS = (
    "번지",
    "퍼센트",
    "프로",
    "학번",
    "개월",
    "분",
    "초",
    "원",
    "년",
    "월",
    "일",
    "층",
    "호",
    "주",
    "점",
    "등",
    "차",
    "회",
)
_NATIVE_COUNTERS = (
    "시간",
    "시",
    "마리",
    "가지",
    "개",
    "명",
    "살",
    "번",
    "잔",
    "권",
    "달",
    "곳",
    "대",
    "장",
    "쪽",
    "통",
)
_SEGMENT_RE = re.compile(r"[가-힣]+|[A-Za-z]+|[0-9]+")
_JONGSEONG_REP = {
    1: 1, 2: 1, 3: 1, 4: 4, 5: 4, 6: 4, 7: 7, 8: 8, 9: 1,
    10: 16, 11: 8, 12: 8, 13: 8, 14: 17, 15: 8, 16: 16, 17: 17, 18: 17,
    19: 7, 20: 7, 21: 21, 22: 7, 23: 7, 24: 1, 25: 7, 26: 17, 27: 7,
}
_JONG_TO_CHO = {
    1: 0, 2: 1, 4: 2, 7: 3, 8: 5, 16: 6, 17: 7,
    19: 9, 20: 10, 22: 12, 23: 14, 24: 15, 25: 16, 26: 17,
}
_DOUBLE_JONG_SPLIT = {
    3: (1, 10),
    5: (4, 12),
    9: (8, 0),
    10: (8, 6),
    11: (8, 7),
    12: (8, 10),
    13: (8, 16),
    14: (8, 17),
    18: (17, 10),
}
_H_ASPIRE_CHO = {0: 15, 3: 16, 7: 17, 12: 14}
_TENSE_CHO = {0: 1, 3: 4, 7: 8, 9: 10, 12: 13}


def _normalize_hangul_run_phonetic(run: str) -> str:
    """Apply standard Korean phonological rules on a Hangul run for internal comparison only."""
    syllables = []
    for ch in run:
        code = ord(ch) - 0xAC00
        syllables.append([code // 588, (code % 588) // 28, code % 28])

    n = len(syllables)
    for i in range(n - 1):
        _cho, _jung, jong = syllables[i]
        next_cho, next_jung, _next_jong = syllables[i + 1]
        if jong == 0:
            continue

        # 1) Palatalization (ㄷ/ㅌ + 이/히 -> 지/치)
        if jong in (7, 25) and next_cho == 11 and next_jung in (20, 6):
            syllables[i][2] = 0
            syllables[i + 1][0] = 12 if jong == 7 else 14
            continue
        if jong == 7 and next_cho == 18 and next_jung in (20, 6):
            syllables[i][2] = 0
            syllables[i + 1][0] = 14
            continue

        # 2) ㅎ-deletion and aspiration (좋아->조아, 많이->마니, 축하->추카, 입학->이팍)
        if jong in (27, 6, 15):
            reduced = {27: 0, 6: 4, 15: 8}[jong]
            if next_cho == 11:
                syllables[i][2] = reduced
                continue
            if next_cho in _H_ASPIRE_CHO:
                syllables[i][2] = reduced
                syllables[i + 1][0] = _H_ASPIRE_CHO[next_cho]
                continue
            if next_cho == 9:
                syllables[i][2] = reduced
                syllables[i + 1][0] = 10
                continue

        if next_cho == 18:
            if jong in (1, 2, 24):
                syllables[i][2] = 0
                syllables[i + 1][0] = 15
                continue
            if jong == 9:
                syllables[i][2] = 8
                syllables[i + 1][0] = 15
                continue
            if jong in (7, 19, 20, 25):
                syllables[i][2] = 0
                syllables[i + 1][0] = 16
                continue
            if jong in (22, 23):
                syllables[i][2] = 0
                syllables[i + 1][0] = 14
                continue
            if jong == 5:
                syllables[i][2] = 4
                syllables[i + 1][0] = 14
                continue
            if jong in (17, 26):
                syllables[i][2] = 0
                syllables[i + 1][0] = 17
                continue
            if jong in (11, 14):
                syllables[i][2] = 8
                syllables[i + 1][0] = 17
                continue

        # 3) Liaison / resyllabification across ㅇ onset (직업은->지거븐, 있어요->이써요)
        if next_cho == 11 and jong not in (21, 27):
            if jong in _JONG_TO_CHO:
                syllables[i][2] = 0
                syllables[i + 1][0] = _JONG_TO_CHO[jong]
            elif jong in _DOUBLE_JONG_SPLIT:
                stay_jong, moved_cho = _DOUBLE_JONG_SPLIT[jong]
                syllables[i][2] = stay_jong
                syllables[i + 1][0] = moved_cho

    # 4) Coda neutralization to 7 representative codas
    for i in range(n):
        if syllables[i][2] != 0:
            syllables[i][2] = _JONGSEONG_REP.get(syllables[i][2], 0)

    # 5) Assimilation across adjacent syllables (nasalization, liquidization, tensification)
    for i in range(n - 1):
        jong = syllables[i][2]
        next_cho = syllables[i + 1][0]
        if jong == 0:
            continue
        if next_cho in (2, 6):
            if jong == 17:
                syllables[i][2] = 16
            elif jong == 1:
                syllables[i][2] = 21
            elif jong == 7:
                syllables[i][2] = 4
        elif jong == 4 and next_cho == 5:
            syllables[i][2] = 8
        elif jong == 8 and next_cho == 2:
            syllables[i + 1][0] = 5
        elif jong in (1, 7, 17) and next_cho in _TENSE_CHO:
            syllables[i + 1][0] = _TENSE_CHO[next_cho]

    return "".join(chr(0xAC00 + c * 588 + j * 28 + k) for c, j, k in syllables)


def normalize_korean_phonetic(text: str) -> str:
    """Normalize Hangul pronunciation variants for internal acoustic similarity checks only."""
    nfc = unicodedata.normalize("NFC", text)
    return re.sub(r"[가-힣]+", lambda m: _normalize_hangul_run_phonetic(m.group(0)), nfc)


def _nfd_similarity_with_phonetics(expected_text: str, observed_text: str) -> tuple[float, float]:
    """Return (raw_nfd_similarity, phonetic_normalized_nfd_similarity) separately."""
    if not expected_text or not observed_text:
        return 0.0, 0.0
    exp_raw = unicodedata.normalize("NFD", expected_text)
    obs_raw = unicodedata.normalize("NFD", observed_text)
    raw_sim = float(
        np.clip(SequenceMatcher(None, exp_raw, obs_raw, autojunk=False).ratio(), 0.0, 1.0)
    )

    exp_phon = unicodedata.normalize("NFD", normalize_korean_phonetic(expected_text))
    obs_phon = unicodedata.normalize("NFD", normalize_korean_phonetic(observed_text))
    phon_sim = float(
        np.clip(SequenceMatcher(None, exp_phon, obs_phon, autojunk=False).ratio(), 0.0, 1.0)
    )
    return raw_sim, phon_sim


def _compare_nfd_pronunciations(
    expected_hangul: str, greedy_hangul: str
) -> tuple[float, float, float, AlignmentGlobalDiagnostics]:
    """Compare expected vs CTC greedy Hangul in NFD jamo keeping raw & phonetic separate."""
    exp_raw = unicodedata.normalize("NFD", expected_hangul)
    grd_raw = unicodedata.normalize("NFD", greedy_hangul)
    raw_sim, phon_sim = _nfd_similarity_with_phonetics(expected_hangul, greedy_hangul)

    # Guard against phonetic collapsing masking deep orthographic mismatch
    effective_sim = max(raw_sim, phon_sim) if raw_sim >= 0.55 else raw_sim
    if effective_sim > raw_sim:
        a = unicodedata.normalize("NFD", normalize_korean_phonetic(expected_hangul))
        b = unicodedata.normalize("NFD", normalize_korean_phonetic(greedy_hangul))
    else:
        a, b = exp_raw, grd_raw

    sm = SequenceMatcher(None, a, b, autojunk=False)
    total_chars = max(1, len(a) + len(b))
    eq_chars = 0
    rep_chars = 0
    ins_chars = 0
    del_chars = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            eq_chars += (i2 - i1) + (j2 - j1)
        elif tag == "replace":
            rep_chars += (i2 - i1) + (j2 - j1)
        elif tag == "insert":
            ins_chars += j2 - j1
        elif tag == "delete":
            del_chars += i2 - i1

    diag = AlignmentGlobalDiagnostics(
        expected_jamo_len=len(exp_raw),
        greedy_jamo_len=len(grd_raw),
        raw_similarity=round(raw_sim, 4),
        phonetic_similarity=round(phon_sim, 4),
        equal_ratio=round(min(1.0, eq_chars / total_chars), 4),
        replace_ratio=round(min(1.0, rep_chars / total_chars), 4),
        insert_ratio=round(min(1.0, ins_chars / total_chars), 4),
        delete_ratio=round(min(1.0, del_chars / total_chars), 4),
    )
    return raw_sim, phon_sim, effective_sim, diag

# Lightweight phonetic G2P tables for unregistered English hypothesis generation only.
_CHO = {
    "g": 0, "k": 15, "n": 2, "d": 3, "r": 5, "l": 5, "m": 6, "b": 7, "s": 9,
    "ng": 11, "": 11, "j": 12, "ch": 14, "t": 16, "p": 17, "h": 18,
}
_JUNG = {
    "a": 0, "ae": 1, "ya": 2, "yae": 3, "eo": 4, "e": 5, "yeo": 6, "ye": 7,
    "o": 8, "wa": 9, "wae": 10, "oe": 11, "yo": 12, "u": 13, "wo": 14, "we": 15,
    "wi": 16, "yu": 17, "eu": 18, "ui": 19, "i": 20,
}
_JONG = {"": 0, "k": 1, "n": 4, "l": 8, "m": 16, "p": 17, "s": 19, "ng": 21}


def _hangul_syllable(cho: str, jung: str, jong: str = "") -> str:
    return chr(0xAC00 + _CHO[cho] * 588 + _JUNG[jung] * 28 + _JONG[jong])


def _transliterate_english_to_hangul(token: str) -> tuple[str, ...]:
    """Generate approximate Korean pronunciation hypotheses for an English token.

    These are acoustic search hypotheses only and must never be trusted without
    matching real speech frames.
    """
    low = token.lower()
    if not low or not low.isalpha():
        return ()
    if len(low) > 20:
        return ()

    # Normalize common English endings/digraphs into phonetic chunk tuples (cho, jung, jong)
    word = low
    if len(word) >= 4 and word.endswith("e") and word[-2] not in "aeiouy":
        word = word[:-1]
    word = re.sub(r"(?:tion|sion)$", "syeon", word)

    i = 0
    chunks: list[tuple[str, str, str]] = []
    vowels = "aeiouy"
    onset_map = [
        ("ch", "ch"), ("sh", "s"), ("th", "d"), ("ph", "p"), ("qu", "k"),
        ("ck", "k"), ("ng", "ng"), ("wh", "h"),
        ("b", "b"), ("c", "k"), ("d", "d"), ("f", "p"), ("g", "g"), ("h", "h"),
        ("j", "j"), ("k", "k"), ("l", "r"), ("m", "m"), ("n", "n"), ("p", "p"),
        ("q", "k"), ("r", "r"), ("s", "s"), ("t", "t"), ("v", "b"), ("w", ""),
        ("x", "k"), ("z", "j"),
    ]
    vowel_map = [
        ("oo", "u"), ("ee", "i"), ("ea", "i"), ("ie", "i"),
        ("ai", "e"), ("ay", "e"), ("ei", "e"), ("au", "o"), ("aw", "o"),
        ("ou", "a"), ("ow", "a"), ("oi", "o"), ("oy", "o"),
        ("ua", "wa"), ("ue", "we"), ("ui", "wi"), ("uo", "wo"),
        ("a", "a"), ("e", "e"), ("i", "i"), ("o", "o"), ("u", "eu"), ("y", "i"),
    ]
    coda_map = {"k": "k", "c": "k", "n": "n", "m": "m", "p": "p", "l": "l"}

    while i < len(word):
        prev_i = i
        if word[i : i + 5] == "syeon":
            chunks.append(("s", "yeo", "n"))
            i += 5
            continue
        cho = ""
        for pat, mapped in onset_map:
            if word.startswith(pat, i):
                if pat == "c" and i + 1 < len(word) and word[i + 1] in "eiy":
                    cho = "s"
                else:
                    cho = mapped
                # Advance past consonant (for "qu", advance 1 so "u"+next vowel maps to wa/we/wi/wo)
                i += 1 if pat == "qu" else len(pat)
                break
        else:
            if word[i] in vowels:
                cho = ""
            else:
                i += 1
                continue

        # Attach vowel; consonant followed by another consonant uses default "eu"
        jung = ""
        for pat, mapped in vowel_map:
            if word.startswith(pat, i):
                jung = mapped
                i += len(pat)
                break
        if not jung:
            if cho:
                chunks.append((cho, "eu", ""))
            if i == prev_i:
                i += 1
            continue

        jong = ""
        if i + 2 <= len(word) and word[i : i + 2] == "ng" and (i + 2 == len(word) or word[i + 2] not in vowels):
            jong = "ng"
            i += 2
        elif i < len(word) and word[i] in coda_map and (i + 1 == len(word) or word[i + 1] not in vowels):
            if word[i] == "n" and i + 1 < len(word) and word[i + 1] in "gk":
                jong = "ng"
                i += 1
            else:
                jong = coda_map[word[i]]
                i += 1
        chunks.append((cho, jung, jong))

    if not chunks:
        return ()
    primary = "".join(_hangul_syllable(c, j, k) for c, j, k in chunks)
    variants = [primary]
    # Offer one relaxed "a/eo" or "eu/i" variant for first vowel ambiguity if helpful
    if len(low) <= 10 and chunks[0][1] == "a":
        alt = _hangul_syllable(chunks[0][0], "eo", chunks[0][2]) + primary[1:]
        if alt != primary:
            variants.append(alt)
    return tuple(dict.fromkeys(variants))


class AlignmentUncertain(ValueError):
    pass


@dataclass(frozen=True)
class WordPronunciationSpec:
    text: str
    candidates: tuple[str, ...]
    source: Literal["exact", "multi_candidate", "unregistered_english"]
    has_english: bool = False


def ctc_token_spans(log_probs, tokens, blank):
    """Blank-interleaved CTC Viterbi, including repeated-token blank separation."""
    scores = np.asarray(log_probs, dtype=np.float64)
    if (scores.ndim != 2 or not 1 <= len(scores) <= 1001
            or not tokens or len(tokens) > 600 or not np.isfinite(scores).all()
            or blank < 0 or blank >= scores.shape[1]
            or any(t < 0 or t >= scores.shape[1] or t == blank for t in tokens)):
        raise AlignmentUncertain("정렬 입력이 범위를 벗어났습니다.")
    states = np.full(len(tokens) * 2 + 1, blank, dtype=int)
    states[1::2] = tokens
    previous = np.full(len(states), -np.inf)
    previous[0] = scores[0, blank]
    previous[1] = scores[0, tokens[0]]
    back = np.zeros((len(scores), len(states)), dtype=np.uint8)
    skip_allowed = np.zeros(len(states), dtype=bool)
    skip_allowed[2:] = ((states[2:] != blank) & (states[2:] != states[:-2]))
    for t in range(1, len(scores)):
        advance = np.r_[-np.inf, previous[:-1]]
        skip = np.r_[-np.inf, -np.inf, previous[:-2]]
        skip[~skip_allowed] = -np.inf
        candidates = np.stack([previous, advance, skip])
        back[t] = np.argmax(candidates, axis=0)
        previous = np.max(candidates, axis=0) + scores[t, states]
    state = len(states) - 2 + int(previous[-1] > previous[-2])
    if not np.isfinite(previous[state]):
        raise AlignmentUncertain("발화 길이에 맞춰 원문을 정렬하지 못했습니다.")
    frames = [[] for _ in tokens]
    for t in range(len(scores) - 1, -1, -1):
        if state % 2:
            frames[state // 2].append(t)
        if t:
            state -= int(back[t, state])
    if any(not f for f in frames):
        raise AlignmentUncertain("일부 글자의 발음 위치를 찾지 못했습니다.")
    return [(f[-1], f[0] + 1, float(np.exp(np.mean(scores[f, token]))))
            for f, token in zip(frames, tokens)]


def ctc_token_spans_with_wildcards(
    log_probs, token_items: list[int], blank: int, wildcard_penalty: float = 0.35
):
    """CTC Viterbi allowing WILDCARD_TOKEN (-1) placeholders for unaligned speech."""
    scores = np.asarray(log_probs, dtype=np.float64)
    if (
        scores.ndim != 2
        or not 1 <= len(scores) <= 1001
        or not token_items
        or len(token_items) > 600
        or not np.isfinite(scores).all()
        or blank < 0
        or blank >= scores.shape[1]
        or any(
            t != WILDCARD_TOKEN and (t < 0 or t >= scores.shape[1] or t == blank)
            for t in token_items
        )
    ):
        raise AlignmentUncertain("정렬 입력이 범위를 벗어났습니다.")

    n_frames = len(scores)
    n_tokens = len(token_items)
    n_states = n_tokens * 2 + 1
    states = np.full(n_states, blank, dtype=int)
    states[1::2] = token_items

    wildcard_scores = np.max(scores, axis=1) - wildcard_penalty
    state_scores = np.empty((n_frames, n_states), dtype=np.float64)
    for s, tok in enumerate(states):
        if tok == WILDCARD_TOKEN:
            state_scores[:, s] = wildcard_scores
        else:
            state_scores[:, s] = scores[:, tok]

    previous = np.full(n_states, -np.inf)
    previous[0] = state_scores[0, 0]
    previous[1] = state_scores[0, 1]
    back = np.zeros((n_frames, n_states), dtype=np.uint8)
    skip_allowed = np.zeros(n_states, dtype=bool)
    skip_allowed[2:] = (states[2:] != blank) & (
        (states[2:] != states[:-2])
        | (states[2:] == WILDCARD_TOKEN)
        | (states[:-2] == WILDCARD_TOKEN)
    )

    for t in range(1, n_frames):
        advance = np.r_[-np.inf, previous[:-1]]
        skip = np.r_[-np.inf, -np.inf, previous[:-2]]
        skip[~skip_allowed] = -np.inf
        candidates = np.stack([previous, advance, skip])
        back[t] = np.argmax(candidates, axis=0)
        previous = np.max(candidates, axis=0) + state_scores[t]

    state = n_states - 2 + int(previous[-1] > previous[-2])
    if not np.isfinite(previous[state]):
        raise AlignmentUncertain("발화 길이에 맞춰 원문을 정렬하지 못했습니다.")

    frames: list[list[int]] = [[] for _ in token_items]
    for t in range(n_frames - 1, -1, -1):
        if state % 2:
            frames[state // 2].append(t)
        if t:
            state -= int(back[t, state])
    if any(not f for f in frames):
        raise AlignmentUncertain("일부 글자의 발음 위치를 찾지 못했습니다.")

    spans = []
    for f, tok in zip(frames, token_items):
        prob = 0.0 if tok == WILDCARD_TOKEN else float(np.exp(np.mean(scores[f, tok])))
        spans.append((f[-1], f[0] + 1, prob))
    return spans


def _letters(text):
    return "".join(c for c in unicodedata.normalize("NFC", text)
                   if unicodedata.category(c)[0] in {"L", "N"})


def _read_under_10000(value: int) -> str:
    parts = []
    for unit, label in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
        digit = (value // unit) % 10
        if digit == 0:
            continue
        if unit > 1 and digit == 1:
            parts.append(label)
        else:
            parts.append(_SINO_DIGIT_UNITS[digit] + label)
    return "".join(parts)


def _number_to_hangul(digits: str, following_hangul: str = "") -> str:
    if len(digits) > 8:
        raise AlignmentUncertain("너무 긴 숫자의 발음 위치를 확정하지 못했습니다.")
    if len(digits) > 1 and digits.startswith("0"):
        return "".join("공" if ch == "0" else _SINO_DIGIT_NAMES[int(ch)] for ch in digits)
    value = int(digits)
    if value == 0:
        return "영"
    if following_hangul.startswith("월") and not following_hangul.startswith("월요"):
        if value == 6:
            return "유"
        if value == 10:
            return "시"
    is_sino_counter = any(following_hangul.startswith(c) for c in _SINO_COUNTERS)
    is_native_counter = not is_sino_counter and any(
        following_hangul.startswith(c) for c in _NATIVE_COUNTERS
    )
    if is_native_counter and 1 <= value <= 99:
        if value == 20:
            return "스무"
        tens, ones = divmod(value, 10)
        return _NATIVE_TENS[tens] + _NATIVE_ONES_DET[ones]
    man, rest = divmod(value, 10000)
    parts = []
    if man:
        parts.append("만" if man == 1 else _read_under_10000(man) + "만")
    if rest:
        parts.append(_read_under_10000(rest))
    return "".join(parts)


def _normalize_numeric_punctuation(word: str, next_word: str = "") -> tuple[str, str]:
    nfc = unicodedata.normalize("NFC", word)
    for char in nfc:
        if unicodedata.category(char)[0] in {"L", "N"}:
            if not (
                "\uac00" <= char <= "\ud7a3"
                or "A" <= char <= "Z"
                or "a" <= char <= "z"
                or "0" <= char <= "9"
            ):
                raise AlignmentUncertain("숫자·기호·일부 표기의 발음 위치를 확정하지 못했습니다.")

    nfc = re.sub(
        r"(?<!\d)(0\d{1,2})-(\d{3,4})-(\d{4})(?!\d)",
        lambda m: "".join(
            "공" if ch == "0" else _SINO_DIGIT_NAMES[int(ch)]
            for ch in (m.group(1) + m.group(2) + m.group(3))
        ),
        nfc,
    )
    nfc = re.sub(
        r"(?<![A-Za-z0-9])mp3(?![A-Za-z0-9])",
        "엠피쓰리",
        nfc,
        flags=re.IGNORECASE,
    )
    nfc = re.sub(
        r"(?<![A-Za-z0-9])m4a(?![A-Za-z0-9])",
        "엠포에이",
        nfc,
        flags=re.IGNORECASE,
    )
    nfc = re.sub(r"(?<=\d),(?=\d)", "", nfc)
    nfc = re.sub(r"(?<=\d)(?:°C|℃)", "도", nfc)
    nfc = re.sub(r"(?<=[0-9A-Za-z가-힣])%", "퍼센트", nfc)
    nfc = re.sub(
        r"(\d+)~(\d+)([가-힣]+)",
        lambda m: (
            _number_to_hangul(m.group(1), m.group(3))
            + _number_to_hangul(m.group(2), m.group(3))
            + m.group(3)
        ),
        nfc,
    )
    nfc = re.sub(
        r"(?<=\d)\.(\d+)",
        lambda m: "점" + "".join(_SINO_DIGIT_NAMES[int(c)] for c in m.group(1)),
        nfc,
    )

    next_nfc = unicodedata.normalize("NFC", next_word)
    next_hangul_match = re.match(r"([가-힣]+)", next_nfc)
    next_leading_hangul = next_hangul_match.group(1) if next_hangul_match else ""
    return nfc, next_leading_hangul


def word_to_alignment_hangul(word: str, next_word: str = "") -> str:
    """Convert display word (with optional known English acronyms/numbers) to strict single Hangul."""
    nfc, next_leading_hangul = _normalize_numeric_punctuation(word, next_word)
    matches = list(_SEGMENT_RE.finditer(nfc))
    if not matches:
        raise AlignmentUncertain("숫자·기호·일부 표기의 발음 위치를 확정하지 못했습니다.")

    parts = []
    for idx, match in enumerate(matches):
        token = match.group(0)
        if "\uac00" <= token[0] <= "\ud7a3":
            parts.append(token)
        elif token[0].isdigit():
            following_hangul = ""
            if idx + 1 < len(matches):
                next_seg = matches[idx + 1].group(0)
                if "\uac00" <= next_seg[0] <= "\ud7a3":
                    following_hangul = next_seg
            else:
                following_hangul = next_leading_hangul
            parts.append(_number_to_hangul(token, following_hangul))
        else:
            lower = token.lower()
            if lower in _LOANWORD_READINGS:
                parts.append(_LOANWORD_READINGS[lower])
            elif token.isupper() and 1 <= len(token) <= 6:
                parts.append("".join(_ALPHABET_READINGS[ch] for ch in token))
            else:
                raise AlignmentUncertain(
                    "사전에 없는 영문 표기의 발음 위치를 확정하지 못했습니다. 한글 발음으로 입력해 주세요."
                )

    converted = unicodedata.normalize("NFC", "".join(parts))
    if not converted:
        raise AlignmentUncertain("정렬할 한글 발음을 생성하지 못했습니다.")
    return converted


def generate_word_pronunciation_candidates(
    word: str, next_word: str = ""
) -> WordPronunciationSpec:
    """Generate internal Hangul pronunciation candidates without assuming word vs acronym from case."""
    nfc, next_leading_hangul = _normalize_numeric_punctuation(word, next_word)
    matches = list(_SEGMENT_RE.finditer(nfc))
    if not matches:
        raise AlignmentUncertain("숫자·기호·일부 표기의 발음 위치를 확정하지 못했습니다.")

    segment_options: list[tuple[str, ...]] = []
    has_english = False
    unregistered_english = False

    for idx, match in enumerate(matches):
        token = match.group(0)
        if "\uac00" <= token[0] <= "\ud7a3":
            segment_options.append((token,))
        elif token[0].isdigit():
            following_hangul = ""
            if idx + 1 < len(matches):
                next_seg = matches[idx + 1].group(0)
                if "\uac00" <= next_seg[0] <= "\ud7a3":
                    following_hangul = next_seg
            else:
                following_hangul = next_leading_hangul
            segment_options.append((_number_to_hangul(token, following_hangul),))
        else:
            has_english = True
            lower = token.lower()
            options: list[str] = []
            if lower in _MULTI_LOANWORD_READINGS:
                options.extend(_MULTI_LOANWORD_READINGS[lower])
            elif lower in _LOANWORD_READINGS:
                options.append(_LOANWORD_READINGS[lower])

            # Case-agnostic alphabet reading option for short tokens (1..6 letters)
            if 1 <= len(token) <= 6:
                alpha_reading = "".join(_ALPHABET_READINGS[ch] for ch in token.upper())
                if alpha_reading not in options:
                    options.append(alpha_reading)

            if lower not in _MULTI_LOANWORD_READINGS and lower not in _LOANWORD_READINGS:
                unregistered_english = True
                for hyp in _transliterate_english_to_hangul(token):
                    if hyp not in options:
                        options.append(hyp)

            unique_opts = tuple(dict.fromkeys(opt for opt in options if opt))
            if not unique_opts:
                unregistered_english = True
                unique_opts = ()
            segment_options.append(unique_opts[:4])

    if any(not opts for opts in segment_options):
        return WordPronunciationSpec(
            text=word,
            candidates=(),
            source="unregistered_english",
            has_english=has_english,
        )

    combined = [
        unicodedata.normalize("NFC", "".join(parts))
        for parts in product(*segment_options)
    ]
    unique_candidates = tuple(dict.fromkeys(c for c in combined if c))[:8]
    if unregistered_english:
        source: Literal["exact", "multi_candidate", "unregistered_english"] = "unregistered_english"
    elif len(unique_candidates) > 1:
        source = "multi_candidate"
    else:
        source = "exact"

    return WordPronunciationSpec(
        text=word,
        candidates=unique_candidates,
        source=source,
        has_english=has_english,
    )


def _resolve_vocab_hangul(text: str, vocab: dict[str, int]) -> str:
    """Map rare complex-coda syllables missing from vocab to 7-coda phonetic equivalents."""
    resolved = []
    for char in text:
        if char in vocab:
            resolved.append(char)
            continue
        if "\uac00" <= char <= "\ud7a3":
            code = ord(char) - 0xAC00
            cho = code // 588
            jung = (code % 588) // 28
            jong = code % 28
            rep = _JONGSEONG_REP.get(jong, 0)
            candidates = [rep]
            if rep == 7:
                candidates.append(19)
            if 0 not in candidates:
                candidates.append(0)
            matched = None
            for cand_jong in candidates:
                cand_char = chr(0xAC00 + cho * 588 + jung * 28 + cand_jong)
                if cand_char in vocab:
                    matched = cand_char
                    break
            if matched is None:
                raise AlignmentUncertain("숫자·기호·일부 표기의 발음 위치를 확정하지 못했습니다.")
            resolved.append(matched)
        else:
            raise AlignmentUncertain("숫자·기호·일부 표기의 발음 위치를 확정하지 못했습니다.")
    return "".join(resolved)


def _decode_greedy_char_spans(
    logits, vocab: dict[str, int], pad_id: int, delimiter_id: int | None
) -> list[tuple[str, int, int]]:
    """Collapse CTC argmax emissions into (char, start_frame, end_frame) spans."""
    id_to_token = {idx: tok for tok, idx in vocab.items()}
    arg_tensor = logits.argmax(dim=-1)
    if hasattr(arg_tensor, "detach"):
        arg_tensor = arg_tensor.detach()
    if hasattr(arg_tensor, "cpu"):
        arg_tensor = arg_tensor.cpu()
    arg_arr = arg_tensor.numpy() if hasattr(arg_tensor, "numpy") else np.asarray(arg_tensor)
    arg_ids = np.asarray(arg_arr).reshape(-1).tolist()
    spans: list[tuple[str, int, int]] = []
    prev_id = None
    active_char: str | None = None
    active_start = 0

    for t, raw_id in enumerate(arg_ids):
        tok_id = int(raw_id)
        if tok_id == prev_id:
            continue
        if active_char is not None:
            spans.append((active_char, active_start, t))
            active_char = None
        prev_id = tok_id
        if tok_id == pad_id or (delimiter_id is not None and tok_id == delimiter_id):
            continue
        tok_text = _letters(id_to_token.get(tok_id, ""))
        if tok_text:
            active_char = tok_text
            active_start = t
    if active_char is not None:
        spans.append((active_char, active_start, len(arg_ids)))
    return spans


def _greedy_text_in_window(
    greedy_spans: list[tuple[str, int, int]], start_frame: int, end_frame: int
) -> str:
    return "".join(
        ch for ch, cs, ce in greedy_spans if ce > start_frame and cs < end_frame
    )


def _verify_candidates_in_window(
    candidates: tuple[str, ...],
    log_probs: np.ndarray,
    greedy_spans: list[tuple[str, int, int]],
    win_start: int,
    win_end: int,
    vocab: dict[str, int],
    pad_id: int,
    *,
    is_unregistered: bool,
) -> tuple[str | None, float, tuple[int, int] | None]:
    """Verify pronunciation candidates acoustically inside [win_start, win_end)."""
    if not candidates or win_end <= win_start:
        return None, 0.0, None
    sub_log_probs = log_probs[win_start:win_end]
    greedy_window_text = _greedy_text_in_window(greedy_spans, win_start, win_end)
    if not unicodedata.normalize("NFD", greedy_window_text):
        return None, 0.0, None

    nfd_floor = 0.75 if is_unregistered else 0.68
    conf_floor = 0.65

    scored: list[tuple[float, float, float, str, tuple[int, int]]] = []
    seen_resolved: set[str] = set()
    for raw_candidate in candidates:
        try:
            resolved = _resolve_vocab_hangul(raw_candidate, vocab)
        except AlignmentUncertain:
            continue
        if not resolved or resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        tokens = [vocab[ch] for ch in resolved]
        if len(tokens) > len(sub_log_probs):
            continue
        try:
            parts = ctc_token_spans(sub_log_probs, tokens, pad_id)
        except AlignmentUncertain:
            continue
        probs = np.maximum([p[2] for p in parts], 1e-6)
        ctc_conf = float(np.clip(np.exp(np.mean(np.log(probs))), 0.0, 1.0))

        # Compare NFD Jamo within the actual candidate's detected frame interval too
        span_start = win_start + parts[0][0]
        span_end = win_start + parts[-1][1]
        span_text = _greedy_text_in_window(greedy_spans, span_start, span_end)
        raw_win, phon_win = _nfd_similarity_with_phonetics(resolved, greedy_window_text)
        raw_sp, phon_sp = _nfd_similarity_with_phonetics(resolved, span_text) if span_text else (0.0, 0.0)
        raw_sim = max(raw_win, raw_sp)
        phon_sim = max(phon_win, phon_sp)
        raw_floor = 0.60 if is_unregistered else 0.50
        nfd_sim = float(np.clip(max(raw_sim, phon_sim) if raw_sim >= raw_floor else raw_sim, 0.0, 1.0))
        combined = float(np.clip(0.5 * nfd_sim + 0.5 * ctc_conf, 0.0, 1.0))
        scored.append((combined, nfd_sim, ctc_conf, resolved, (span_start, span_end)))

    if not scored:
        return None, 0.0, None
    scored.sort(reverse=True, key=lambda item: item[0])
    best_combined, best_nfd, best_conf, best_hangul, best_span = scored[0]
    if best_nfd < nfd_floor or best_conf < conf_floor:
        return None, 0.0, None

    if len(scored) >= 2:
        sec_combined, sec_nfd, sec_conf, _, _ = scored[1]
        if sec_nfd >= 0.65 and sec_conf >= 0.60 and (best_combined - sec_combined) < 0.08:
            return None, 0.0, None

    return best_hangul, best_conf, best_span


def configured_alignment_backend(path: Path | None = None) -> str:
    raw = (
        os.environ.get("UPSIST_ALIGNMENT_BACKEND", "auto")
        .strip()
        .lower()
        .replace("-", "_")
    )
    if raw in {"qwen3", "qwen3_forced_aligner"}:
        return "qwen3_forced_aligner"
    if raw in {"ctc", "wav2vec2", "wav2vec2_ctc"}:
        return "wav2vec2_ctc"
    if raw in {"", "auto"}:
        if path is not None:
            cfg_path = Path(path) / "config.json"
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    cfg = None
                if isinstance(cfg, dict):
                    raw_mt = cfg.get("model_type")
                    model_type = raw_mt.lower() if isinstance(raw_mt, str) else ""
                    if (
                        "qwen3" in model_type
                        or "forced_aligner" in model_type
                        or "timestamp_token_id" in cfg
                    ):
                        return "qwen3_forced_aligner"
        return "wav2vec2_ctc"
    raise AlignmentUncertain("지원하지 않는 정렬 백엔드 설정입니다.")


def _load_qwen3_model_from_pretrained(auto_model_cls, path: Path, target_dtype):
    try:
        return auto_model_cls.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=target_dtype,
        )
    except TypeError:
        return auto_model_cls.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            torch_dtype=target_dtype,
        )


def load_alignment():
    global _loaded_alignment
    path = Path(os.environ["UPSIST_ALIGNMENT_MODEL_PATH"]).resolve()
    revision = (path / "upsist-model-revision.txt").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise AlignmentUncertain("정렬 모델의 고정 리비전을 확인해 주세요.")
    has_safetensors = (
        (path / "model.safetensors").is_file()
        or (path / "model.safetensors.index.json").is_file()
    )
    if not has_safetensors:
        raise AlignmentUncertain("정렬 모델의 safetensors 파일을 찾지 못했습니다.")
    requested_device = (
        os.environ.get("UPSIST_ALIGNMENT_DEVICE", "auto").strip().lower() or "auto"
    )
    backend = configured_alignment_backend(path)
    key = (path, revision, requested_device, backend)
    if _loaded_alignment is None or _loaded_alignment[0] != key:
        import torch

        use_cuda = (
            requested_device in {"auto", "cuda"}
            and hasattr(torch, "cuda")
            and callable(getattr(torch.cuda, "is_available", None))
            and torch.cuda.is_available()
        )
        if backend == "qwen3_forced_aligner":
            from transformers import AutoModelForTokenClassification, AutoProcessor

            processor = AutoProcessor.from_pretrained(
                path, local_files_only=True, trust_remote_code=False,
            )
            model = None
            if use_cuda:
                try:
                    model = _load_qwen3_model_from_pretrained(
                        AutoModelForTokenClassification, path, torch.float16,
                    ).to("cuda").eval()
                except RuntimeError:
                    model = None
            if model is None:
                model = _load_qwen3_model_from_pretrained(
                    AutoModelForTokenClassification, path, torch.float32,
                ).to("cpu").eval()
        else:
            from transformers import AutoProcessor, Wav2Vec2ForCTC

            processor = AutoProcessor.from_pretrained(
                path, local_files_only=True, trust_remote_code=False,
            )
            model = None
            if use_cuda:
                try:
                    model = Wav2Vec2ForCTC.from_pretrained(
                        path, local_files_only=True, use_safetensors=True,
                        trust_remote_code=False, dtype=torch.float16,
                    ).to("cuda").eval()
                except RuntimeError:
                    model = None
            if model is None:
                model = Wav2Vec2ForCTC.from_pretrained(
                    path, local_files_only=True, use_safetensors=True,
                    trust_remote_code=False, dtype=torch.float32,
                ).to("cpu").eval()
        _loaded_alignment = key, processor, model
    return _loaded_alignment


def _compute_speech_rms_10ms(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute 10ms-hop RMS on >60Hz high-pass filtered waveform for word boundary refinement."""
    samples = np.asarray(y, dtype=np.float64)
    if samples.size < 32:
        return np.zeros(0, dtype=np.float64)
    samples = samples - float(np.mean(samples))
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, 60.0 / (sr / 2.0), btype="highpass", output="sos")
    filtered = sosfiltfilt(sos, samples)
    hop = int(round(0.01 * sr))
    win_len = int(round(0.025 * sr))
    half = win_len // 2
    window = np.hanning(win_len)
    win_norm = float(np.sum(window * window))
    n_frames = len(filtered) // hop + 1
    rms = np.zeros(n_frames, dtype=np.float64)
    for k in range(n_frames):
        center = k * hop
        s0 = max(0, center - half)
        s1 = min(len(filtered), center - half + win_len)
        seg = filtered[s0:s1]
        if seg.size == 0:
            continue
        w0 = s0 - (center - half)
        w1 = w0 + seg.size
        w_slice = window[w0:w1]
        norm = float(np.sum(w_slice * w_slice)) if win_norm > 0 else float(seg.size)
        if norm > 0:
            rms[k] = math.sqrt(float(np.sum((seg * w_slice) ** 2)) / norm)
    return rms


def _delimiter_frame_times(
    log_probs: np.ndarray,
    delimiter: int | None,
    stride: int,
    offset: float,
    sr: int = 16000,
) -> list[float]:
    if delimiter is None or not (0 <= delimiter < log_probs.shape[1]):
        return []
    delim_probs = np.exp(log_probs[:, delimiter])
    indices = np.flatnonzero(delim_probs >= 0.45)
    return [float((int(t) * stride + offset) / sr) for t in indices]


def _refine_word_spans_with_acoustics(
    y: np.ndarray,
    raw_bounds: list[tuple[float, float] | None],
    word_statuses: list[str],
    delimiter_times: list[float],
    duration: float,
    sr: int = 16000,
    *,
    notes_out: list[str | None] | None = None,
) -> list[tuple[float, float] | None]:
    """Expand CTC spike spans to actual acoustic speech energy without crossing valleys/neighbors."""
    if notes_out is not None:
        notes_out[:] = [None] * len(raw_bounds)
    rms = _compute_speech_rms_10ms(y, sr=sr)
    if rms.size < 3:
        return list(raw_bounds)
    speech_ref = float(np.percentile(rms, 90))
    if speech_ref < 0.004:
        return list(raw_bounds)
    noise_floor = float(np.percentile(rms, 15))
    energy_thresh = max(0.004, noise_floor * 2.2, speech_ref * 0.14)
    hop_sec = 0.01
    n_rms = len(rms)

    refined: list[tuple[float, float] | None] = list(raw_bounds)
    for i, raw in enumerate(raw_bounds):
        if raw is None or word_statuses[i] != "aligned":
            continue
        raw_s, raw_e = raw
        k0 = max(0, min(n_rms - 1, int(round(raw_s / hop_sec))))
        k1 = max(k0, min(n_rms - 1, int(round(raw_e / hop_sec))))

        left_uncertain = i > 0 and word_statuses[i - 1] != "aligned"
        if left_uncertain:
            left_limit = max(0.0, raw_s - 0.04)
            prev_aligned = next(
                (
                    (refined[j] if refined[j] is not None else raw_bounds[j])
                    for j in range(i - 1, -1, -1)
                    if word_statuses[j] == "aligned"
                    and (refined[j] is not None or raw_bounds[j] is not None)
                ),
                None,
            )
            if prev_aligned is not None:
                left_limit = max(left_limit, prev_aligned[1])
            for dt in delimiter_times:
                if left_limit <= dt <= raw_s:
                    left_limit = max(left_limit, dt)
        else:
            left_limit = max(0.0, raw_s - 0.08)
            prev_raw = next((raw_bounds[j] for j in range(i - 1, -1, -1) if raw_bounds[j] is not None), None)
            if prev_raw is not None:
                prev_e = prev_raw[1]
                left_limit = max(left_limit, prev_e)
                if i > 0 and refined[i - 1] is not None:
                    left_limit = max(left_limit, refined[i - 1][1])
                for dt in delimiter_times:
                    if prev_e <= dt <= raw_s:
                        left_limit = max(left_limit, dt)
                va = max(0, min(n_rms - 1, int(math.ceil(prev_e / hop_sec))))
                vb = max(va, min(n_rms - 1, int(math.floor(raw_s / hop_sec))))
                if vb > va:
                    valley_k = va + int(np.argmin(rms[va : vb + 1]))
                    split_t = min(raw_s, max(prev_e, valley_k * hop_sec))
                else:
                    split_t = 0.5 * (prev_e + raw_s)
                left_limit = max(left_limit, split_t)
        left_limit = min(raw_s, left_limit)

        right_uncertain = i + 1 < len(word_statuses) and word_statuses[i + 1] != "aligned"
        if right_uncertain:
            right_limit = min(duration, raw_e + 0.08)
            next_aligned = next(
                (
                    raw_bounds[j]
                    for j in range(i + 1, len(raw_bounds))
                    if word_statuses[j] == "aligned" and raw_bounds[j] is not None
                ),
                None,
            )
            if next_aligned is not None:
                right_limit = min(right_limit, next_aligned[0])
            for dt in delimiter_times:
                if raw_e <= dt <= right_limit:
                    right_limit = min(right_limit, dt)
        else:
            right_limit = min(duration, raw_e + 0.16)
            next_raw = next(
                (raw_bounds[j] for j in range(i + 1, len(raw_bounds)) if raw_bounds[j] is not None),
                None,
            )
            if next_raw is not None:
                next_s = next_raw[0]
                right_limit = min(right_limit, next_s)
                for dt in delimiter_times:
                    if raw_e <= dt <= next_s:
                        right_limit = min(right_limit, dt)
                va = max(0, min(n_rms - 1, int(math.ceil(raw_e / hop_sec))))
                vb = max(va, min(n_rms - 1, int(math.floor(next_s / hop_sec))))
                if vb > va:
                    valley_k = va + int(np.argmin(rms[va : vb + 1]))
                    split_t = min(next_s, max(raw_e, valley_k * hop_sec))
                else:
                    split_t = 0.5 * (raw_e + next_s)
                right_limit = min(right_limit, split_t)
        right_limit = max(raw_e, right_limit)

        local_peak = float(np.max(rms[k0 : k1 + 1]))
        recovered_vowel = False
        if local_peak < energy_thresh:
            if (raw_e - raw_s) <= 0.045:
                k_next1 = k1 + 1
                k_next2 = k1 + 2
                delim_blocks_k1 = any(
                    raw_e - 0.005 <= dt <= (k_next1 + 1) * hop_sec for dt in delimiter_times
                )
                delim_blocks_k2 = any(
                    raw_e - 0.005 <= dt <= (k_next2 + 1) * hop_sec for dt in delimiter_times
                )
                can_k1 = (
                    not delim_blocks_k1
                    and k_next1 < n_rms
                    and (k_next1 + 1) * hop_sec <= right_limit + 1e-6
                )
                can_k2 = (
                    not delim_blocks_k2
                    and k_next2 < n_rms
                    and (k_next2 + 1) * hop_sec <= right_limit + 1e-6
                )
                if can_k1 and rms[k_next1] >= energy_thresh and rms[k_next1] > rms[k1]:
                    k1 = k_next1
                    local_peak = float(rms[k1])
                    recovered_vowel = True
                elif (
                    can_k1
                    and can_k2
                    and rms[k_next1] > rms[k1]
                    and rms[k_next2] >= energy_thresh
                    and rms[k_next2] >= rms[k_next1]
                ):
                    k1 = k_next2
                    local_peak = float(rms[k1])
                    recovered_vowel = True
            if not recovered_vowel:
                if notes_out is not None:
                    notes_out[i] = "unchanged_low_energy"
                continue

        step_thresh = max(energy_thresh, local_peak * 0.20)
        new_s = raw_s
        min_seen = float(rms[k0])
        k_left = k0
        stop_left = None
        while k_left - 1 >= 0 and (k_left - 1) * hop_sec >= left_limit - 1e-6:
            nxt = float(rms[k_left - 1])
            if nxt < step_thresh:
                stop_left = "energy_drop"
                break
            valley_ratio = 0.50 if left_uncertain else 0.35
            if min_seen < local_peak * valley_ratio and nxt > min_seen * 1.15:
                stop_left = "valley"
                break
            min_seen = min(min_seen, nxt)
            k_left -= 1
            new_s = max(left_limit, min(raw_s, k_left * hop_sec))

        new_e = min(right_limit, max(raw_e, (k1 + 1) * hop_sec)) if recovered_vowel else raw_e
        min_seen = float(rms[k1])
        k_right = k1
        stop_right = None
        while k_right + 1 < n_rms and (k_right + 2) * hop_sec <= right_limit + 1e-6:
            nxt = float(rms[k_right + 1])
            if nxt < step_thresh:
                stop_right = "energy_drop"
                break
            valley_ratio = 0.50 if right_uncertain else 0.35
            if min_seen < local_peak * valley_ratio and nxt > min_seen * 1.15:
                stop_right = "valley"
                break
            min_seen = min(min_seen, nxt)
            k_right += 1
            new_e = min(right_limit, max(raw_e, (k_right + 1) * hop_sec))

        # Block expansion into uncertain neighbors unless acoustic separation is observed
        blocked_continuous = False
        if left_uncertain and new_s < raw_s - 1e-4:
            has_left_delim = any(new_s - 0.015 <= dt <= raw_s + 0.005 for dt in delimiter_times)
            has_left_drop_ahead = (
                (k_left - 1 >= 0 and float(rms[k_left - 1]) < step_thresh)
                or (k_left - 2 >= 0 and float(rms[k_left - 2]) < step_thresh)
            )
            if stop_left not in ("energy_drop", "valley") and not has_left_delim and not has_left_drop_ahead:
                new_s = raw_s
                blocked_continuous = True

        if right_uncertain and new_e > raw_e + 1e-4:
            has_right_delim = any(raw_e - 0.005 <= dt <= new_e + 0.015 for dt in delimiter_times)
            has_right_drop_ahead = (
                (k_right + 1 < n_rms and float(rms[k_right + 1]) < step_thresh)
                or (k_right + 2 < n_rms and float(rms[k_right + 2]) < step_thresh)
            )
            if stop_right not in ("energy_drop", "valley") and not has_right_delim and not has_right_drop_ahead:
                new_e = raw_e
                if recovered_vowel:
                    new_s = raw_s
                    recovered_vowel = False
                blocked_continuous = True

        refined[i] = (new_s, max(new_s, new_e))
        if notes_out is not None:
            if recovered_vowel:
                notes_out[i] = "recovered_vowel_onset"
            elif blocked_continuous and new_s >= raw_s - 1e-4 and new_e <= raw_e + 1e-4:
                notes_out[i] = "blocked_continuous_uncertain"
            elif blocked_continuous:
                notes_out[i] = "expanded_blocked_continuous_uncertain"
            elif new_s < raw_s - 1e-4 or new_e > raw_e + 1e-4:
                notes_out[i] = (
                    "expanded_bounded_uncertain" if (left_uncertain or right_uncertain) else "expanded"
                )
            elif any(abs(dt - raw_e) <= 0.015 or abs(dt - raw_s) <= 0.015 for dt in delimiter_times):
                notes_out[i] = "unchanged_bounded_delimiter"
            elif stop_left == "valley" or stop_right == "valley":
                notes_out[i] = "unchanged_bounded_valley"
            else:
                notes_out[i] = "unchanged_tight_bound"

    prev_end = 0.0
    for i, item in enumerate(refined):
        if item is None:
            continue
        raw = raw_bounds[i]
        s, e = item
        s = max(prev_end, min(s, duration - 0.005))
        e = min(duration, max(e, s))
        if e <= s and raw is not None:
            s = max(prev_end, min(raw[0], duration - 0.005))
            e = min(duration, raw[1])
        refined[i] = (s, e)
        if e > s:
            prev_end = e
    return refined


def _evaluate_aligned_word(
    expected_hangul: str,
    f_start: int,
    f_end: int,
    confidence: float,
    greedy_spans: list[tuple[str, int, int]],
    n_frames: int,
    spec: WordPronunciationSpec,
) -> tuple[bool, float, float, str, str]:
    """Validate an aligned word span consistently across exact and partial paths."""
    expected_nfd = unicodedata.normalize("NFD", expected_hangul)
    greedy_exact_raw = _greedy_text_in_window(greedy_spans, f_start, f_end)
    greedy_exact = unicodedata.normalize("NFD", greedy_exact_raw)
    raw_exact, phon_exact = _nfd_similarity_with_phonetics(expected_hangul, greedy_exact_raw)
    if len(expected_hangul) <= 2:
        greedy_pad_raw = _greedy_text_in_window(
            greedy_spans, max(0, f_start - 1), min(n_frames, f_end + 1)
        )
        raw_pad, phon_pad = _nfd_similarity_with_phonetics(expected_hangul, greedy_pad_raw)
        raw_local_sim = max(raw_exact, raw_pad)
        phon_local_sim = max(phon_exact, phon_pad)
    else:
        raw_local_sim = raw_exact
        phon_local_sim = phon_exact
    raw_local_sim = float(np.clip(raw_local_sim, 0.0, 1.0))
    phon_local_sim = float(np.clip(phon_local_sim, 0.0, 1.0))
    raw_floor = 0.60 if spec.source == "unregistered_english" else 0.50
    effective_sim = (
        max(raw_local_sim, phon_local_sim) if raw_local_sim >= raw_floor else raw_local_sim
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    min_sim = (
        0.75
        if spec.source == "unregistered_english"
        else (0.70 if len(expected_hangul) >= 3 else 0.62)
    )
    bleed_detected = bool(
        greedy_exact and len(greedy_exact) > len(expected_nfd) * 1.45 + 3
    )

    if confidence < 0.65:
        return (
            False,
            raw_local_sim,
            phon_local_sim,
            "align_low_confidence",
            f"정렬 음향 점수({confidence:.2f})가 기준(0.65) 미만입니다.",
        )
    if bleed_detected:
        return (
            False,
            raw_local_sim,
            phon_local_sim,
            "align_boundary_bleed",
            "인접 음절·구간 혼입이 감지되어 위치를 확정하지 않았습니다.",
        )
    if effective_sim < min_sim:
        return (
            False,
            raw_local_sim,
            phon_local_sim,
            "align_local_mismatch",
            f"국소 발음 유사도(원본 {raw_local_sim:.2f} / 음운 {phon_local_sim:.2f})가 기준({min_sim:.2f}) 미만입니다.",
        )
    return (
        True,
        raw_local_sim,
        phon_local_sim,
        "aligned_ok",
        "음향 프레임 및 국소 발음 검증을 통과했습니다.",
    )


def _count_safe_independent_anchors(
    result: list[AlignedWord],
    raw_bounds: list[tuple[float, float] | None] | None = None,
) -> int:
    """Count aligned words strong and wide enough to survive raw-anchored 40ms guards."""
    count = 0
    for i, w in enumerate(result):
        if w.status != "aligned" or w.start is None or w.end is None:
            continue
        if w.confidence < 0.70:
            continue
        dur = w.end - w.start
        if dur < 0.08:
            continue
        left_unc = i > 0 and result[i - 1].status == "uncertain"
        right_unc = i + 1 < len(result) and result[i + 1].status == "uncertain"
        raw_b = raw_bounds[i] if raw_bounds and i < len(raw_bounds) else None
        anchor_s = max(w.start, raw_b[0]) if (left_unc and raw_b is not None) else w.start
        anchor_e = min(w.end, raw_b[1]) if (right_unc and raw_b is not None) else w.end
        guarded_interior = (anchor_e - (0.04 if right_unc else 0.0)) - (
            anchor_s + (0.04 if left_unc else 0.0)
        )
        if guarded_interior < 0.04:
            continue
        count += 1
    return count


def _run_exact_fast_path(
    y: np.ndarray,
    words: list[str],
    specs: list[WordPronunciationSpec],
    vocab: dict[str, int],
    delimiter: int | None,
    pad_id: int,
    log_probs: np.ndarray,
    logits,
    processor,
    stride: int,
    offset: float,
    duration: float,
    base: dict,
) -> AlignmentAnalysis:
    tokens, owners, pronunciations = [], [], []
    for index, spec in enumerate(specs):
        clean = _resolve_vocab_hangul(spec.candidates[0], vocab)
        pronunciations.append(clean)
        if tokens:
            if delimiter is None:
                raise AlignmentUncertain("어절 구분 토큰이 없는 모델입니다.")
            tokens.append(delimiter)
            owners.append(None)
        tokens.extend(vocab[char] for char in clean)
        owners.extend([index] * len(clean))
    if len(tokens) > 600:
        raise AlignmentUncertain("정렬할 글자가 너무 많습니다. 짧게 나눠 주세요.")

    arg_ids = logits.argmax(dim=-1)
    if hasattr(arg_ids, "detach"):
        arg_ids = arg_ids.detach()
    if hasattr(arg_ids, "cpu"):
        arg_ids = arg_ids.cpu()
    arg_arr = arg_ids.numpy() if hasattr(arg_ids, "numpy") else np.asarray(arg_ids)
    greedy = processor.batch_decode(np.asarray(arg_arr)[None])[0]
    raw_global_sim, phon_global_sim, effective_global_sim, global_diag = _compare_nfd_pronunciations(
        "".join(pronunciations), _letters(greedy)
    )
    if effective_global_sim < 0.65:
        diag_words = [
            AlignmentWordDiagnostic(
                word_id=f"w{index}",
                text=word,
                status="uncertain",
                raw_confidence=None,
                local_similarity=None,
                phonetic_local_similarity=None,
                diagnostic_code="align_transcript_mismatch",
                diagnostic_note=(
                    f"전체 발음 유사도(원본 {raw_global_sim:.2f} / 음운 정규화 {phon_global_sim:.2f})"
                    "가 기준(0.65) 미만입니다."
                ),
            )
            for index, word in enumerate(words)
        ]
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            words=[],
            diagnostic_words=diag_words,
            global_similarity=round(raw_global_sim, 4),
            global_diagnostics=global_diag,
            reason="받아쓴 원문과 실제 발음이 맞는지 확인해 주세요.",
        )

    n_frames = len(log_probs)
    greedy_spans = _decode_greedy_char_spans(logits, vocab, pad_id, delimiter)
    spans = ctc_token_spans(log_probs, tokens, pad_id)
    delim_times = _delimiter_frame_times(log_probs, delimiter, stride, offset)

    evaluations: list[tuple[int, int, float, bool, float, float, str, str, float, float]] = []
    raw_bounds: list[tuple[float, float] | None] = []
    word_statuses: list[str] = []
    for index, spec in enumerate(specs):
        parts = [span for span, owner in zip(spans, owners) if owner == index]
        probs = np.maximum([s[2] for s in parts], 1e-6)
        raw_conf = float(np.clip(np.exp(np.mean(np.log(probs))), 0.0, 1.0))
        f_start = parts[0][0]
        f_end = parts[-1][1]
        raw_s = max(0.0, min((f_start * stride + offset) / 16000, max(0.0, duration - 0.005)))
        raw_e = min(duration, (f_end * stride + offset) / 16000)
        is_valid, raw_local_sim, phon_local_sim, diag_code, diag_note = _evaluate_aligned_word(
            pronunciations[index], f_start, f_end, raw_conf, greedy_spans, n_frames, spec
        )
        if raw_e <= raw_s:
            is_valid = False
            diag_code = "align_empty_span"
            diag_note = "녹음 끝부분 어절 경계를 안정적으로 확정하지 못했습니다."
        evaluations.append(
            (
                f_start,
                f_end,
                raw_conf,
                is_valid,
                raw_local_sim,
                phon_local_sim,
                diag_code,
                diag_note,
                raw_s,
                raw_e,
            )
        )
        if is_valid:
            raw_bounds.append((raw_s, raw_e))
            word_statuses.append("aligned")
        else:
            raw_bounds.append(None)
            word_statuses.append("uncertain")

    boundary_notes: list[str | None] = []
    refined_bounds = _refine_word_spans_with_acoustics(
        y, raw_bounds, word_statuses, delim_times, duration, notes_out=boundary_notes
    )

    result: list[AlignedWord] = []
    diag_words: list[AlignmentWordDiagnostic] = []
    previous_end = 0.0
    for index, word in enumerate(words):
        (
            _fs,
            _fe,
            raw_conf,
            is_valid,
            raw_local_sim,
            phon_local_sim,
            diag_code,
            diag_note,
            raw_s,
            raw_e,
        ) = evaluations[index]
        raw_span_valid = raw_e > raw_s >= 0.0
        b_note = boundary_notes[index] if index < len(boundary_notes) else None
        bound = refined_bounds[index]
        if not is_valid or bound is None or bound[1] <= bound[0]:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code=diag_code,
                    diagnostic_note=diag_note,
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    raw_start=raw_s if raw_span_valid else None,
                    raw_end=raw_e if raw_span_valid else None,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code=diag_code,
                    diagnostic_note=diag_note,
                    boundary_note=b_note,
                )
            )
            continue
        start = max(previous_end, bound[0])
        end = min(duration, bound[1])
        if end <= start:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code="align_end_bound_overlap",
                    diagnostic_note="녹음 끝부분 어절 경계가 인접 구간과 겹쳐 미확인 처리했습니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    raw_start=raw_s if raw_span_valid else None,
                    raw_end=raw_e if raw_span_valid else None,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code="align_end_bound_overlap",
                    diagnostic_note="녹음 끝부분 어절 경계가 인접 구간과 겹쳐 미확인 처리했습니다.",
                    boundary_note=b_note,
                )
            )
            continue
        previous_end = end
        result.append(
            AlignedWord(
                id=f"w{index}",
                text=word,
                status="aligned",
                start=start,
                end=end,
                confidence=raw_conf,
                raw_confidence=raw_conf,
                local_similarity=raw_local_sim,
                phonetic_local_similarity=phon_local_sim,
                diagnostic_code=diag_code,
                diagnostic_note=diag_note,
            )
        )
        diag_words.append(
            AlignmentWordDiagnostic(
                word_id=f"w{index}",
                text=word,
                status="aligned",
                start=start,
                end=end,
                raw_start=raw_s if raw_span_valid else None,
                raw_end=raw_e if raw_span_valid else None,
                raw_confidence=raw_conf,
                local_similarity=raw_local_sim,
                phonetic_local_similarity=phon_local_sim,
                diagnostic_code=diag_code,
                diagnostic_note=diag_note,
                boundary_note=b_note,
            )
        )

    aligned_count = sum(1 for w in result if w.status == "aligned")
    min_required = len(words) if len(words) <= 1 else max(1, math.ceil(len(words) * 0.5))
    if aligned_count == 0 or aligned_count < min_required:
        safe_anchors = _count_safe_independent_anchors(result, raw_bounds)
        if aligned_count > 0 and safe_anchors >= 2:
            return AlignmentAnalysis(
                **base,
                status="partial",
                words=result,
                diagnostic_words=diag_words,
                global_similarity=round(raw_global_sim, 4),
                global_diagnostics=global_diag,
                reason="일부 구간의 발음 위치를 확인하지 못해 확인된 어절만 안전하게 분리하고 미확인 구간은 원본을 유지해요.",
            )
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            words=[],
            diagnostic_words=diag_words,
            global_similarity=round(raw_global_sim, 4),
            global_diagnostics=global_diag,
            reason="어절별 발음 위치 검증을 통과한 구간이 부족해 자동 억양을 적용하지 않았어요.",
        )
    if aligned_count == len(words):
        return AlignmentAnalysis(
            **base,
            status="candidate",
            words=result,
            diagnostic_words=diag_words,
            global_similarity=round(raw_global_sim, 4),
            global_diagnostics=global_diag,
            reason="음향 프레임 기준 어절 위치입니다. 신뢰도가 충분한 어절만 억양 조정 후보로 사용합니다.",
        )
    return AlignmentAnalysis(
        **base,
        status="partial",
        words=result,
        diagnostic_words=diag_words,
        global_similarity=round(raw_global_sim, 4),
        global_diagnostics=global_diag,
        reason="일부 구간의 발음 위치를 확인하지 못해 해당 구간은 원본을 유지해요.",
    )


def _run_partial_verified_path(
    y: np.ndarray,
    words: list[str],
    specs: list[WordPronunciationSpec],
    vocab: dict[str, int],
    delimiter: int | None,
    pad_id: int,
    log_probs: np.ndarray,
    logits,
    stride: int,
    offset: float,
    duration: float,
    base: dict,
) -> AlignmentAnalysis:
    n_frames = len(log_probs)
    greedy_spans = _decode_greedy_char_spans(logits, vocab, pad_id, delimiter)

    # Pass 1: anchor exact Korean/numeric words and isolate non-exact words as WILDCARDs.
    anchor_items: list[int] = []
    anchor_owners: list[int | None] = []
    exact_hangul: dict[int, str] = {}
    for index, spec in enumerate(specs):
        if anchor_items and delimiter is not None:
            anchor_items.append(delimiter)
            anchor_owners.append(None)
        if spec.source == "exact":
            clean = _resolve_vocab_hangul(spec.candidates[0], vocab)
            exact_hangul[index] = clean
            anchor_items.extend(vocab[ch] for ch in clean)
            anchor_owners.extend([index] * len(clean))
        else:
            anchor_items.append(WILDCARD_TOKEN)
            anchor_owners.append(index)

    if len(anchor_items) > 600:
        raise AlignmentUncertain("정렬할 글자가 너무 많습니다. 짧게 나눠 주세요.")

    anchor_spans = ctc_token_spans_with_wildcards(
        log_probs, anchor_items, pad_id, wildcard_penalty=0.35
    )

    word_frame_bounds: dict[int, tuple[int, int]] = {}
    for index in range(len(words)):
        parts = [span for span, owner in zip(anchor_spans, anchor_owners) if owner == index]
        if parts:
            word_frame_bounds[index] = (parts[0][0], parts[-1][1])

    # Pass 2: acoustically verify each non-exact word in its bounded window.
    confirmed_hangul: dict[int, str] = dict(exact_hangul)
    confirmed_bounds: dict[int, tuple[int, int]] = {
        i: word_frame_bounds[i] for i in exact_hangul if i in word_frame_bounds
    }
    for index, spec in enumerate(specs):
        if spec.source == "exact" or not spec.candidates or index not in word_frame_bounds:
            continue
        raw_s, raw_e = word_frame_bounds[index]
        left_bound = 0
        for prev_i in range(index - 1, -1, -1):
            if prev_i in confirmed_bounds:
                left_bound = confirmed_bounds[prev_i][1]
                break
        right_bound = n_frames
        for next_i in range(index + 1, len(words)):
            if specs[next_i].source == "exact" and next_i in word_frame_bounds:
                right_bound = word_frame_bounds[next_i][0]
                break
        # Expand to [left_bound, right_bound) when adjacent non-exact words lack an exact anchor
        has_left_exact = index > 0 and specs[index - 1].source == "exact"
        has_right_exact = index + 1 < len(words) and specs[index + 1].source == "exact"
        win_start = max(left_bound, raw_s - 2) if has_left_exact else left_bound
        win_end = min(right_bound, raw_e + 2) if has_right_exact else right_bound
        chosen, _conf, chosen_span = _verify_candidates_in_window(
            spec.candidates,
            log_probs,
            greedy_spans,
            win_start,
            win_end,
            vocab,
            pad_id,
            is_unregistered=(spec.source == "unregistered_english"),
        )
        if chosen is not None and chosen_span is not None:
            confirmed_hangul[index] = chosen
            confirmed_bounds[index] = chosen_span

    # Pass 3: final alignment keeping unverified words as WILDCARD placeholders.
    final_items: list[int] = []
    final_owners: list[int | None] = []
    for index in range(len(words)):
        if final_items and delimiter is not None:
            final_items.append(delimiter)
            final_owners.append(None)
        if index in confirmed_hangul:
            hangul = confirmed_hangul[index]
            final_items.extend(vocab[ch] for ch in hangul)
            final_owners.extend([index] * len(hangul))
        else:
            final_items.append(WILDCARD_TOKEN)
            final_owners.append(index)

    if len(final_items) > 600:
        raise AlignmentUncertain("정렬할 글자가 너무 많습니다. 짧게 나눠 주세요.")

    final_spans = ctc_token_spans_with_wildcards(
        log_probs, final_items, pad_id, wildcard_penalty=0.35
    )
    delim_times = _delimiter_frame_times(log_probs, delimiter, stride, offset)

    evaluations: list[tuple[float | None, bool, float | None, float | None, str, str, float | None, float | None]] = []
    raw_bounds: list[tuple[float, float] | None] = []
    word_statuses: list[str] = []

    for index, (_word, spec) in enumerate(zip(words, specs)):
        if index not in confirmed_hangul:
            evaluations.append(
                (None, False, None, None, "align_unconfirmed_candidate", "발음 후보를 음향에서 확인하지 못했습니다.", None, None)
            )
            raw_bounds.append(None)
            word_statuses.append("uncertain")
            continue

        parts = [span for span, owner in zip(final_spans, final_owners) if owner == index]
        probs = np.maximum([s[2] for s in parts], 1e-6)
        raw_conf = float(np.clip(np.exp(np.mean(np.log(probs))), 0.0, 1.0))
        f_start = parts[0][0]
        f_end = parts[-1][1]
        expected_word = confirmed_hangul[index]
        is_valid, raw_local_sim, phon_local_sim, diag_code, diag_note = _evaluate_aligned_word(
            expected_word, f_start, f_end, raw_conf, greedy_spans, n_frames, spec
        )
        raw_s = max(0.0, min((f_start * stride + offset) / 16000, max(0.0, duration - 0.005)))
        raw_e = min(duration, (f_end * stride + offset) / 16000)
        if raw_e <= raw_s:
            is_valid = False
            diag_code = "align_empty_span"
            diag_note = "녹음 끝부분 어절 경계를 안정적으로 확정하지 못했습니다."
        raw_span_ok = raw_e > raw_s >= 0.0
        evaluations.append(
            (
                raw_conf,
                is_valid,
                raw_local_sim,
                phon_local_sim,
                diag_code,
                diag_note,
                raw_s if raw_span_ok else None,
                raw_e if raw_span_ok else None,
            )
        )
        if is_valid:
            raw_bounds.append((raw_s, raw_e))
            word_statuses.append("aligned")
        else:
            raw_bounds.append(None)
            word_statuses.append("uncertain")

    boundary_notes: list[str | None] = []
    refined_bounds = _refine_word_spans_with_acoustics(
        y, raw_bounds, word_statuses, delim_times, duration, notes_out=boundary_notes
    )

    result: list[AlignedWord] = []
    diag_words: list[AlignmentWordDiagnostic] = []
    previous_end = 0.0
    for index, word in enumerate(words):
        raw_conf, is_valid, raw_local_sim, phon_local_sim, diag_code, diag_note, raw_s, raw_e = evaluations[index]
        b_note = boundary_notes[index] if index < len(boundary_notes) else None
        bound = refined_bounds[index]
        if not is_valid or bound is None or bound[1] <= bound[0]:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code=diag_code,
                    diagnostic_note=diag_note,
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    raw_start=raw_s,
                    raw_end=raw_e,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code=diag_code,
                    diagnostic_note=diag_note,
                    boundary_note=b_note,
                )
            )
            continue

        start = max(previous_end, bound[0])
        end = min(duration, bound[1])
        if end <= start:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code="align_end_bound_overlap",
                    diagnostic_note="녹음 끝부분 어절 경계가 인접 구간과 겹쳐 미확인 처리했습니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    raw_start=raw_s,
                    raw_end=raw_e,
                    raw_confidence=raw_conf,
                    local_similarity=raw_local_sim,
                    phonetic_local_similarity=phon_local_sim,
                    diagnostic_code="align_end_bound_overlap",
                    diagnostic_note="녹음 끝부분 어절 경계가 인접 구간과 겹쳐 미확인 처리했습니다.",
                    boundary_note=b_note,
                )
            )
            continue

        previous_end = end
        aligned_conf = float(raw_conf if raw_conf is not None else 0.0)
        result.append(
            AlignedWord(
                id=f"w{index}",
                text=word,
                status="aligned",
                start=start,
                end=end,
                confidence=aligned_conf,
                raw_confidence=raw_conf,
                local_similarity=raw_local_sim,
                phonetic_local_similarity=phon_local_sim,
                diagnostic_code=diag_code,
                diagnostic_note=diag_note,
            )
        )
        diag_words.append(
            AlignmentWordDiagnostic(
                word_id=f"w{index}",
                text=word,
                status="aligned",
                start=start,
                end=end,
                raw_start=raw_s,
                raw_end=raw_e,
                raw_confidence=raw_conf,
                local_similarity=raw_local_sim,
                phonetic_local_similarity=phon_local_sim,
                diagnostic_code=diag_code,
                diagnostic_note=diag_note,
                boundary_note=b_note,
            )
        )

    aligned_count = sum(1 for w in result if w.status == "aligned")
    exact_indices = [i for i, spec in enumerate(specs) if spec.source == "exact"]
    exact_aligned = sum(1 for i in exact_indices if result[i].status == "aligned")
    min_all_words = max(1, math.ceil(len(words) * 0.5))
    if (
        aligned_count == 0
        or (exact_indices and exact_aligned < max(1, math.ceil(len(exact_indices) * 0.5)))
        or (not exact_indices and aligned_count < min_all_words)
    ):
        safe_anchors = _count_safe_independent_anchors(result, raw_bounds)
        if aligned_count > 0 and safe_anchors >= 2 and (not exact_indices or exact_aligned >= 1):
            any_uncertain_english = any(
                w.status == "uncertain" and spec.has_english for w, spec in zip(result, specs)
            )
            return AlignmentAnalysis(
                **base,
                status="partial",
                words=result,
                diagnostic_words=diag_words,
                reason=(
                    "일부 영문 및 주변 발음을 확인하지 못해 확인된 어절만 안전하게 분리하고 미확인 구간은 원본을 유지해요."
                    if any_uncertain_english
                    else "일부 구간의 발음 위치를 확인하지 못해 확인된 어절만 안전하게 분리하고 미확인 구간은 원본을 유지해요."
                ),
            )
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            words=[],
            diagnostic_words=diag_words,
            reason="발음 위치를 확인하지 못해 자동 억양을 적용하지 않았어요.",
        )

    if aligned_count == len(words):
        return AlignmentAnalysis(
            **base,
            status="candidate",
            words=result,
            diagnostic_words=diag_words,
            reason="음향 프레임 기준 어절 위치입니다. 신뢰도가 충분한 어절만 억양 조정 후보로 사용합니다.",
        )

    any_uncertain_english = any(
        w.status == "uncertain" and spec.has_english for w, spec in zip(result, specs)
    )
    return AlignmentAnalysis(
        **base,
        status="partial",
        words=result,
        diagnostic_words=diag_words,
        reason=(
            "일부 영문 발음을 확인하지 못해 해당 구간은 원본을 유지해요."
            if any_uncertain_english
            else "일부 구간의 발음 위치를 확인하지 못해 해당 구간은 원본을 유지해요."
        ),
    )


def _qwen_item_field(item, key: str):
    if isinstance(item, dict):
        return item[key]
    return getattr(item, key)


def _run_qwen3_forced_alignment(
    y: np.ndarray,
    words: list[str],
    transcript: str,
    processor,
    model,
    duration: float,
    base: dict,
    *,
    reference_transcript: str | None = None,
) -> AlignmentAnalysis:
    import torch

    # 1) Global silence gate using 10ms RMS (no librosa dependency).
    rms = _compute_speech_rms_10ms(y, sr=16000)
    if rms.size < 3 or float(np.percentile(rms, 90)) < 0.004:
        diag_words = [
            AlignmentWordDiagnostic(
                word_id=f"w{index}",
                text=word,
                status="uncertain",
                diagnostic_code="align_silent_audio",
                diagnostic_note="말소리가 너무 작거나 없어 발음 위치를 확인하지 못했습니다.",
            )
            for index, word in enumerate(words)
        ]
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            words=[],
            diagnostic_words=diag_words,
            reason="말소리가 너무 작거나 없어 발음 위치를 확인하지 못했습니다.",
        )

    # 2) Fail-Closed when ASR reference transcript is missing.
    if reference_transcript is None:
        diag_words = [
            AlignmentWordDiagnostic(
                word_id=f"w{index}",
                text=word,
                status="uncertain",
                diagnostic_code="align_asr_reference_missing",
                diagnostic_note="발화 내용 검증(ASR) 결과가 없어 위치를 확정하지 않았습니다.",
            )
            for index, word in enumerate(words)
        ]
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            words=[],
            diagnostic_words=diag_words,
            reason="발화 내용 검증(ASR) 결과가 없어 자동 억양을 적용하지 않았어요.",
        )

    # 3) Global ASR transcript mismatch gate (probe_mismatch defense).
    exp_norm = _letters(transcript).lower()
    ref_norm = _letters(reference_transcript).lower()
    if not ref_norm:
        raw_global_sim, phon_global_sim, effective_global_sim, global_diag = (
            0.0,
            0.0,
            0.0,
            None,
        )
    else:
        raw_global_sim, phon_global_sim, effective_global_sim, global_diag = (
            _compare_nfd_pronunciations(exp_norm, ref_norm)
        )
    if effective_global_sim < 0.55:
        diag_words = [
            AlignmentWordDiagnostic(
                word_id=f"w{index}",
                text=word,
                status="uncertain",
                diagnostic_code="align_transcript_mismatch",
                diagnostic_note=(
                    f"ASR 전사 유사도(원본 {raw_global_sim:.2f} / 음운 정규화 {phon_global_sim:.2f})"
                    "가 기준(0.55) 미만입니다."
                ),
            )
            for index, word in enumerate(words)
        ]
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            words=[],
            diagnostic_words=diag_words,
            global_similarity=round(raw_global_sim, 4),
            global_diagnostics=global_diag,
            reason="받아쓴 원문과 실제 발음이 맞는지 확인해 주세요.",
        )

    # 3) Qwen3 forced alignment inference (never cast integer tensors to float16).
    aligner_inputs, word_lists = processor.prepare_forced_aligner_inputs(
        audio=np.asarray(y, dtype=np.float32),
        transcript=transcript,
        language="Korean",
    )
    model_device = getattr(model, "device", None)
    model_dtype = getattr(model, "dtype", None)
    if isinstance(aligner_inputs, dict) or hasattr(aligner_inputs, "items"):
        moved = {}
        for k, v in aligner_inputs.items():
            if hasattr(v, "to"):
                if (
                    model_dtype is not None
                    and hasattr(v, "is_floating_point")
                    and v.is_floating_point()
                ):
                    if model_device is not None:
                        v = v.to(device=model_device, dtype=model_dtype)
                    else:
                        v = v.to(dtype=model_dtype)
                elif model_device is not None:
                    v = v.to(device=model_device)
            moved[k] = v
        aligner_inputs = moved

    with torch.inference_mode():
        outputs = model(**aligner_inputs)

    decoded_batch = processor.decode_forced_alignment(
        logits=outputs.logits,
        input_ids=aligner_inputs["input_ids"],
        word_lists=word_lists,
        timestamp_token_id=model.config.timestamp_token_id,
    )
    decoded = decoded_batch[0] if decoded_batch else []

    # 4) Punctuation-normalized word mapping without time interpolation.
    norm_items: list[tuple[str, float | None, float | None, bool]] = []
    prev_valid_start: float | None = None
    prev_valid_end: float | None = None
    for raw_item in decoded:
        try:
            raw_text = _qwen_item_field(raw_item, "text")
        except (KeyError, AttributeError):
            continue
        norm_text = _letters(raw_text).lower() if isinstance(raw_text, str) else ""
        if not norm_text:
            continue
        try:
            raw_s = float(_qwen_item_field(raw_item, "start_time"))
            raw_e = float(_qwen_item_field(raw_item, "end_time"))
        except (TypeError, ValueError, KeyError, AttributeError):
            norm_items.append((norm_text, None, None, False))
            continue
        if not (math.isfinite(raw_s) and math.isfinite(raw_e)):
            norm_items.append((norm_text, None, None, False))
            continue
        if raw_s < -0.05 or raw_e > duration + 0.25:
            norm_items.append((norm_text, None, None, False))
            continue
        clamped_s = min(max(raw_s, 0.0), duration)
        clamped_e = min(max(raw_e, 0.0), duration)
        if clamped_e <= clamped_s + 1e-4:
            norm_items.append((norm_text, clamped_s, clamped_e, False))
            continue
        if prev_valid_start is not None and clamped_s < prev_valid_start - 1e-4:
            norm_items.append((norm_text, clamped_s, clamped_e, False))
            continue
        if prev_valid_end is not None and clamped_s < prev_valid_end - 1e-4:
            norm_items.append((norm_text, clamped_s, clamped_e, False))
            continue
        prev_valid_start = clamped_s if prev_valid_start is None else max(prev_valid_start, clamped_s)
        prev_valid_end = clamped_e if prev_valid_end is None else max(prev_valid_end, clamped_e)
        norm_items.append((norm_text, clamped_s, clamped_e, True))

    word_norms = [_letters(word).lower() for word in words]
    word_char_ranges: list[tuple[int, int] | None] = []
    joined_parts: list[str] = []
    pos = 0
    for wn in word_norms:
        if not wn:
            word_char_ranges.append(None)
        else:
            word_char_ranges.append((pos, pos + len(wn)))
            joined_parts.append(wn)
            pos += len(wn)
    joined = "".join(joined_parts)

    char_starts: dict[int, int] = {}
    char_ends: dict[int, int] = {}
    cursor = 0
    for item_idx, (nt, _s, _e, _ok) in enumerate(norm_items):
        if cursor + len(nt) > len(joined):
            break
        if joined[cursor : cursor + len(nt)] != nt:
            break
        char_starts[cursor] = item_idx
        char_ends[cursor + len(nt)] = item_idx
        cursor += len(nt)

    # 5) Per-word duration, acoustic energy, and monotonic non-overlap checks.
    noise_floor = float(np.percentile(rms, 10))
    speech_ref = float(np.percentile(rms, 90))
    energy_floor = max(0.004, min(noise_floor * 1.8, speech_ref * 0.35), speech_ref * 0.10)
    word_conf = round(min(0.90, max(0.75, effective_global_sim)), 4)

    result: list[AlignedWord] = []
    diag_words: list[AlignmentWordDiagnostic] = []
    raw_bounds: list[tuple[float, float] | None] = []
    previous_end = 0.0

    for index, word in enumerate(words):
        char_range = word_char_ranges[index]
        if char_range is None:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=None,
                    diagnostic_code="align_punctuation_only",
                    diagnostic_note="단독 문장부호 어절이라 정렬 대상에서 제외했습니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    diagnostic_code="align_punctuation_only",
                    diagnostic_note="단독 문장부호 어절이라 정렬 대상에서 제외했습니다.",
                )
            )
            raw_bounds.append(None)
            continue

        w_start, w_end = char_range
        if w_start not in char_starts or w_end not in char_ends:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=None,
                    diagnostic_code="align_token_unmapped",
                    diagnostic_note="정렬 토큰 경계가 어절 경계와 일치하지 않아 원본을 유지합니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    diagnostic_code="align_token_unmapped",
                    diagnostic_note="정렬 토큰 경계가 어절 경계와 일치하지 않아 원본을 유지합니다.",
                )
            )
            raw_bounds.append(None)
            continue

        first_idx = char_starts[w_start]
        last_idx = char_ends[w_end]
        contrib = norm_items[first_idx : last_idx + 1]
        if not contrib or not all(it[3] for it in contrib):
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=None,
                    diagnostic_code="align_invalid_span",
                    diagnostic_note="정렬 하위 항목의 시간 경계가 유효하지 않아 원본을 유지합니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    diagnostic_code="align_invalid_span",
                    diagnostic_note="정렬 하위 항목의 시간 경계가 유효하지 않아 원본을 유지합니다.",
                )
            )
            raw_bounds.append(None)
            continue

        span_start = float(contrib[0][1])
        span_end = float(contrib[-1][2])
        if (span_end - span_start) < 0.02:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=None,
                    diagnostic_code="align_short_span",
                    diagnostic_note="어절 길이가 20ms 미만이라 원본을 유지합니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    diagnostic_code="align_short_span",
                    diagnostic_note="어절 길이가 20ms 미만이라 원본을 유지합니다.",
                )
            )
            raw_bounds.append(None)
            continue

        f0 = max(0, min(rms.size - 1, int(math.floor(span_start / 0.01))))
        f1 = max(f0, min(rms.size - 1, int(math.ceil(span_end / 0.01))))
        if float(np.max(rms[f0 : f1 + 1])) < energy_floor:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=None,
                    diagnostic_code="align_silent_span",
                    diagnostic_note="해당 어절 구간의 음성 에너지가 부족해 원본을 유지합니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    diagnostic_code="align_silent_span",
                    diagnostic_note="해당 어절 구간의 음성 에너지가 부족해 원본을 유지합니다.",
                )
            )
            raw_bounds.append(None)
            continue

        adj_start = max(previous_end, round(span_start, 4))
        adj_end = min(duration, round(span_end, 4))
        if adj_end <= adj_start or (adj_end - adj_start) < 0.02 - 1e-9:
            result.append(
                AlignedWord(
                    id=f"w{index}",
                    text=word,
                    status="uncertain",
                    start=None,
                    end=None,
                    confidence=0.0,
                    raw_confidence=None,
                    diagnostic_code="align_end_bound_overlap",
                    diagnostic_note="인접 어절과 경계가 겹쳐 원본을 유지합니다.",
                )
            )
            diag_words.append(
                AlignmentWordDiagnostic(
                    word_id=f"w{index}",
                    text=word,
                    status="uncertain",
                    diagnostic_code="align_end_bound_overlap",
                    diagnostic_note="인접 어절과 경계가 겹쳐 원본을 유지합니다.",
                )
            )
            raw_bounds.append(None)
            continue

        previous_end = adj_end
        raw_bounds.append((adj_start, adj_end))
        result.append(
            AlignedWord(
                id=f"w{index}",
                text=word,
                status="aligned",
                start=adj_start,
                end=adj_end,
                confidence=word_conf,
                raw_confidence=None,
                diagnostic_code="qwen3_aligned_ok",
                diagnostic_note="Qwen3 강제 정렬 및 음향 에너지 검증을 통과했습니다.",
            )
        )
        diag_words.append(
            AlignmentWordDiagnostic(
                word_id=f"w{index}",
                text=word,
                status="aligned",
                start=adj_start,
                end=adj_end,
                raw_start=adj_start,
                raw_end=adj_end,
                raw_confidence=None,
                diagnostic_code="qwen3_aligned_ok",
                diagnostic_note="Qwen3 강제 정렬 및 음향 에너지 검증을 통과했습니다.",
            )
        )

    # 6) Sentence coverage gate (same rule as CTC exact path).
    aligned_count = sum(1 for w in result if w.status == "aligned")
    min_required = len(words) if len(words) <= 1 else max(1, math.ceil(len(words) * 0.5))
    global_sim_out = round(raw_global_sim, 4) if raw_global_sim is not None else None
    if aligned_count == 0 or aligned_count < min_required:
        safe_anchors = _count_safe_independent_anchors(result, raw_bounds)
        if aligned_count > 0 and safe_anchors >= 2:
            return AlignmentAnalysis(
                **base,
                status="partial",
                words=result,
                diagnostic_words=diag_words,
                global_similarity=global_sim_out,
                global_diagnostics=global_diag,
                reason="일부 구간의 발음 위치를 확인하지 못해 확인된 어절만 안전하게 분리하고 미확인 구간은 원본을 유지해요.",
            )
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            words=[],
            diagnostic_words=diag_words,
            global_similarity=global_sim_out,
            global_diagnostics=global_diag,
            reason="어절별 발음 위치 검증을 통과한 구간이 부족해 자동 억양을 적용하지 않았어요.",
        )
    if aligned_count == len(words):
        return AlignmentAnalysis(
            **base,
            status="candidate",
            words=result,
            diagnostic_words=diag_words,
            global_similarity=global_sim_out,
            global_diagnostics=global_diag,
            reason="Qwen3 강제 정렬 및 음향 에너지 기준 어절 위치입니다.",
        )
    return AlignmentAnalysis(
        **base,
        status="partial",
        words=result,
        diagnostic_words=diag_words,
        global_similarity=global_sim_out,
        global_diagnostics=global_diag,
        reason="일부 구간의 발음 위치를 확인하지 못해 해당 구간은 원본을 유지해요.",
    )


def align_local(y, transcript, *, reference_transcript: str | None = None):
    """Re-align the supplied text every call; never reuse ASR/edit timestamps."""
    duration = len(y) / 16000
    base = dict(transcript=transcript, duration_seconds=duration,
                method="ctc-viterbi-candidate-v1", model_revision="unconfigured")
    directory = os.environ.get("UPSIST_ALIGNMENT_MODEL_PATH", "").strip()
    if not directory:
        return AlignmentAnalysis(
            **base,
            status="unavailable",
            error_code="model_unavailable",
            reason="한국어 시간 정렬 모델이 준비되지 않았습니다.",
        )
    stage = "load_model"
    try:
        loaded_key, processor, model = load_alignment()
        revision = loaded_key[1]
        backend = (
            loaded_key[3]
            if isinstance(loaded_key, tuple) and len(loaded_key) >= 4
            else "wav2vec2_ctc"
        )
        if backend == "qwen3_forced_aligner":
            base["method"] = QWEN_ALIGNER_METHOD
            base["model_revision"] = f"{QWEN_ALIGNER_MODEL_ID}@{revision}"
            words = transcript.split()
            stage = "qwen3_align"
            return _run_qwen3_forced_alignment(
                y,
                words,
                transcript,
                processor,
                model,
                duration,
                base,
                reference_transcript=reference_transcript,
            )

        base["model_revision"] = MODEL_ID + "@" + revision
        import torch

        stage = "prepare_candidates"
        words = transcript.split()
        vocab = processor.tokenizer.get_vocab()
        delimiter = processor.tokenizer.word_delimiter_token_id
        pad_id = processor.tokenizer.pad_token_id
        specs = [
            generate_word_pronunciation_candidates(
                word, words[index + 1] if index + 1 < len(words) else ""
            )
            for index, word in enumerate(words)
        ]

        stage = "preprocess"
        inputs = processor(y, sampling_rate=16000, return_tensors="pt")
        model_device = getattr(model, "device", None)
        model_dtype = getattr(model, "dtype", None)
        if model_device is not None:
            moved = {}
            for k, v in inputs.items():
                if hasattr(v, "to"):
                    if (
                        model_dtype is not None
                        and hasattr(v, "is_floating_point")
                        and v.is_floating_point()
                    ):
                        v = v.to(device=model_device, dtype=model_dtype)
                    else:
                        v = v.to(device=model_device)
                moved[k] = v
            inputs = moved

        stage = "forward"
        with torch.inference_mode():
            logits = model(**inputs).logits[0]
            if hasattr(logits, "float"):
                logits = logits.float()
            log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()

        # Derive frame stride/centre from the actual feature extractor, not text length.
        stride, receptive = 1, 1
        for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride):
            receptive += (kernel - 1) * stride
            stride *= step
        offset = (receptive - stride) / 2

        stage = "decode_and_align"
        if all(spec.source == "exact" for spec in specs):
            return _run_exact_fast_path(
                y, words, specs, vocab, delimiter, pad_id, log_probs, logits,
                processor, stride, offset, duration, base,
            )
        return _run_partial_verified_path(
            y, words, specs, vocab, delimiter, pad_id, log_probs, logits,
            stride, offset, duration, base,
        )
    except AlignmentUncertain as exc:
        logger.info(
            "alignment_uncertain stage=%s duration=%.2fs word_count=%d",
            stage,
            duration,
            len(transcript.split()),
        )
        return AlignmentAnalysis(
            **base,
            status="uncertain",
            error_code="alignment_uncertain",
            reason=str(exc),
        )
    except (ModuleNotFoundError, ImportError) as exc:
        raw_mod = getattr(exc, "name", None) or "unknown"
        safe_mod = re.sub(r"[^A-Za-z0-9_.-]", "", raw_mod)[:64] or "unknown"
        logger.error(
            "alignment_dependency_missing stage=%s exc_type=%s module=%s",
            stage,
            type(exc).__name__,
            safe_mod,
        )
        return AlignmentAnalysis(
            **base,
            status="failed",
            error_code="dependency_missing",
            reason="시간 정렬 서버의 필수 라이브러리가 준비되지 않아 원본을 유지합니다.",
        )
    except Exception as exc:
        # Never log transcript, audio, tokens, paths, or raw exception messages.
        logger.error(
            "alignment_model_execution_error stage=%s exc_type=%s",
            stage,
            type(exc).__name__,
        )
        return AlignmentAnalysis(
            **base,
            status="failed",
            error_code="model_execution_error",
            reason="시간 정렬 모델 실행 중 오류가 발생해 원본을 유지합니다.",
        )
