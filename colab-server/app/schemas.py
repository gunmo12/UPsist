from typing import Literal
import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator
from typing import Annotated

class RewriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    situation: str = Field(default="", max_length=500)
    message: str = Field(min_length=2, max_length=1000)
    recipient: str = Field(min_length=1, max_length=50)
    purpose: str = Field(min_length=1, max_length=50)
    tone: str = Field(min_length=1, max_length=50)

    @field_validator("situation", "message", "recipient", "purpose", "tone")
    @classmethod
    def reject_control_characters(cls, value: str) -> str:
        if any(ord(char) < 32 and char not in "\n\t" for char in value):
            raise ValueError("제어 문자는 입력할 수 없습니다.")
        return value


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    situation: str = Field(default="", max_length=500)
    message: str = Field(min_length=2, max_length=1000)

    @field_validator("situation", "message")
    @classmethod
    def reject_control_characters(cls, value: str) -> str:
        if any(ord(char) < 32 and char not in "\n\t" for char in value):
            raise ValueError("제어 문자는 입력할 수 없습니다.")
        return value


class AnalyzeResponse(BaseModel):
    recipients: list[str] = Field(min_length=3, max_length=3)
    purposes: list[str] = Field(min_length=3, max_length=3)
    tones: list[str] = Field(min_length=3, max_length=3)

    @field_validator("recipients", "purposes", "tones")
    @classmethod
    def validate_suggestions(cls, values: list[str]) -> list[str]:
        normalized = [" ".join(unicodedata.normalize("NFKC", value).split()) for value in values]
        if any(not value or len(value) > 50 for value in normalized):
            raise ValueError("추천 선택지는 1자 이상 50자 이하여야 합니다.")
        # Generated labels only: user-entered names/context remain unrestricted.
        # Permit Korean labels with uppercase abbreviations such as HR/IT/AI.
        for value in normalized:
            if (not re.search(r"[가-힣]", value)
                    or not re.fullmatch(r"[가-힣A-Z0-9 ()·/.,+\-]+", value)
                    or re.search(r"[A-Z]{9,}", value)
                    or re.fullmatch(r"후보\s*[0-9]+", value)):
                raise ValueError("추천 선택지는 한자·외국어가 섞이지 않은 자연스러운 한국어여야 합니다.")
        if len(set(normalized)) != 3:
            raise ValueError("추천 선택지는 서로 달라야 합니다.")
        return normalized


class RewriteResponse(BaseModel):
    corrected: str = Field(min_length=1, max_length=2000)
    reason: str = Field(min_length=1, max_length=1000)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model: str


class VoiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    wav_base64: str = Field(min_length=1, max_length=853392)
    transcript: str = Field(min_length=2, max_length=1000)


class EvaluationRubric(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    politeness: int = Field(strict=True, ge=0, le=30)
    clarity: int = Field(strict=True, ge=0, le=30)
    naturalness: int = Field(strict=True, ge=0, le=20)
    context_fit: int = Field(strict=True, ge=0, le=20)
    summary: str = Field(min_length=1, max_length=500)
    strengths: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(min_length=1, max_length=3)
    suggestions: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(max_length=3)


class EvaluationResponse(EvaluationRubric):
    score: int = Field(strict=True, ge=0, le=100)

    @model_validator(mode="after")
    def check_total(self):
        if self.score != self.politeness + self.clarity + self.naturalness + self.context_fit:
            raise ValueError("평가 점수 합계가 올바르지 않습니다.")
        return self


class RefineRequest(RewriteRequest):
    current_text: str = Field(min_length=1, max_length=2000)
    instruction: str = Field(min_length=2, max_length=500)

    @field_validator("current_text", "instruction")
    @classmethod
    def validate_revision_text(cls, value: str) -> str:
        return RewriteRequest.reject_control_characters(value)


class PitchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    wav_base64: str = Field(min_length=1, max_length=853392)
    semitones: int = Field(strict=True, ge=-4, le=4)

class AudioInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    wav_base64: str = Field(min_length=1, max_length=853392)


class Transcript(BaseModel):
    text: str = Field(min_length=2, max_length=1000)


class ProsodyAnalysisInput(AudioInput):
    schema_version: Literal[2]
    transcript: str = Field(min_length=2, max_length=1000)
    language: Literal["ko"] = "ko"
    tone: str = Field(default="자연스럽게", min_length=1, max_length=100)
    purpose: str = Field(default="원래 의도 유지", min_length=1, max_length=100)
    shorten_pauses: bool = False
    adjust_tempo: bool = False

    @field_validator("transcript", "tone", "purpose")
    @classmethod
    def validate_prosody_text(cls, value: str) -> str:
        return RewriteRequest.reject_control_characters(value)


class AlignedWord(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    id: str = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=1000)
    status: Literal["aligned", "uncertain"] = "aligned"
    start: float | None = Field(default=None, ge=0, le=20)
    end: float | None = Field(default=None, gt=0, le=20)
    confidence: float = Field(ge=0, le=1)
    raw_confidence: float | None = Field(default=None, ge=0, le=1)
    local_similarity: float | None = Field(default=None, ge=0, le=1)
    phonetic_local_similarity: float | None = Field(default=None, ge=0, le=1)
    diagnostic_code: str | None = Field(default=None, max_length=64)
    diagnostic_note: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def ordered_times(self):
        if self.status == "aligned":
            if self.start is None or self.end is None or self.end <= self.start:
                raise ValueError("확인된 낱말은 시작·종료 시각이 올바른 순서여야 합니다.")
        else:
            if (self.start is None) != (self.end is None):
                raise ValueError("미확인 낱말의 시각은 모두 비워두거나 함께 지정해야 합니다.")
            if self.start is not None and self.end is not None and self.end <= self.start:
                raise ValueError("낱말 종료 시각은 시작 시각보다 뒤여야 합니다.")
        return self

    @model_serializer(mode="wrap")
    def serialize_word(self, handler):
        data = handler(self)
        for optional_key in (
            "raw_confidence",
            "local_similarity",
            "phonetic_local_similarity",
            "diagnostic_code",
            "diagnostic_note",
        ):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data


class AlignmentGlobalDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    expected_jamo_len: int = Field(ge=0, le=5000)
    greedy_jamo_len: int = Field(ge=0, le=5000)
    raw_similarity: float = Field(ge=0, le=1)
    phonetic_similarity: float = Field(ge=0, le=1)
    equal_ratio: float = Field(ge=0, le=1)
    replace_ratio: float = Field(ge=0, le=1)
    insert_ratio: float = Field(ge=0, le=1)
    delete_ratio: float = Field(ge=0, le=1)


class AlignmentWordDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    word_id: str = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=1000)
    status: Literal["aligned", "uncertain"]
    start: float | None = Field(default=None, ge=0, le=20)
    end: float | None = Field(default=None, gt=0, le=20)
    raw_start: float | None = Field(default=None, ge=0, le=20)
    raw_end: float | None = Field(default=None, gt=0, le=20)
    raw_confidence: float | None = Field(default=None, ge=0, le=1)
    local_similarity: float | None = Field(default=None, ge=0, le=1)
    phonetic_local_similarity: float | None = Field(default=None, ge=0, le=1)
    diagnostic_code: str = Field(min_length=1, max_length=64)
    diagnostic_note: str = Field(min_length=1, max_length=200)
    boundary_note: str | None = Field(default=None, max_length=64)

    @model_serializer(mode="wrap")
    def serialize_word_diag(self, handler):
        data = handler(self)
        for optional_key in ("raw_start", "raw_end", "phonetic_local_similarity", "boundary_note"):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data


class AlignmentAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    schema_version: Literal[2] = 2
    transcript: str = Field(min_length=2, max_length=1000)
    language: Literal["ko"] = "ko"
    duration_seconds: float = Field(ge=1, le=20)
    # Candidate/partial are distinct from validated phonetic alignment.
    status: Literal["candidate", "partial", "unavailable", "uncertain", "failed"]
    error_code: Literal[
        "dependency_missing",
        "model_execution_error",
        "alignment_uncertain",
        "model_unavailable",
    ] | None = None
    method: str = Field(min_length=1, max_length=200)
    model_revision: str = Field(min_length=1, max_length=100)
    words: list[AlignedWord] = Field(default_factory=list, max_length=500)
    diagnostic_words: list[AlignmentWordDiagnostic] | None = Field(default=None, max_length=500)
    global_similarity: float | None = Field(default=None, ge=0, le=1)
    global_diagnostics: AlignmentGlobalDiagnostics | None = None
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def check_words(self):
        if (self.status in {"candidate", "partial"}) != bool(self.words):
            raise ValueError("정렬 후보 또는 부분 정렬 상태에만 낱말 목록을 반환합니다.")
        if self.status == "candidate" and any(w.status != "aligned" for w in self.words):
            raise ValueError("전체 후보 정렬에는 모든 낱말이 확인 상태여야 합니다.")
        if self.status == "partial":
            if not any(w.status == "aligned" for w in self.words) or not any(
                w.status == "uncertain" for w in self.words
            ):
                raise ValueError("부분 정렬에는 확인된 낱말과 미확인 낱말이 모두 있어야 합니다.")
        previous = 0.0
        identifiers = set()
        for word in self.words:
            if word.id in identifiers:
                raise ValueError("낱말 ID가 중복되었습니다.")
            identifiers.add(word.id)
            if word.start is not None and word.end is not None:
                if word.start < previous or word.end > self.duration_seconds:
                    raise ValueError("낱말 위치가 올바르지 않습니다.")
                previous = word.end
        if self.words and [w.text for w in self.words] != self.transcript.split():
            raise ValueError("정렬 대상 원문과 낱말이 다릅니다.")
        return self

    @model_serializer(mode="wrap")
    def serialize_alignment(self, handler):
        data = handler(self)
        for optional_key in (
            "error_code",
            "diagnostic_words",
            "global_similarity",
            "global_diagnostics",
        ):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data


class PitchFrame(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    time: float = Field(ge=0, le=20)
    f0_hz: float | None = Field(default=None, ge=60, le=500)
    voiced: bool
    confidence: float = Field(ge=0, le=1)
    issue: Literal["low_energy", "low_confidence", "jump", "unvoiced"] | None = None

    @model_validator(mode="after")
    def check_voicing(self):
        if self.voiced != (self.f0_hz is not None):
            raise ValueError("무성음에는 음정 값을 지정할 수 없습니다.")
        if self.voiced and self.issue is not None:
            raise ValueError("불확실한 프레임은 음정 합성에 사용할 수 없습니다.")
        return self


WordProsodyAction = Literal["keep", "emphasize", "soften", "rise_end", "fall_end"]


class WordProsodyPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    word_id: str = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=1000)
    action: WordProsodyAction = "keep"
    target_semitones: float = Field(default=0.0, ge=-3.5, le=3.5)
    target_slope_st_per_sec: float = Field(default=0.0, ge=-15.0, le=15.0)
    applied: bool = False
    source_mean_hz: float | None = Field(default=None, ge=60, le=500)
    target_mean_hz: float | None = Field(default=None, ge=60, le=500)
    output_mean_hz: float | None = Field(default=None, ge=60, le=500)
    measured_semitones: float | None = Field(default=None, ge=-6.0, le=6.0)
    output_start: float | None = Field(default=None, ge=0, le=20)
    output_end: float | None = Field(default=None, gt=0, le=20)
    reason: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def check_plan(self):
        if self.action == "keep":
            if self.applied or abs(self.target_semitones) > 1e-6 or abs(self.target_slope_st_per_sec) > 1e-6:
                raise ValueError("유지 대상 어절에는 음정 변화량이나 적용 완료를 지정할 수 없습니다.")
        if self.applied:
            if (self.source_mean_hz is None or self.target_mean_hz is None
                    or self.output_mean_hz is None or self.measured_semitones is None):
                raise ValueError("적용된 어절에는 원본·목표·출력 음정 측정값이 모두 있어야 합니다.")
        if (self.output_start is None) != (self.output_end is None):
            raise ValueError("출력 어절 시작·종료 시각은 함께 지정해야 합니다.")
        if self.output_start is not None and self.output_end is not None and self.output_end <= self.output_start:
            raise ValueError("출력 어절 종료 시각은 시작 시각보다 뒤여야 합니다.")
        return self

    @model_serializer(mode="wrap")
    def serialize_plan(self, handler):
        data = handler(self)
        for optional_key in ("output_start", "output_end"):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data


class WordDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    word_id: str = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=1000)
    alignment_status: Literal["aligned", "uncertain"]
    alignment_confidence: float | None = Field(default=None, ge=0, le=1)
    local_similarity: float | None = Field(default=None, ge=0, le=1)
    phonetic_local_similarity: float | None = Field(default=None, ge=0, le=1)
    start: float | None = Field(default=None, ge=0, le=20)
    end: float | None = Field(default=None, gt=0, le=20)
    duration_ms: int | None = Field(default=None, ge=0, le=20000)
    raw_start: float | None = Field(default=None, ge=0, le=20)
    raw_end: float | None = Field(default=None, gt=0, le=20)
    raw_duration_ms: int | None = Field(default=None, ge=0, le=20000)
    boundary_note: str | None = Field(default=None, max_length=64)
    output_start: float | None = Field(default=None, ge=0, le=20)
    output_end: float | None = Field(default=None, gt=0, le=20)
    output_duration_ms: int | None = Field(default=None, ge=0, le=20000)
    f0_measured: bool = True
    total_f0_frames: int | None = Field(default=None, ge=0, le=2001)
    voiced_frames: int | None = Field(default=None, ge=0, le=2001)
    valid_f0_frames: int | None = Field(default=None, ge=0, le=2001)
    excluded_low_energy: int | None = Field(default=None, ge=0, le=2001)
    excluded_unvoiced: int | None = Field(default=None, ge=0, le=2001)
    excluded_low_confidence: int | None = Field(default=None, ge=0, le=2001)
    excluded_jump: int | None = Field(default=None, ge=0, le=2001)
    pitch_analyzable: bool
    pitch_adjustable: bool
    tempo_adjustable: bool
    planned_action: WordProsodyAction = "keep"
    outcome: Literal[
        "adjusted",
        "kept_natural",
        "kept_uncertain",
        "reverted_verification_failed",
    ]
    reason_code: str = Field(min_length=1, max_length=64)
    reason_detail: str = Field(min_length=1, max_length=250)
    tempo_rate: float = Field(default=1.0, gt=0.5, le=2.0)
    tempo_applied: bool = False

    @model_validator(mode="after")
    def check_f0_measurement_state(self):
        count_fields = (
            self.total_f0_frames,
            self.voiced_frames,
            self.valid_f0_frames,
            self.excluded_low_energy,
            self.excluded_unvoiced,
            self.excluded_low_confidence,
            self.excluded_jump,
        )
        if not self.f0_measured:
            if any(val is not None for val in count_fields):
                raise ValueError("미측정 어절에는 F0 프레임 수치를 넣을 수 없습니다.")
            if self.pitch_analyzable or self.pitch_adjustable:
                raise ValueError("미측정 어절은 음정 분석·조정 가능으로 표시할 수 없습니다.")
        else:
            if any(val is None for val in count_fields):
                raise ValueError("측정된 어절에는 F0 프레임 수치가 모두 필요합니다.")
        return self

    @model_serializer(mode="wrap")
    def serialize_word_diagnostic(self, handler):
        data = handler(self)
        for optional_key in (
            "raw_start",
            "raw_end",
            "raw_duration_ms",
            "local_similarity",
            "phonetic_local_similarity",
            "boundary_note",
        ):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data


class ProsodySentenceDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    total_word_count: int = Field(ge=0, le=500)
    aligned_word_count: int = Field(ge=0, le=500)
    f0_analyzable_word_count: int = Field(default=0, ge=0, le=500)
    pitch_adjustable_word_count: int = Field(default=0, ge=0, le=500)
    applied_word_count: int = Field(default=0, ge=0, le=500)
    reverted_word_count: int = Field(default=0, ge=0, le=500)
    denominator_word_count: int = Field(ge=0, le=500)
    passed_word_count: int = Field(ge=0, le=500)
    required_word_count: int = Field(ge=0, le=500)
    excluded_short_word_count: int = Field(ge=0, le=500)
    source_duration_seconds: float = Field(ge=1, le=20)
    output_duration_seconds: float = Field(ge=1, le=20)
    pauses_shortened: int = Field(default=0, ge=0, le=500)
    total_pause_removed_ms: int = Field(default=0, ge=0, le=20000)
    tempo_adjusted_words: int = Field(default=0, ge=0, le=500)
    alignment_global_similarity: float | None = Field(default=None, ge=0, le=1)
    alignment_phonetic_similarity: float | None = Field(default=None, ge=0, le=1)
    alignment_gate_code: str | None = Field(default=None, max_length=64)
    raw_boundary_guarded_word_count: int = Field(default=0, ge=0, le=500)
    raw_boundary_guard_note: str | None = Field(default=None, max_length=200)
    decision_code: str = Field(min_length=1, max_length=64)
    decision_summary: str = Field(min_length=1, max_length=300)
    words: list[WordDiagnostic] = Field(default_factory=list, max_length=500)

    @model_serializer(mode="wrap")
    def serialize_sentence_diagnostics(self, handler):
        data = handler(self)
        for optional_key in (
            "alignment_global_similarity",
            "alignment_phonetic_similarity",
            "alignment_gate_code",
            "raw_boundary_guard_note",
        ):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        if data.get("raw_boundary_guarded_word_count") == 0:
            data.pop("raw_boundary_guarded_word_count", None)
        return data


class TimeMapSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    source_start: float = Field(ge=0, le=20)
    source_end: float = Field(ge=0, le=20)
    output_start: float = Field(ge=0, le=20)
    output_end: float = Field(ge=0, le=20)
    kind: Literal["preserved", "pause_shortened", "tempo_adjusted", "protected_uncertain"]
    rate: float = Field(gt=0.0, le=100.0)

    @model_validator(mode="after")
    def ordered_segment(self):
        if self.source_end < self.source_start or self.output_end < self.output_start:
            raise ValueError("시간 매핑 구간 경계가 올바르지 않습니다.")
        return self


class ProsodyAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, revalidate_instances="always")
    schema_version: Literal[2] = 2
    status: Literal["applied", "partial", "kept", "uncertain", "unavailable", "failed"]
    audio_changed: bool = False
    alignment: AlignmentAnalysis
    source_f0: list[PitchFrame] = Field(min_length=1, max_length=2001)
    target_f0: list[Annotated[float, Field(ge=60, le=500)] | None] | None = Field(
        default=None, min_length=1, max_length=2001)
    output_f0: list[PitchFrame] | None = Field(default=None, min_length=1, max_length=2001)
    word_plans: list[WordProsodyPlan] | None = Field(default=None, max_length=500)
    wav_base64: str | None = Field(default=None, min_length=60, max_length=853392)
    resynthesis_method: Literal[
        "td-psola-continuous-v1", "td-psola-tsm-v1", "pause-trim-v1"
    ] | None = None
    f0_method: Literal["pyin-10ms-v1"] = "pyin-10ms-v1"
    output_duration_seconds: float | None = Field(default=None, ge=1, le=20)
    time_map: list[TimeMapSegment] | None = Field(default=None, max_length=1000)
    diagnostics: ProsodySentenceDiagnostics | None = None
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def check_frames(self):
        duration = self.alignment.duration_seconds
        expected_len = round(duration * 16000) // 160 + 1
        out_duration = (
            self.output_duration_seconds if self.output_duration_seconds is not None else duration
        )
        expected_out_len = round(out_duration * 16000) // 160 + 1
        if len(self.source_f0) != expected_len:
            raise ValueError("녹음 길이와 음정 프레임 수가 다릅니다.")
        for index, frame in enumerate(self.source_f0):
            if abs(frame.time - index * 0.01) > 1e-6 or frame.time > duration:
                raise ValueError("음정 프레임 시각이 올바르지 않습니다.")
        if self.target_f0 is not None:
            if len(self.target_f0) != expected_len:
                raise ValueError("목표 F0 프레임 수가 원본 프레임 수와 다릅니다.")
            for src, tgt in zip(self.source_f0, self.target_f0):
                if src.voiced != (tgt is not None):
                    raise ValueError("무성음·저신뢰 프레임에는 목표 F0를 지정할 수 없습니다.")
        if self.output_f0 is not None:
            if len(self.output_f0) != expected_out_len:
                raise ValueError("출력 F0 프레임 수가 출력 길이와 다릅니다.")
            for index, frame in enumerate(self.output_f0):
                if abs(frame.time - index * 0.01) > 1e-6 or frame.time > out_duration:
                    raise ValueError("출력 F0 프레임 시각이 올바르지 않습니다.")
        if self.time_map is not None:
            if not self.time_map:
                raise ValueError("시간 매핑 구간이 비어 있습니다.")
            if abs(self.time_map[0].source_start) > 1e-6 or abs(self.time_map[0].output_start) > 1e-6:
                raise ValueError("시간 매핑은 0초에서 시작해야 합니다.")
            prev_src = 0.0
            prev_out = 0.0
            for seg in self.time_map:
                if abs(seg.source_start - prev_src) > 1e-3 or abs(seg.output_start - prev_out) > 1e-3:
                    raise ValueError("시간 매핑 구간이 연속적이지 않습니다.")
                if seg.source_end > duration or seg.output_end > out_duration:
                    raise ValueError("시간 매핑 구간이 녹음 길이를 초과할 수 없습니다.")
                if seg.kind in {"preserved", "protected_uncertain"}:
                    src_span = seg.source_end - seg.source_start
                    out_span = seg.output_end - seg.output_start
                    if abs(src_span - out_span) > 1e-3:
                        raise ValueError("보존 구간은 입력·출력 길이가 같아야 합니다.")
                prev_src = seg.source_end
                prev_out = seg.output_end
            if abs(prev_src - duration) > 1e-3 or abs(prev_out - out_duration) > 1e-3:
                raise ValueError("시간 매핑 총 길이가 녹음 길이와 다릅니다.")
        if self.word_plans is not None:
            if [(p.word_id, p.text) for p in self.word_plans] != [(w.id, w.text) for w in self.alignment.words]:
                raise ValueError("어절 조정 계획이 정렬된 낱말 목록과 일치하지 않습니다.")
            for word, plan in zip(self.alignment.words, self.word_plans):
                if word.status == "uncertain" and (plan.action != "keep" or plan.applied):
                    raise ValueError("발음 위치가 미확인인 어절은 억양 조정을 적용할 수 없습니다.")
                if plan.output_end is not None and plan.output_end > out_duration:
                    raise ValueError("출력 어절 종료 시각이 출력 길이를 초과할 수 없습니다.")
        if self.audio_changed:
            if self.status not in {"applied", "partial"} or not self.alignment.words:
                raise ValueError("정렬 후보 또는 부분 정렬이 확인된 경우에만 자동 억양 조정을 적용할 수 있습니다.")
            if self.status == "applied" and self.alignment.status != "candidate":
                raise ValueError("전체 억양 적용 상태는 전체 후보 정렬일 때만 사용할 수 있습니다.")
            if self.status == "partial" and self.alignment.status != "partial":
                raise ValueError("부분 억양 적용 상태는 부분 정렬일 때만 사용할 수 있습니다.")
            if (not self.wav_base64 or self.target_f0 is None or self.output_f0 is None
                    or not self.word_plans or self.resynthesis_method is None):
                raise ValueError("변환 음성에는 목표·출력 F0와 어절 계획, 합성 방식이 모두 필요합니다.")
            has_pitch_change = any(plan.applied for plan in self.word_plans)
            has_time_change = bool(
                self.time_map
                and any(seg.kind in {"pause_shortened", "tempo_adjusted"} for seg in self.time_map)
            )
            if not (has_pitch_change or has_time_change):
                raise ValueError("적용된 음정·시간 변화가 없으면 audio_changed를 참으로 표시할 수 없습니다.")
        else:
            if self.status in {"applied", "partial"} or self.wav_base64 is not None or self.resynthesis_method is not None:
                raise ValueError("원본을 유지한 응답에는 변환 음성이나 적용 상태를 넣을 수 없습니다.")
            if self.status in {"uncertain", "unavailable", "failed"}:
                if (
                    self.target_f0 is not None
                    or self.output_f0 is not None
                    or self.word_plans is not None
                    or self.time_map is not None
                ):
                    raise ValueError("정렬·분석이 불확실한 응답에는 목표/출력 곡선을 포함하지 않습니다.")
        return self

    @model_serializer(mode="wrap")
    def serialize_analysis(self, handler):
        data = handler(self)
        for optional_key in (
            "target_f0",
            "output_f0",
            "word_plans",
            "wav_base64",
            "resynthesis_method",
            "output_duration_seconds",
            "time_map",
            "diagnostics",
        ):
            if data.get(optional_key) is None:
                data.pop(optional_key, None)
        return data
