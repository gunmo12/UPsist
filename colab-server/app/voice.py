"""Bounded, in-memory acoustic measurements. No emotion or personality inference."""
import io
import re
import wave

import numpy as np

MAX_AUDIO_BYTES = 640_044


class VoiceError(ValueError):
    pass


def read_wav(data: bytes) -> np.ndarray:
    if len(data) > MAX_AUDIO_BYTES:
        raise VoiceError("녹음은 최대 20초입니다.")
    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, 16000, "NONE"):
                raise VoiceError("16kHz 모노 PCM16 WAV만 지원합니다.")
            frames = audio.getnframes()
            if not 16000 <= frames <= 320000:
                raise VoiceError("1초 이상 20초 이하로 녹음해 주세요.")
            raw = audio.readframes(frames)
            if len(raw) != frames * 2:
                raise VoiceError("녹음 파일이 손상됐습니다.")
    except (wave.Error, EOFError) as exc:
        raise VoiceError("올바른 WAV 녹음이 아닙니다.") from exc
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def shift_voice(data: bytes, semitones: int) -> dict:
    """Shift a user's own recording, preserving duration; no files or identity cloning."""
    import base64

    y = read_wav(data)
    if isinstance(semitones, bool) or not isinstance(semitones, int) or not -4 <= semitones <= 4:
        raise VoiceError("음정은 -4~+4반음 범위에서 조절해 주세요.")
    if semitones == 0:
        # An unchanged recording must remain byte-identical, including PCM scaling.
        return {"wav_base64": base64.b64encode(data).decode("ascii"),
                "semitones": 0, "duration_seconds": len(y) / 16000, "sample_rate": 16000}
    from .prosody_analysis import shift_voiced_speech

    shifted = shift_voiced_speech(data, semitones)
    if len(shifted) != len(y) or not np.isfinite(shifted).all():
        raise VoiceError("음정 변환에 실패했습니다.")
    # Prevent clipping without amplifying quiet recordings.
    peak = float(np.max(np.abs(shifted)))
    if peak > 0.98:
        shifted = shifted * (0.98 / peak)
    pcm = np.clip(np.round(shifted * 32768.0), -32768, 32767).astype("<i2").tobytes()
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(pcm)
    return {"wav_base64": base64.b64encode(output.getvalue()).decode("ascii"),
            "semitones": semitones, "duration_seconds": len(y) / 16000, "sample_rate": 16000}


def measure_voice(data: bytes, transcript: str) -> dict:
    import librosa

    y = read_wav(data)
    duration = len(y) / 16000
    # Non-overlapping 20ms energy frames. Low energy is not semantic silence.
    rms = np.sqrt(np.mean(y[:len(y) // 320 * 320].reshape(-1, 320) ** 2, axis=1))
    threshold = max(0.005, float(np.percentile(rms, 90)) * 0.12)
    active = rms >= threshold
    if np.count_nonzero(active) * 0.02 < 0.5:
        raise VoiceError("말소리가 충분하지 않습니다. 조용한 곳에서 다시 녹음해 주세요.")
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    start, end = int(edges[0]), int(edges[-1])
    quiet = ~active[start:end]  # Exclude leading/trailing silence for pause metrics.
    pause_edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    pauses = (pause_edges[1::2] - pause_edges[::2]) * 0.02
    f0, voiced, _ = librosa.pyin(y, sr=16000, fmin=65, fmax=500, frame_length=1024, hop_length=320)
    pitch = f0[voiced & np.isfinite(f0)]
    median = round(float(np.median(pitch)), 1) if len(pitch) >= 10 else None
    span = round(float(12 * np.log2(np.percentile(pitch, 90) / np.percentile(pitch, 10))), 1) if median else None
    syllables = len(re.findall(r"[가-힣]", transcript))
    warnings = ["속도는 입력한 문장을 실제로 읽었다는 전제의 추정치입니다.",
                "쉼과 음높이는 잡음·마이크·발성에 영향을 받으며 감정이나 성격을 뜻하지 않습니다."]
    if float(np.mean(np.abs(y) >= 0.99)) > 0.01:
        warnings.append("녹음 일부가 과도하게 커서 찌그러졌을 수 있습니다. 마이크와 거리를 두세요.")
    if median is None:
        warnings.append("음높이를 안정적으로 추정하지 못했습니다.")
    return {
        "duration_seconds": round(duration, 2),
        "syllables_per_second": round(syllables / duration, 2) if syllables else None,
        "pause_count": int(np.count_nonzero(pauses >= 0.3)),
        "quiet_ratio": round(float(np.mean(quiet)), 3),
        "pitch_median_hz": median,
        "pitch_range_semitones": span,
        "observations": [f"문장 내부에 0.3초 이상 저음량 구간이 {np.count_nonzero(pauses >= 0.3)}개 있습니다.",
                         "교정 문장을 다시 녹음하고, 편하게 전달했는지 직접 비교해 보세요."],
        "warnings": warnings,
    }
