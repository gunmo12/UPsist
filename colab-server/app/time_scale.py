"""Conservative pause shortening, local tempo scaling, and exact source-output time mapping."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np

from .schemas import AlignmentAnalysis, PitchFrame, TimeMapSegment

SAMPLE_RATE = 16000
HOP_LENGTH = 160


@dataclass(frozen=True)
class PauseEdit:
    gap_index: int
    seg_start_sample: int
    seg_end_sample: int
    target_samples: int
    removed_samples: int


@dataclass(frozen=True)
class TempoEdit:
    word_index: int
    word_id: str
    start_sample: int
    end_sample: int
    rate: float
    kind: str  # "stretched_shorten" | "rushed_relax"


def compute_band_energy_10ms(
    y: np.ndarray, sr: int = SAMPLE_RATE
) -> tuple[np.ndarray, np.ndarray]:
    """Return 10ms full-speech (>60Hz) and high-frequency (>2500Hz) RMS contours."""
    from scipy.signal import butter, sosfiltfilt

    samples = np.asarray(y, dtype=np.float64)
    n_frames = len(samples) // HOP_LENGTH + 1
    if samples.size < 32:
        zeros = np.zeros(n_frames, dtype=np.float64)
        return zeros, zeros.copy()

    centered = samples - float(np.mean(samples))
    sos_low = butter(4, 60.0 / (sr / 2.0), btype="highpass", output="sos")
    sos_hf = butter(4, 2500.0 / (sr / 2.0), btype="highpass", output="sos")
    low_sig = sosfiltfilt(sos_low, centered)
    hf_sig = sosfiltfilt(sos_hf, centered)

    win_len = int(round(0.025 * sr))
    half = win_len // 2
    window = np.hanning(win_len)
    win_norm = float(np.sum(window * window))

    rms_low = np.zeros(n_frames, dtype=np.float64)
    rms_hf = np.zeros(n_frames, dtype=np.float64)
    for k in range(n_frames):
        center = k * HOP_LENGTH
        s0 = max(0, center - half)
        s1 = min(len(centered), center - half + win_len)
        seg_l = low_sig[s0:s1]
        if seg_l.size == 0:
            continue
        seg_h = hf_sig[s0:s1]
        w0 = s0 - (center - half)
        w_slice = window[w0 : w0 + seg_l.size]
        norm = float(np.sum(w_slice * w_slice)) if win_norm > 0 else float(seg_l.size)
        if norm > 0:
            rms_low[k] = math.sqrt(float(np.sum((seg_l * w_slice) ** 2)) / norm)
            rms_hf[k] = math.sqrt(float(np.sum((seg_h * w_slice) ** 2)) / norm)
    return rms_low, rms_hf


def _gap_threshold_and_target(prev_word_text: str, gap_sec: float) -> tuple[float, float] | None:
    stripped = prev_word_text.strip()
    if stripped.endswith((".", "?", "!", "…", "다", "요", "죠", "까", "네")):
        if gap_sec >= 1.10:
            return 0.35, 0.55
        return None
    if stripped.endswith((",", "·")):
        if gap_sec >= 0.90:
            return 0.35, 0.42
        return None
    if gap_sec >= 0.70:
        return 0.45, 0.32
    return None


def plan_pause_edits(
    y: np.ndarray,
    alignment: AlignmentAnalysis,
    source_f0: list[PitchFrame],
    sr: int = SAMPLE_RATE,
) -> list[PauseEdit]:
    """Identify overly long verified silent pauses between aligned words for conservative trimming."""
    words = alignment.words
    if len(words) < 2:
        return []
    rms_low, rms_hf = compute_band_energy_10ms(y, sr=sr)
    if rms_low.size < 10:
        return []

    speech_ref = float(np.percentile(rms_low, 90))
    if speech_ref < 0.004:
        return []
    noise_floor = float(np.percentile(rms_low, 15))
    silence_rms_thresh = max(0.004, noise_floor * 2.0, speech_ref * 0.08)

    hf_noise = float(np.percentile(rms_hf, 15))
    hf_ref = float(np.percentile(rms_hf, 90))
    hf_silence_thresh = max(0.0025, hf_noise * 2.5, hf_ref * 0.12)

    candidates: list[PauseEdit] = []
    n_samples = len(y)
    hop_sec = HOP_LENGTH / sr
    fade_samples = int(0.015 * sr)

    for i in range(len(words) - 1):
        w_prev, w_next = words[i], words[i + 1]
        if (
            w_prev.status != "aligned"
            or w_next.status != "aligned"
            or w_prev.confidence < 0.65
            or w_next.confidence < 0.65
            or w_prev.start is None
            or w_prev.end is None
            or w_next.start is None
            or w_next.end is None
        ):
            continue

        gap_sec = w_next.start - w_prev.end
        rule = _gap_threshold_and_target(w_prev.text, gap_sec)
        if rule is None:
            continue
        min_silence_run, target_gap = rule

        safe_start = w_prev.end + 0.08
        safe_end = w_next.start - 0.06
        if safe_end - safe_start < min_silence_run:
            continue

        k_start = max(0, int(math.ceil(safe_start / hop_sec)))
        k_end = min(len(rms_low) - 1, int(math.floor(safe_end / hop_sec)))
        if k_end <= k_start:
            continue

        # Find longest contiguous run of true low-energy + low-HF + unvoiced frames
        best_run: tuple[int, int] | None = None
        cur_start: int | None = None
        for k in range(k_start, k_end + 1):
            f0_ok = (
                k >= len(source_f0)
                or (not source_f0[k].voiced and source_f0[k].issue not in {"low_confidence", "jump"})
            )
            is_quiet = (
                rms_low[k] < silence_rms_thresh
                and rms_hf[k] < hf_silence_thresh
                and f0_ok
            )
            if is_quiet:
                if cur_start is None:
                    cur_start = k
            elif cur_start is not None:
                if best_run is None or (k - cur_start) > (best_run[1] - best_run[0] + 1):
                    best_run = (cur_start, k - 1)
                cur_start = None
        if cur_start is not None:
            if best_run is None or (k_end - cur_start + 1) > (best_run[1] - best_run[0] + 1):
                best_run = (cur_start, k_end)

        if best_run is None:
            continue
        run_s = best_run[0] * hop_sec
        run_e = min(safe_end, (best_run[1] + 1) * hop_sec)
        run_dur = run_e - run_s
        if run_dur < min_silence_run:
            continue

        # Always retain >= 60ms interior room tone inside the pause run
        desired_remove = gap_sec - target_gap
        max_remove = run_dur - 0.06
        remove_sec = min(desired_remove, max_remove)
        if remove_sec < 0.12:
            continue

        seg_start = max(0, int(round(run_s * sr)))
        seg_end = min(n_samples, int(round(run_e * sr)))
        seg_len = seg_end - seg_start
        remove_samples = int(round(remove_sec * sr))
        target_samples = seg_len - remove_samples
        if target_samples < 2 * fade_samples or remove_samples < int(0.10 * sr):
            continue

        candidates.append(
            PauseEdit(
                gap_index=i,
                seg_start_sample=seg_start,
                seg_end_sample=seg_end,
                target_samples=target_samples,
                removed_samples=remove_samples,
            )
        )

    # Clamp total removed duration so output stays >= 1.05s
    min_total_samples = int(1.05 * sr)
    allowed_removal = max(0, n_samples - min_total_samples)
    accepted: list[PauseEdit] = []
    removed_so_far = 0
    for edit in candidates:
        if removed_so_far + edit.removed_samples <= allowed_removal:
            accepted.append(edit)
            removed_so_far += edit.removed_samples
            continue
        remaining = allowed_removal - removed_so_far
        if remaining >= int(0.10 * sr):
            seg_len = edit.seg_end_sample - edit.seg_start_sample
            new_target = seg_len - remaining
            if new_target >= 2 * fade_samples:
                accepted.append(
                    PauseEdit(
                        gap_index=edit.gap_index,
                        seg_start_sample=edit.seg_start_sample,
                        seg_end_sample=edit.seg_end_sample,
                        target_samples=new_target,
                        removed_samples=remaining,
                    )
                )
        break
    return accepted


def _crossfade_shorten_silence(
    y_seg: np.ndarray, target_samples: int, fade_samples: int = 240
) -> np.ndarray:
    """Shorten a verified room-tone segment cleanly with raised-cosine boundary splice."""
    seg_len = len(y_seg)
    if target_samples >= seg_len or target_samples <= 0:
        return y_seg.copy()
    overlap = min(fade_samples, target_samples, seg_len - target_samples)
    if overlap <= 8:
        left_keep = target_samples // 2
        right_keep = target_samples - left_keep
        return np.concatenate([y_seg[:left_keep], y_seg[seg_len - right_keep :]]).astype(
            np.float32
        )

    non_overlap = target_samples - overlap
    left_pure = non_overlap // 2
    right_pure = non_overlap - left_pure
    left_chunk = y_seg[: left_pure + overlap]
    right_chunk = y_seg[seg_len - right_pure - overlap :]

    t = np.linspace(0.0, np.pi, overlap, dtype=np.float64)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 1.0 - fade_in
    blended = (
        left_chunk[left_pure:].astype(np.float64) * fade_out
        + right_chunk[:overlap].astype(np.float64) * fade_in
    ).astype(np.float32)

    parts = []
    if left_pure > 0:
        parts.append(left_chunk[:left_pure])
    parts.append(blended)
    if right_pure > 0:
        parts.append(right_chunk[overlap:])
    return np.concatenate(parts).astype(np.float32)


def _find_pitch_marks_tsm(y_seg: np.ndarray, period_samples: np.ndarray) -> list[int]:
    n = len(y_seg)
    if n < 64:
        return []
    first_p = int(np.clip(round(float(period_samples[0])), 32, 267))
    first_end = min(n, first_p)
    current = int(np.argmax(y_seg[:first_end]))
    marks = [current]
    while True:
        p = int(np.clip(round(float(period_samples[min(current, n - 1)])), 32, 267))
        expected = current + p
        if expected >= n:
            break
        search_min = max(current + max(16, int(round(0.72 * p))), current + 1)
        search_max = min(n, current + int(round(1.28 * p)) + 1)
        if search_min >= search_max:
            current = expected
            marks.append(current)
            continue
        window = y_seg[search_min:search_max]
        offsets = np.arange(search_min, search_max, dtype=np.float64)
        proximity = 1.0 - 0.15 * np.abs(offsets - expected) / max(1.0, 0.28 * p)
        peak_scale = max(float(np.max(np.abs(window))), 1e-6)
        best = search_min + int(np.argmax((window / peak_scale) + 0.25 * proximity))
        marks.append(best)
        current = best
    return marks


def _td_psola_time_scale(
    y_seg: np.ndarray, f0_sample: np.ndarray, rate: float, sr: int = SAMPLE_RATE
) -> np.ndarray | None:
    """Pitch-preserving TD-PSOLA time scale (`rate > 1` shortens, `rate < 1` lengthens)."""
    n_in = len(y_seg)
    n_out = max(1, int(round(n_in / rate)))
    period = np.clip(sr / np.clip(f0_sample, 60.0, 500.0), 32.0, 267.0)
    marks = _find_pitch_marks_tsm(y_seg, period)
    if len(marks) < 6:
        return None
    marks_arr = np.array(marks, dtype=np.float64)
    synth_out = np.zeros(n_out, dtype=np.float64)
    win_sum = np.zeros(n_out, dtype=np.float64)

    t_syn = float(marks[0]) / rate
    while t_syn < n_out - 8:
        t_ana = float(np.clip(t_syn * rate, 0.0, n_in - 1))
        nearest_idx = int(np.argmin(np.abs(marks_arr - t_ana)))
        ana_center = marks[nearest_idx]
        p = float(period[ana_center])
        half_len = int(np.clip(round(p), 32, 267))
        idx_syn = int(round(t_syn))

        ana_start = ana_center - half_len
        ana_end = ana_center + half_len + 1
        syn_start = idx_syn - half_len
        syn_end = idx_syn + half_len + 1
        left_trim = max(0, -ana_start, -syn_start)
        right_trim = max(0, ana_end - n_in, syn_end - n_out)
        full_len = 2 * half_len + 1
        if left_trim + right_trim < full_len:
            win = np.hanning(full_len)[left_trim : full_len - right_trim]
            grain = y_seg[ana_start + left_trim : ana_end - right_trim].astype(np.float64)
            synth_out[syn_start + left_trim : syn_end - right_trim] += grain * win
            win_sum[syn_start + left_trim : syn_end - right_trim] += win
        t_syn += p

    valid = win_sum > 0.15
    if float(np.mean(valid)) < 0.65:
        return None
    result = np.interp(
        np.linspace(0.0, n_in - 1, n_out),
        np.arange(n_in, dtype=np.float64),
        y_seg.astype(np.float64),
    )
    result[valid] = synth_out[valid] / np.maximum(win_sum[valid], 0.35)
    return np.clip(result, -0.98, 0.98).astype(np.float32)


def _wsola_time_scale(
    y_seg: np.ndarray, rate: float, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """WSOLA fallback preserving F0 and formants on mixed voiced/unvoiced speech."""
    n_in = len(y_seg)
    n_out = max(1, int(round(n_in / rate)))
    win_len = int(round(0.030 * sr))  # 30ms Hann
    syn_hop = int(round(0.015 * sr))  # 15ms hop
    tolerance = int(round(0.010 * sr))  # +-10ms xcorr search
    if n_in < win_len + 16 or n_out < win_len:
        return np.interp(
            np.linspace(0.0, max(0, n_in - 1), n_out),
            np.arange(n_in, dtype=np.float64),
            y_seg.astype(np.float64),
        ).astype(np.float32)

    window = np.hanning(win_len)
    out = np.zeros(n_out, dtype=np.float64)
    w_sum = np.zeros(n_out, dtype=np.float64)

    # First frame pinned at 0
    out[:win_len] += y_seg[:win_len].astype(np.float64) * window
    w_sum[:win_len] += window

    prev_ana = 0
    syn_pos = syn_hop
    while syn_pos + win_len <= n_out:
        nominal_ana = int(round(syn_pos * rate))
        natural_ana = prev_ana + syn_hop
        best_ana = int(np.clip(nominal_ana, 0, n_in - win_len))
        if 0 <= natural_ana <= n_in - win_len:
            ref = y_seg[natural_ana : natural_ana + win_len].astype(np.float64)
            ref_norm = float(np.sqrt(np.dot(ref, ref)))
            if ref_norm > 1e-6:
                lo = max(0, nominal_ana - tolerance)
                hi = min(n_in - win_len, nominal_ana + tolerance)
                best_corr = -1e18
                for cand in range(lo, hi + 1, 2):
                    seg = y_seg[cand : cand + win_len].astype(np.float64)
                    denom = ref_norm * float(np.sqrt(np.dot(seg, seg)))
                    if denom > 1e-6:
                        corr = float(np.dot(ref, seg)) / denom
                        if corr > best_corr:
                            best_corr = corr
                            best_ana = cand
        out[syn_pos : syn_pos + win_len] += (
            y_seg[best_ana : best_ana + win_len].astype(np.float64) * window
        )
        w_sum[syn_pos : syn_pos + win_len] += window
        prev_ana = best_ana
        syn_pos += syn_hop

    # Tail anchor pinned cleanly to n_in - win_len -> n_out - win_len
    tail_syn = n_out - win_len
    tail_ana = n_in - win_len
    out[tail_syn:] += y_seg[tail_ana:].astype(np.float64) * window
    w_sum[tail_syn:] += window

    valid = w_sum > 0.1
    result = np.zeros(n_out, dtype=np.float64)
    result[valid] = out[valid] / w_sum[valid]
    return np.clip(result, -0.98, 0.98).astype(np.float32)


def _tsm_word_segment_with_margins(
    y_seg: np.ndarray,
    word_start_sample: int,
    source_f0: list[PitchFrame],
    rate: float,
    sr: int = SAMPLE_RATE,
    left_margin_sec: float = 0.025,
    right_margin_sec: float = 0.025,
    *,
    protect_left: bool = False,
    protect_right: bool = False,
) -> tuple[np.ndarray, int, int, bool]:
    """Scale interior core while returning exact verbatim margin sizes and change flag."""
    n = len(y_seg)
    if abs(rate - 1.0) <= 1e-4 or n < int(0.08 * sr):
        return y_seg.copy(), 0, 0, False

    left_margin = int(round(left_margin_sec * sr))
    right_margin = int(round(right_margin_sec * sr))
    if n <= left_margin + right_margin + int(0.07 * sr):
        if protect_left or protect_right:
            return y_seg.copy(), 0, 0, False
        left_margin = 0
        right_margin = 0
    core_start = left_margin
    core_end = n - right_margin
    core = y_seg[core_start:core_end]
    core_global_start = word_start_sample + core_start
    core_global_end = word_start_sample + core_end

    # Collect valid F0 inside the interior core
    core_t0 = core_global_start / sr
    core_t1 = core_global_end / sr
    in_core = [f for f in source_f0 if core_t0 - 1e-6 <= f.time <= core_t1 + 1e-6]
    voiced_core = [f for f in in_core if f.voiced and f.f0_hz is not None]
    voiced_ratio = len(voiced_core) / max(1, len(in_core))

    core_scaled: np.ndarray | None = None
    if voiced_ratio >= 0.85 and len(voiced_core) >= 6:
        f_times = np.array([f.time * sr - core_global_start for f in voiced_core], dtype=np.float64)
        f_hz = np.array([float(f.f0_hz) for f in voiced_core], dtype=np.float64)
        f0_sample = np.interp(np.arange(len(core), dtype=np.float64), f_times, f_hz)
        core_scaled = _td_psola_time_scale(core, f0_sample, rate, sr=sr)

    if core_scaled is None:
        core_scaled = _wsola_time_scale(core, rate, sr=sr)

    # Match core RMS to original core
    src_rms = float(np.sqrt(np.mean(core.astype(np.float64) ** 2)))
    out_rms = float(np.sqrt(np.mean(core_scaled.astype(np.float64) ** 2)))
    if src_rms > 1e-5 and out_rms > 1e-5:
        core_scaled = np.clip(core_scaled * (src_rms / out_rms), -0.98, 0.98).astype(np.float32)

    fade = min(240, len(core_scaled) // 4, left_margin, right_margin)
    if fade > 8:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float64)))
        core_scaled[:fade] = (
            y_seg[core_start : core_start + fade].astype(np.float64) * (1.0 - w)
            + core_scaled[:fade].astype(np.float64) * w
        ).astype(np.float32)
        core_scaled[-fade:] = (
            core_scaled[-fade:].astype(np.float64) * (1.0 - w)
            + y_seg[core_end - fade : core_end].astype(np.float64) * w
        ).astype(np.float32)

    if left_margin > 0 or right_margin > 0:
        parts = []
        if left_margin > 0:
            parts.append(y_seg[:core_start])
        parts.append(core_scaled)
        if right_margin > 0:
            parts.append(y_seg[core_end:])
        return np.concatenate(parts).astype(np.float32), left_margin, right_margin, True
    return core_scaled.astype(np.float32), 0, 0, True


def _tsm_word_segment(
    y_seg: np.ndarray,
    word_start_sample: int,
    source_f0: list[PitchFrame],
    rate: float,
    sr: int = SAMPLE_RATE,
    left_margin_sec: float = 0.025,
    right_margin_sec: float = 0.025,
    *,
    protect_left: bool = False,
    protect_right: bool = False,
) -> np.ndarray:
    """Scale interior core while protecting onset/coda boundaries and smoothing splice edges."""
    out, _lm, _rm, _changed = _tsm_word_segment_with_margins(
        y_seg,
        word_start_sample,
        source_f0,
        rate,
        sr=sr,
        left_margin_sec=left_margin_sec,
        right_margin_sec=right_margin_sec,
        protect_left=protect_left,
        protect_right=protect_right,
    )
    return out


def validated_anchored_word_bounds(
    idx: int, alignment: AlignmentAnalysis
) -> tuple[float, float] | None:
    """Return raw-anchored bounds for word `idx`, or `None` (fail closed) if uncertain-adjacent raw bounds are missing/invalid."""
    words = alignment.words
    if idx < 0 or idx >= len(words):
        return None
    word = words[idx]
    if (
        word.status != "aligned"
        or word.start is None
        or word.end is None
        or word.end <= word.start
    ):
        return None
    left_unc = idx > 0 and words[idx - 1].status == "uncertain"
    right_unc = idx + 1 < len(words) and words[idx + 1].status == "uncertain"
    if not (left_unc or right_unc):
        return float(word.start), float(word.end)
    diag_words = alignment.diagnostic_words
    if diag_words is None or len(diag_words) != len(words):
        return None
    w_diag = diag_words[idx]
    if (
        w_diag.word_id != word.id
        or w_diag.status != "aligned"
        or w_diag.raw_start is None
        or w_diag.raw_end is None
    ):
        return None
    raw_s = float(w_diag.raw_start)
    raw_e = float(w_diag.raw_end)
    if (
        raw_s < 0.0
        or raw_e <= raw_s
        or raw_e > alignment.duration_seconds + 1e-6
        or raw_s >= word.end
        or raw_e <= word.start
        or (left_unc and raw_s < word.start - 1e-4)
        or (right_unc and raw_e > word.end + 1e-4)
    ):
        return None
    a_start = max(float(word.start), raw_s) if left_unc else float(word.start)
    a_end = min(float(word.end), raw_e) if right_unc else float(word.end)
    if a_end <= a_start:
        return None
    return a_start, a_end


def validated_guarded_word_bounds(
    idx: int, alignment: AlignmentAnalysis
) -> tuple[float, float] | None:
    """Return 40ms-guarded raw-anchored bounds, or `None` if unverified or collapsed."""
    anchored = validated_anchored_word_bounds(idx, alignment)
    if anchored is None:
        return None
    a_start, a_end = anchored
    words = alignment.words
    left_unc = idx > 0 and words[idx - 1].status == "uncertain"
    right_unc = idx + 1 < len(words) and words[idx + 1].status == "uncertain"
    g_start = a_start + (0.04 if left_unc else 0.0)
    g_end = a_end - (0.04 if right_unc else 0.0)
    if g_end <= g_start:
        return None
    return g_start, g_end


def apply_time_edits(
    y: np.ndarray,
    alignment: AlignmentAnalysis,
    source_f0: list[PitchFrame],
    pause_edits: list[PauseEdit],
    tempo_edits: list[TempoEdit],
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, list[TimeMapSegment], dict[str, tuple[float, float]]]:
    """Assemble output audio from verbatim preserved/protected slices, pause trims, and tempo scales."""
    n_samples = len(y)
    events: list[tuple[int, int, str, object]] = []
    for pe in pause_edits:
        events.append((pe.seg_start_sample, pe.seg_end_sample, "pause_shortened", pe))
    for te in tempo_edits:
        events.append((te.start_sample, te.end_sample, "tempo_adjusted", te))
    events.sort(key=lambda item: item[0])

    # Identify enclosing protected ranges for all uncertain words (including consecutive ones),
    # failing closed over the full adjacent word span when verified raw CTC bounds are absent/invalid.
    raw_protected: list[tuple[int, int]] = []
    n_words = len(alignment.words)
    for idx, word in enumerate(alignment.words):
        if word.status == "uncertain":
            left_end = 0
            for prev_i in range(idx - 1, -1, -1):
                pw = alignment.words[prev_i]
                if pw.status == "aligned" and pw.start is not None and pw.end is not None:
                    prev_anch = validated_anchored_word_bounds(prev_i, alignment)
                    if prev_anch is None:
                        left_end = int(round(pw.start * sr))
                    else:
                        left_end = int(round(prev_anch[1] * sr))
                    break
            right_start = n_samples
            for next_i in range(idx + 1, n_words):
                nw = alignment.words[next_i]
                if nw.status == "aligned" and nw.start is not None and nw.end is not None:
                    next_anch = validated_anchored_word_bounds(next_i, alignment)
                    if next_anch is None:
                        right_start = int(round(nw.end * sr))
                    else:
                        right_start = int(round(next_anch[0] * sr))
                    break
            if right_start > left_end:
                raw_protected.append((left_end, right_start))

    protected_ranges: list[tuple[int, int]] = []
    for r0, r1 in sorted(raw_protected):
        if protected_ranges and r0 <= protected_ranges[-1][1]:
            prev0, prev1 = protected_ranges[-1]
            protected_ranges[-1] = (prev0, max(prev1, r1))
        else:
            protected_ranges.append((r0, r1))

    out_chunks: list[np.ndarray] = []
    segments: list[TimeMapSegment] = []
    cursor_src = 0
    cursor_out = 0

    def _emit_verbatim(s0: int, s1: int, kind: str) -> None:
        nonlocal cursor_out
        if s1 <= s0:
            return
        chunk = y[s0:s1].astype(np.float32, copy=True)
        out_chunks.append(chunk)
        next_out = cursor_out + len(chunk)
        segments.append(
            TimeMapSegment(
                source_start=s0 / sr,
                source_end=s1 / sr,
                output_start=cursor_out / sr,
                output_end=next_out / sr,
                kind=kind,  # type: ignore[arg-type]
                rate=1.0,
            )
        )
        cursor_out = next_out

    def _emit_preserved_splitting_protected(s0: int, s1: int) -> None:
        pos = s0
        for p0, p1 in sorted(protected_ranges):
            if p1 <= pos or p0 >= s1:
                continue
            a = min(s1, max(pos, p0))
            b = min(s1, p1)
            if a > pos:
                _emit_verbatim(pos, a, "preserved")
            if b > a:
                _emit_verbatim(a, b, "protected_uncertain")
            pos = max(pos, b)
        if pos < s1:
            _emit_verbatim(pos, s1, "preserved")

    for ev_s, ev_e, kind, payload in events:
        if ev_s < cursor_src:
            continue
        if ev_s > cursor_src:
            _emit_preserved_splitting_protected(cursor_src, ev_s)
        if kind == "pause_shortened":
            assert isinstance(payload, PauseEdit)
            chunk = _crossfade_shorten_silence(y[ev_s:ev_e], payload.target_samples)
            rate = (ev_e - ev_s) / max(1, len(chunk))
            out_chunks.append(chunk)
            next_out = cursor_out + len(chunk)
            segments.append(
                TimeMapSegment(
                    source_start=ev_s / sr,
                    source_end=ev_e / sr,
                    output_start=cursor_out / sr,
                    output_end=next_out / sr,
                    kind=kind,  # type: ignore[arg-type]
                    rate=round(float(rate), 4),
                )
            )
            cursor_src = ev_e
            cursor_out = next_out
        else:
            assert isinstance(payload, TempoEdit)
            w_idx = payload.word_index
            anchored = validated_anchored_word_bounds(w_idx, alignment)
            if anchored is None:
                _emit_preserved_splitting_protected(ev_s, ev_e)
                cursor_src = ev_e
                continue
            left_uncertain = w_idx > 0 and alignment.words[w_idx - 1].status == "uncertain"
            right_uncertain = (
                w_idx + 1 < len(alignment.words) and alignment.words[w_idx + 1].status == "uncertain"
            )
            a_start, a_end = anchored
            anchor_s = max(ev_s, int(round(a_start * sr))) if left_uncertain else ev_s
            anchor_e = min(ev_e, int(round(a_end * sr))) if right_uncertain else ev_e
            if anchor_s > ev_s:
                _emit_preserved_splitting_protected(ev_s, min(anchor_s, ev_e))
            if anchor_e <= anchor_s:
                if max(ev_s, anchor_s) < ev_e:
                    _emit_preserved_splitting_protected(max(ev_s, anchor_s), ev_e)
                cursor_src = ev_e
                continue
            left_margin_sec = 0.04 if left_uncertain else 0.025
            right_margin_sec = 0.04 if right_uncertain else 0.025
            chunk, actual_left, actual_right, changed = _tsm_word_segment_with_margins(
                y[anchor_s:anchor_e],
                anchor_s,
                source_f0,
                payload.rate,
                sr=sr,
                left_margin_sec=left_margin_sec,
                right_margin_sec=right_margin_sec,
                protect_left=left_uncertain,
                protect_right=right_uncertain,
            )
            if not changed:
                _emit_preserved_splitting_protected(anchor_s, ev_e)
                cursor_src = ev_e
                continue
            core_src_s = anchor_s + actual_left
            core_src_e = anchor_e - actual_right
            if actual_left > 0:
                _emit_preserved_splitting_protected(anchor_s, core_src_s)
            core_end_in_chunk = len(chunk) - actual_right if actual_right > 0 else len(chunk)
            core_chunk = chunk[actual_left:core_end_in_chunk]
            out_chunks.append(core_chunk)
            next_out = cursor_out + len(core_chunk)
            core_rate = (core_src_e - core_src_s) / max(1, len(core_chunk))
            segments.append(
                TimeMapSegment(
                    source_start=core_src_s / sr,
                    source_end=core_src_e / sr,
                    output_start=cursor_out / sr,
                    output_end=next_out / sr,
                    kind=kind,  # type: ignore[arg-type]
                    rate=round(float(core_rate), 4),
                )
            )
            cursor_out = next_out
            if core_src_e < ev_e:
                _emit_preserved_splitting_protected(core_src_e, ev_e)
            cursor_src = ev_e

    if cursor_src < n_samples:
        _emit_preserved_splitting_protected(cursor_src, n_samples)

    y_final = np.concatenate(out_chunks).astype(np.float32) if out_chunks else y.astype(np.float32, copy=True)
    word_bounds: dict[str, tuple[float, float]] = {}
    for w in alignment.words:
        if w.status == "aligned" and w.start is not None and w.end is not None:
            word_bounds[w.id] = (
                map_source_to_output(w.start, segments),
                map_source_to_output(w.end, segments),
            )
    return y_final, segments, word_bounds


def map_source_to_output(t_src: float, time_map: list[TimeMapSegment]) -> float:
    if not time_map:
        return t_src
    if t_src <= time_map[0].source_start:
        return time_map[0].output_start
    for seg in time_map:
        if t_src <= seg.source_end + 1e-9:
            span_src = seg.source_end - seg.source_start
            if span_src <= 1e-9:
                return seg.output_start
            frac = max(0.0, min(1.0, (t_src - seg.source_start) / span_src))
            mapped = seg.output_start + frac * (seg.output_end - seg.output_start)
            return min(seg.output_end, max(seg.output_start, mapped))
    return time_map[-1].output_end


def map_output_to_source(t_out: float, time_map: list[TimeMapSegment]) -> float:
    if not time_map:
        return t_out
    if t_out <= time_map[0].output_start:
        return time_map[0].source_start
    for seg in time_map:
        if t_out <= seg.output_end + 1e-9:
            span_out = seg.output_end - seg.output_start
            if span_out <= 1e-9:
                return seg.source_start
            frac = max(0.0, min(1.0, (t_out - seg.output_start) / span_out))
            mapped = seg.source_start + frac * (seg.source_end - seg.source_start)
            return min(seg.source_end, max(seg.source_start, mapped))
    return time_map[-1].source_end


_SYLLABLE_TOKEN_ESTIMATES = {
    "ai": 4,
    "it": 3,
    "ui": 3,
    "ux": 3,
    "api": 5,
    "ppt": 3,
    "pdf": 4,
    "url": 3,
    "sql": 4,
    "app": 1,
    "web": 1,
    "code": 2,
    "file": 2,
    "data": 3,
    "model": 2,
    "server": 2,
    "project": 4,
    "update": 4,
    "meeting": 2,
    "feedback": 3,
    "upsist": 4,
    "colab": 2,
    "cloud": 4,
    "flutter": 3,
}


def estimate_word_syllables(word_text: str) -> int:
    """Self-contained syllable estimate without importing worker-only alignment module."""
    hangul = len(re.findall(r"[가-힣]", word_text))
    if hangul > 0 and not re.search(r"[A-Za-z0-9]", word_text):
        return hangul
    est = 0
    for tok in re.findall(r"[A-Za-z]+", word_text):
        lower = tok.lower()
        if lower in _SYLLABLE_TOKEN_ESTIMATES:
            est += _SYLLABLE_TOKEN_ESTIMATES[lower]
        elif tok.isupper() and len(tok) <= 5:
            est += len(tok) * 2
        else:
            vowel_groups = len(re.findall(r"[aeiouy]+", lower))
            est += max(1, vowel_groups if vowel_groups > 0 else len(tok) // 2)
    for num in re.findall(r"\d+", word_text):
        est += max(1, min(6, len(num)))
    return max(1, hangul + est)


def plan_tempo_edits(
    y: np.ndarray,
    alignment: AlignmentAnalysis,
    source_f0: list[PitchFrame],
    focus_keywords: tuple[str, ...],
    greeting_stems: tuple[str, ...],
    pause_edits: list[PauseEdit] | tuple[PauseEdit, ...] = (),
    sr: int = SAMPLE_RATE,
) -> list[TempoEdit]:
    """Identify genuinely stretched or rushed aligned words without speeding slow speakers."""
    words = alignment.words
    if not words:
        return []

    multi_syl_ms: list[float] = []
    for idx_w, w in enumerate(words):
        if w.status == "aligned" and w.start is not None and w.end is not None:
            n_syl = estimate_word_syllables(w.text)
            if n_syl >= 2:
                anchored = validated_anchored_word_bounds(idx_w, alignment)
                if anchored is None:
                    continue
                a_s, a_e = anchored
                a_dur = a_e - a_s
                if a_dur > 0.0:
                    multi_syl_ms.append((a_dur * 1000.0) / n_syl)
    multi_syl_count = len(multi_syl_ms)
    median_ms_per_syl = float(np.median(multi_syl_ms)) if multi_syl_count > 0 else 280.0

    if alignment.status == "partial":
        baseline_indices: set[int] = set()
        reliable_guarded_words = 0
        for idx_w, w in enumerate(words):
            if (
                w.status != "aligned"
                or w.confidence < 0.65
                or w.start is None
                or w.end is None
            ):
                continue
            guarded = validated_guarded_word_bounds(idx_w, alignment)
            if guarded is None:
                continue
            g_s, g_e = guarded
            w_guarded_idx = [
                f_idx
                for f_idx, f in enumerate(source_f0)
                if g_s - 1e-6 <= f.time <= g_e + 1e-6
                and f.voiced
                and f.f0_hz is not None
            ]
            baseline_indices.update(w_guarded_idx)
            if (
                len(w_guarded_idx) >= 5
                and (source_f0[w_guarded_idx[-1]].time - source_f0[w_guarded_idx[0]].time) >= 0.04
            ):
                reliable_guarded_words += 1
        aligned_count = sum(1 for w in words if w.status == "aligned")
        low_cov = aligned_count < max(1, math.ceil(len(words) * 0.5))
        min_baseline_frames = 25 if low_cov else 10
        guarded_baseline_hz = [
            float(source_f0[i].f0_hz)
            for i in sorted(baseline_indices)
            if source_f0[i].f0_hz is not None
        ]
        if len(guarded_baseline_hz) < min_baseline_frames or (low_cov and reliable_guarded_words < 2):
            return []
        baseline_f0: float | None = float(np.median(guarded_baseline_hz))
    else:
        voiced_all_hz = [float(f.f0_hz) for f in source_f0 if f.voiced and f.f0_hz is not None]
        baseline_f0 = float(np.median(voiced_all_hz)) if len(voiced_all_hz) >= 10 else None

    stripped_transcript = alignment.transcript.strip()
    transcript_is_greeting = stripped_transcript.endswith(("!", "！")) or any(
        stem in stripped_transcript for stem in greeting_stems
    )

    pause_spans = [(pe.seg_start_sample, pe.seg_end_sample) for pe in pause_edits]
    candidates: list[tuple[TempoEdit, int]] = []
    n_samples = len(y)

    for idx, word in enumerate(words):
        if (
            word.status != "aligned"
            or word.confidence < 0.72
            or word.start is None
            or word.end is None
        ):
            continue
        anchored = validated_anchored_word_bounds(idx, alignment)
        guarded = validated_guarded_word_bounds(idx, alignment)
        if anchored is None or guarded is None:
            continue
        a_start, a_end = anchored
        dur = a_end - a_start
        if dur <= 0.0:
            continue
        left_unc = idx > 0 and words[idx - 1].status == "uncertain"
        right_unc = idx + 1 < len(words) and words[idx + 1].status == "uncertain"
        adj_uncertain = left_unc or right_unc
        left_margin = 0.04 if left_unc else 0.025
        right_margin = 0.04 if right_unc else 0.025
        if adj_uncertain and dur < max(0.16, left_margin + right_margin + 0.08):
            continue
        n_syl = estimate_word_syllables(word.text)
        ms_per_syl = (dur * 1000.0) / n_syl
        s0 = max(0, int(round(a_start * sr)))
        s1 = min(n_samples, int(round(a_end * sr)))
        if s1 - s0 < int(0.12 * sr):
            continue
        if any(not (s1 <= ps or pe <= s0) for ps, pe in pause_spans):
            continue

        clean_word = word.text.strip(".,?!~ ")
        is_focus = any(k in clean_word for k in focus_keywords)
        is_greet = (
            transcript_is_greeting
            or word.text.strip().endswith(("!", "！"))
            or any(stem in clean_word for stem in greeting_stems)
        )
        f0_start, f0_end = guarded
        word_f0_vals = (
            [
                float(f.f0_hz)
                for f in source_f0
                if f0_start - 1e-6 <= f.time <= f0_end + 1e-6
                and f.voiced
                and f.f0_hz is not None
            ]
            if f0_end > f0_start
            else []
        )
        valid_f0 = len(word_f0_vals)
        is_pitch_emphasized = bool(
            baseline_f0 is not None
            and valid_f0 >= 3
            and 12.0 * math.log2(float(np.mean(word_f0_vals)) / baseline_f0) >= 2.0
        )
        is_phrase_final = idx == len(words) - 1 or word.text.strip().endswith((".", "?", "!", "…"))

        in_len = s1 - s0
        m_left = int(round(left_margin * sr))
        m_right = int(round(right_margin * sr))
        if in_len <= m_left + m_right + int(0.07 * sr):
            core_len = in_len
        else:
            core_len = in_len - m_left - m_right

        # 1) Stretched pronunciation shortening (protect slow speakers, pitch emphasis, phrase-final lengthening)
        if multi_syl_count >= 3:
            ratio_req = 1.90 if is_phrase_final else 1.55
            floor_ms = 520.0 if is_phrase_final else 380.0
            is_stretched_outlier = ms_per_syl >= floor_ms and ms_per_syl >= median_ms_per_syl * ratio_req
        else:
            is_stretched_outlier = not is_phrase_final and ms_per_syl >= 560.0

        if (
            not is_focus
            and not is_greet
            and not is_pitch_emphasized
            and dur >= 0.35
            and is_stretched_outlier
            and valid_f0 >= 12
        ):
            target_ms = max(
                260.0, median_ms_per_syl * 1.22 if multi_syl_count >= 3 else 300.0
            )
            rate = float(np.clip(ms_per_syl / target_ms, 1.12, 1.28))
            candidates.append(
                (
                    TempoEdit(
                        word_index=idx,
                        word_id=word.id,
                        start_sample=s0,
                        end_sample=s1,
                        rate=round(rate, 4),
                        kind="stretched_shorten",
                    ),
                    core_len,
                )
            )
            continue

        # 2) Overly rushed polysyllabic relaxation
        if n_syl >= 3 and dur >= 0.18 and ms_per_syl <= 115.0:
            target_ms = min(
                135.0,
                max(125.0, (median_ms_per_syl * 0.85) if multi_syl_count >= 3 else 130.0),
            )
            rate = float(np.clip(ms_per_syl / target_ms, 0.86, 0.92))
            candidates.append(
                (
                    TempoEdit(
                        word_index=idx,
                        word_id=word.id,
                        start_sample=s0,
                        end_sample=s1,
                        rate=round(rate, 4),
                        kind="rushed_relax",
                    ),
                    core_len,
                )
            )

    # Keep total duration strictly within [1.05s, 19.8s]
    projected_samples = n_samples - sum(pe.removed_samples for pe in pause_edits)
    min_samples = int(1.05 * sr)
    max_samples = int(19.8 * sr)
    accepted: list[TempoEdit] = []
    for te, core_len in candidates:
        out_core_len = max(1, int(round(core_len / te.rate)))
        delta = out_core_len - core_len
        if min_samples <= projected_samples + delta <= max_samples:
            accepted.append(te)
            projected_samples += delta
    return accepted
