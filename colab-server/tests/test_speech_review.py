import base64
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app import speech_worker as speech
from app.audio_pipeline import wav_bytes


def encoded(samples):
    return base64.b64encode(wav_bytes(np.asarray(samples, dtype='<i2').tobytes())).decode()


def test_dc_noise_is_not_accepted_as_speech():
    with pytest.raises(speech.SpeechInputError, match='작거나'):
        speech._read_audio(encoded(np.full(16000, 2000)))


def test_quiet_speech_gets_bounded_gain_not_clipped():
    t = np.arange(16000) / 16000
    samples = (np.sin(2 * np.pi * 200 * t) * 400).astype('<i2')
    result = speech._read_audio(encoded(samples))
    assert np.sqrt(np.mean(result ** 2)) > np.sqrt(np.mean((samples / 32768) ** 2))
    assert np.max(np.abs(result)) <= 3 * np.max(np.abs(samples / 32768)) + 1e-6
    assert abs(float(result.mean())) < 1e-5


@pytest.mark.parametrize('recognized', ['교수님 하루만 미뤄주세요', '제 직업은 IT 개발자입니다.', '제 직업은 職業입니다.'])
def test_whisper_uses_audio_mask_and_deterministic_beam_decoding(monkeypatch, recognized):
    calls = {}

    class Tensor:
        def to(self, *args, **kwargs):
            return self

    features, mask = Tensor(), Tensor()

    class Processor:
        def __call__(self, y, **kwargs):
            calls['processor'] = kwargs
            return SimpleNamespace(input_features=features, attention_mask=mask)

        def batch_decode(self, ids, **kwargs):
            return [recognized]

    class Model:
        def generate(self, value, **kwargs):
            assert value is features
            calls['generation'] = kwargs
            return [[1]]

    monkeypatch.setitem(
        sys.modules,
        'torch',
        SimpleNamespace(
            Tensor=type('Tensor', (), {}),
            float16='float16',
            inference_mode=nullcontext,
        ),
    )
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoProcessor=object, WhisperForConditionalGeneration=object))
    path = Path('prepared-whisper')
    monkeypatch.setenv('UPSIST_ASR_BACKEND', 'transformers')
    monkeypatch.setattr(speech, 'configured_asr_path', lambda: path)
    monkeypatch.setattr(speech, '_loaded_asr', (path, Processor(), Model(), [5, 9]))
    monkeypatch.setattr(speech, '_detect_speech_chunks', lambda y, sample_rate=16000: [{'start': 0, 'end': len(y)}])
    t = np.arange(16000) / 16000
    if '職業' in recognized:
        with pytest.raises(speech.SpeechInputError, match='외국 문자'):
            speech.transcribe(encoded(np.sin(2 * np.pi * 200 * t) * 8000))
    else:
        result = speech.transcribe(encoded(np.sin(2 * np.pi * 200 * t) * 8000))
        assert result['text'] == recognized
    assert calls['processor']['return_attention_mask'] is True
    assert calls['generation']['attention_mask'] is mask
    assert calls['generation']['num_beams'] == 3
    assert calls['generation']['do_sample'] is False
    assert calls['generation']['language'] == 'ko'
    assert calls['generation']['suppress_tokens'] == [5, 9]
    assert calls['generation']['return_timestamps'] is False


def test_hangul_token_policy_allows_ascii_and_blocks_foreign_scripts():
    class Tokenizer:
        all_special_ids = [0]
        pieces = ['<|endoftext|>', 'IT', 'U에서', '아이티', '개발자', '.', ' ',
                  '\ufffd', '3', 'ＡＩ', '職業', '입니다', '한글A', 'Ｅ', 'こんにちは', '\n']

        def batch_decode(self, rows, **kwargs):
            return [self.pieces[row[0]] for row in rows]

    tokenizer = Tokenizer()
    blocked = speech.hangul_suppress_tokens(tokenizer, len(tokenizer.pieces), [5])
    assert set(blocked) == {5, 9, 10, 13, 14}
    assert not {0, 1, 2, 3, 4, 6, 7, 8, 11, 12, 15}.intersection(blocked)


@pytest.mark.parametrize('text, forbidden', [
    ('안녕하세요. 제 직업은 아이티 개발자 입니다.', False),
    ('제 직업은 IT 개발자입니다.', False),
    ('AI 프로젝트 3시에 시작해요.', False),
    ('hello', False),
    ('ＡＩ', True), ('３시', True), ('Ｅ', True),
    ('직업 職業', True), ('こんにちは', True),
])
def test_generated_transcript_language_check_allows_ascii_and_blocks_other_scripts(text, forbidden):
    assert speech._has_disallowed_script(text) is forbidden


def test_real_silero_vad_rejects_silence_and_pure_hum_without_mutation(monkeypatch):
    monkeypatch.setenv('UPSIST_ASR_VAD', '1')
    t = np.arange(16000, dtype=np.float32) / 16000
    hum = (np.sin(2 * np.pi * 200 * t) * 0.25).astype(np.float32)
    snapshot = hum.copy()

    with pytest.raises(speech.SpeechInputError, match='말소리가 너무 작거나 없어요'):
        speech._extract_speech_for_asr(hum)

    assert np.array_equal(hum, snapshot)


def test_extract_speech_for_asr_copies_audio_and_supports_vad_bypass(monkeypatch):
    source = np.arange(32000, dtype=np.float32) / 32000
    snapshot = source.copy()

    monkeypatch.setenv('UPSIST_ASR_VAD', '0')
    bypassed, meta_off = speech._extract_speech_for_asr(source)
    bypassed[0] = 999.0
    assert np.array_equal(source, snapshot)
    assert meta_off['vad_applied'] is False
    assert len(bypassed) == len(source)

    monkeypatch.setenv('UPSIST_ASR_VAD', '1')
    monkeypatch.setattr(
        speech,
        '_detect_speech_chunks',
        lambda y, sample_rate=16000: [
            {'start': 1000, 'end': 4000},
            {'start': 10000, 'end': 14000},
        ],
    )
    extracted, meta_on = speech._extract_speech_for_asr(source)
    assert np.array_equal(source, snapshot)
    assert meta_on['vad_applied'] is True
    assert meta_on['chunk_count'] == 2
    # Two chunks (3000 + 4000) joined with a 150ms (2400 samples) zero bridge
    assert len(extracted) == 3000 + 2400 + 4000
    assert np.all(extracted[3000:5400] == 0.0)


def test_configured_asr_backend_defaults_to_faster_whisper_with_transformers_rollback(monkeypatch):
    monkeypatch.delenv('UPSIST_ASR_BACKEND', raising=False)
    assert speech.configured_asr_backend() == 'faster_whisper'
    monkeypatch.setenv('UPSIST_ASR_BACKEND', 'faster-whisper')
    assert speech.configured_asr_backend() == 'faster_whisper'
    monkeypatch.setenv('UPSIST_ASR_BACKEND', 'transformers')
    assert speech.configured_asr_backend() == 'transformers'


def test_configured_asr_path_validates_faster_whisper_local_files(monkeypatch, tmp_path):
    monkeypatch.setenv('UPSIST_ASR_BACKEND', 'faster_whisper')
    monkeypatch.setenv('UPSIST_ASR_MODEL_PATH', str(tmp_path))

    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    with pytest.raises(RuntimeError, match='UPSIST_ASR_MODEL_PATH'):
        speech.configured_asr_path()

    (tmp_path / 'model.bin').write_bytes(b'bin')
    (tmp_path / 'tokenizer.json').write_text('{}', encoding='utf-8')
    assert speech.configured_asr_path() == tmp_path


def test_resolve_faster_whisper_runtime_prefers_int8_float16_and_falls_back(monkeypatch):
    fake_ct2 = SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda dev: (
            {'int8_float16', 'float16', 'float32'} if dev == 'cuda' else {'int8', 'float32'}
        ),
    )
    monkeypatch.setitem(sys.modules, 'ctranslate2', fake_ct2)

    dev, ctype, info = speech.resolve_faster_whisper_runtime('auto', 'auto')
    assert (dev, ctype) == ('cuda', 'int8_float16')
    assert info['fallback_reason'] is None

    # Unsupported CUDA compute type falls back cleanly without failing startup
    fake_ct2_no_int8_fp16 = SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda dev: {'float16', 'float32'},
    )
    monkeypatch.setitem(sys.modules, 'ctranslate2', fake_ct2_no_int8_fp16)
    dev2, ctype2, info2 = speech.resolve_faster_whisper_runtime('cuda', 'int8_float16')
    assert (dev2, ctype2) == ('cuda', 'float16')
    assert 'fallback_reason' in info2 and info2['fallback_reason']


def test_hangul_suppress_tokens_hf_allows_ascii_and_blocks_foreign_scripts():
    class FakeHFTokenizer:
        def get_vocab_size(self):
            return 7

        def get_added_tokens_decoder(self):
            return {0: SimpleNamespace(special=True)}

        def decode_batch(self, rows, skip_special_tokens=False):
            pieces = ['<|startoftranscript|>', 'AI', '교수님', '3', 'ＡＩ', '職業', 'あ']
            return [pieces[row[0]] for row in rows]

    suppressed = speech.hangul_suppress_tokens_hf(FakeHFTokenizer())
    assert suppressed[0] == -1
    assert set(suppressed[1:]) == {4, 5, 6}


def test_faster_whisper_backend_transcribes_conservatively_with_hints_toggle(monkeypatch, tmp_path):
    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    (tmp_path / 'model.bin').write_bytes(b'bin')
    (tmp_path / 'tokenizer.json').write_text('{}', encoding='utf-8')

    captured = {}

    class FakeHFTokenizer:
        def get_vocab_size(self):
            return 4

        def get_added_tokens_decoder(self):
            return {0: SimpleNamespace(special=True)}

        def decode_batch(self, rows, skip_special_tokens=False):
            pieces = ['<|endoftext|>', 'UPsist', '안녕하세요', '職業']
            return [pieces[row[0]] for row in rows]

    class FakeWhisperModel:
        def __init__(self, model_path, device, compute_type, local_files_only):
            captured['init'] = (model_path, device, compute_type, local_files_only)
            self.hf_tokenizer = FakeHFTokenizer()

        def transcribe(self, audio, **kwargs):
            captured['transcribe'] = kwargs
            return [SimpleNamespace(text='어 그게 UPsist AI 발표 자료예요.')], SimpleNamespace(language='ko')

    monkeypatch.setitem(sys.modules, 'faster_whisper', SimpleNamespace(WhisperModel=FakeWhisperModel))
    monkeypatch.setitem(
        sys.modules,
        'ctranslate2',
        SimpleNamespace(
            get_cuda_device_count=lambda: 1,
            get_supported_compute_types=lambda dev: {'int8_float16', 'float16', 'float32'},
        ),
    )
    monkeypatch.setenv('UPSIST_ASR_BACKEND', 'faster_whisper')
    monkeypatch.setenv('UPSIST_ASR_MODEL_PATH', str(tmp_path))
    monkeypatch.setenv('UPSIST_ASR_COMPUTE_TYPE', 'int8_float16')
    monkeypatch.setenv('UPSIST_ASR_HINTS', '1')
    monkeypatch.setattr(speech, '_loaded_asr', None)
    monkeypatch.setattr(speech, '_detect_speech_chunks', lambda y, sample_rate=16000: [{'start': 0, 'end': len(y)}])

    t = np.arange(16000) / 16000
    wav_b64 = encoded(np.sin(2 * np.pi * 200 * t) * 8000)
    result = speech.transcribe(wav_b64)

    assert result == {'text': '어 그게 UPsist AI 발표 자료예요.'}
    assert captured['init'] == (str(tmp_path), 'cuda', 'int8_float16', True)
    opts = captured['transcribe']
    assert opts['language'] == 'ko'
    assert opts['task'] == 'transcribe'
    assert opts['vad_filter'] is False
    assert opts['condition_on_previous_text'] is False
    assert opts['no_repeat_ngram_size'] == 0
    assert opts['no_speech_threshold'] == 0.75
    assert opts['hotwords'] == speech.DEFAULT_ASR_HOTWORDS
    assert 'initial_prompt' not in opts
    assert opts['suppress_tokens'] == [-1, 3]

    # Opting out of hints omits hotwords cleanly
    monkeypatch.setenv('UPSIST_ASR_HINTS', '0')
    speech.transcribe(wav_b64)
    assert 'hotwords' not in captured['transcribe']

    speech.unload_asr()


def test_transcribe_enforces_generation_lock(monkeypatch, tmp_path):
    from app import local_llm

    monkeypatch.setenv('UPSIST_ASR_BACKEND', 'transformers')
    monkeypatch.setenv('UPSIST_ASR_MODEL_PATH', str(tmp_path))
    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')

    t = np.arange(16000) / 16000
    wav_b64 = encoded(np.sin(2 * np.pi * 200 * t) * 8000)

    assert local_llm._generation_lock.acquire(blocking=False)
    try:
        with pytest.raises(local_llm.ModelBusyError):
            speech.transcribe(wav_b64)
    finally:
        local_llm._generation_lock.release()


def test_alignment_path_receives_full_untrimmed_audio(monkeypatch):
    from app import alignment, model_server
    from app.schemas import AlignmentAnalysis, ProsodyAnalysisInput

    t = np.arange(16000) / 16000
    wav_b64 = encoded(np.sin(2 * np.pi * 200 * t) * 8000)
    seen_lengths = []

    def fake_align(y, transcript):
        seen_lengths.append(len(y))
        return AlignmentAnalysis(
            transcript=transcript,
            duration_seconds=len(y) / 16000,
            status='unavailable',
            method='test',
            model_revision='none',
            reason='test',
        )

    monkeypatch.setattr(alignment, 'align_local', fake_align)
    # Even if VAD would drop all samples for a 200Hz sine wave, alignment keeps full 16000 samples.
    payload = ProsodyAnalysisInput(schema_version=2, wav_base64=wav_b64, transcript='안녕하세요')
    res = model_server._align_recording(payload)
    assert seen_lengths == [16000]
    assert res.duration_seconds == 1.0
