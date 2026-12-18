import base64
import io
import math
import os
import pathlib
import secrets
import subprocess
import struct
import time
import wave
import requests
from google.colab import userdata

VENV_PYTHON = globals()['VENV_PYTHON']
server_dir = globals()['server_dir']

# Model weights are public. No DeepSeek or Hugging Face API key is required.
try:
    app_token = userdata.get('UPSIST_ACCESS_TOKEN')
except Exception:
    app_token = None
app_token = (app_token or '').strip() or secrets.token_urlsafe(32)
os.environ['UPSIST_ACCESS_TOKEN'] = app_token
os.environ['LLM_MODEL_ID'] = 'Qwen/Qwen3.5-4B'
local_model = globals().get('UPSIST_LOCAL_MODEL_PATH')
if local_model:
    os.environ['LLM_MODEL_PATH'] = str(local_model)
else:
    os.environ.pop('LLM_MODEL_PATH', None)
os.environ['PYTHONUNBUFFERED'] = '1'
nvidia_libs = sorted(
    {str(p) for p in pathlib.Path(VENV_PYTHON).parents[1].glob('lib/python*/site-packages/nvidia/*/lib') if p.is_dir()}
)
if nvidia_libs:
    existing_ld = [p for p in os.environ.get('LD_LIBRARY_PATH', '').split(':') if p]
    os.environ['LD_LIBRARY_PATH'] = ':'.join(
        nvidia_libs + [p for p in existing_ld if p not in nvidia_libs]
    )

previous_server = globals().get('server_process')
if previous_server is not None and previous_server.poll() is None:
    previous_server.terminate()
    try:
        previous_server.wait(timeout=5)
    except subprocess.TimeoutExpired:
        previous_server.kill()
        previous_server.wait(timeout=5)

server_log_path = pathlib.Path('/content/upsist-server.log')
with server_log_path.open('w') as server_log:
    server_process = subprocess.Popen(
        [str(VENV_PYTHON), '-m', 'uvicorn', 'app.main:app',
         '--host', '127.0.0.1', '--port', '8000', '--log-level', 'info'],
        cwd=server_dir, stdout=server_log, stderr=subprocess.STDOUT,
    )
local_url = 'http://127.0.0.1:8000'
auth_headers = {'Authorization': 'Bearer ' + app_token}
deadline = time.monotonic() + 900
next_progress = 0
log_offset = 0
started_loading = time.monotonic()
print('로컬 모델을 4비트로 GPU에 로딩합니다.' if local_model else
      '모델 다운로드 및 4비트 로딩 중입니다. 첫 실행은 수분 걸릴 수 있습니다.')
while time.monotonic() < deadline:
    if server_process.poll() is not None:
        raise RuntimeError('서버 시작 실패:\n' + server_log_path.read_text(errors='replace')[-4000:])
    try:
        local_health = requests.get(local_url + '/health', headers=auth_headers, timeout=2)
        local_health.raise_for_status()
        break
    except requests.RequestException:
        if time.monotonic() >= next_progress:
            with server_log_path.open(errors='replace') as log_reader:
                log_reader.seek(log_offset)
                new_log = log_reader.read()
                log_offset = log_reader.tell()
            if new_log.strip():
                print(new_log.rstrip())
            print(f'모델 준비 대기: {time.monotonic() - started_loading:.0f}초', flush=True)
            next_progress = time.monotonic() + 15
        time.sleep(1)
else:
    server_process.terminate()
    try:
        server_process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        server_process.kill()
        server_process.wait(timeout=5)
    raise RuntimeError('15분 안에 모델이 준비되지 않아 서버를 중지했습니다. 마지막 로그:\n'
                       + server_log_path.read_text(errors='replace')[-4000:])
print('모델 상태:', local_health.json())
subprocess.run(
    ['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader'], check=True,
)

# Verify actual local GPU generation before opening the public tunnel.
started = time.monotonic()
analysis_smoke = requests.post(
    local_url + '/analyze', headers=auth_headers,
    json={'situation': '교수님께 과제 제출 기한을 하루 연장해 달라고 부탁합니다.',
          'message': '교수님 하루만 미뤄주시면 안돼요?'}, timeout=90,
)
if not analysis_smoke.ok:
    raise RuntimeError('실제 모델 선택지 테스트 실패: ' + analysis_smoke.text[:500])
print('실제 모델 선택지:', analysis_smoke.json())
print(f'추천 응답 시간: {time.monotonic() - started:.1f}초')
started = time.monotonic()
smoke = requests.post(
    local_url + '/rewrite', headers=auth_headers,
    json={'situation': '교수님께 과제 제출 기한을 하루 연장해 달라고 부탁합니다.',
          'message': '교수님 하루만 미뤄주시면 안돼요?', 'recipient': '교수님',
          'purpose': '기한 연장 부탁', 'tone': '정중하게'}, timeout=90,
)
if not smoke.ok:
    raise RuntimeError('실제 모델 교정 테스트 실패: ' + smoke.text[:500])
print('실제 모델 교정 결과:', smoke.json())
print(f'교정 응답 시간: {time.monotonic() - started:.1f}초')

# Warm up acoustic analysis with synthetic data, never a user's recording.
voice_buffer = io.BytesIO()
with wave.open(voice_buffer, 'wb') as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(b''.join(struct.pack('<h', int(10000 * math.sin(2 * math.pi * 200 * n / 16000)))
                            for n in range(32000)))
voice_smoke = requests.post(
    local_url + '/voice/analyze', headers=auth_headers,
    json={'wav_base64': base64.b64encode(voice_buffer.getvalue()).decode('ascii'),
          'transcript': '안녕하세요'}, timeout=90,
)
if not voice_smoke.ok:
    raise RuntimeError('음성 분석 테스트 실패: ' + voice_smoke.text[:500])
voice_data = voice_smoke.json()
if voice_data.get('pitch_median_hz') is None or abs(voice_data['pitch_median_hz'] - 200) > 10:
    raise RuntimeError('합성 200Hz 파형의 음높이 검사에 실패했습니다.')
subprocess.run(
    [str(VENV_PYTHON), '-c',
     'import numpy as np, torch; from scipy.signal import butter, sosfiltfilt; '
     'from app.alignment import _compute_speech_rms_10ms, _refine_word_spans_with_acoustics, _decode_greedy_char_spans; '
     't = np.arange(16000, dtype=np.float32) / 16000.0; '
     'y = np.where((t >= 0.15) & (t <= 0.45), 0.25 * np.sin(2 * np.pi * 200.0 * t), 0.0).astype(np.float32); '
     'rms = _compute_speech_rms_10ms(y, sr=16000); assert rms.size >= 50 and np.all(np.isfinite(rms)); '
     'ref = _refine_word_spans_with_acoustics(y, [(0.24, 0.26)], ["aligned"], [], 1.0); '
     'assert ref[0] is not None and ref[0][1] > ref[0][0]; '
     'dev = "cuda" if torch.cuda.is_available() else "cpu"; '
     'spans = _decode_greedy_char_spans(torch.zeros((8, 4), device=dev), {"<pad>": 0, "|": 1, "아": 2, "니": 3}, 0, 1); '
     'assert isinstance(spans, list)'],
    cwd=server_dir, check=True,
)
print('음성 분석 준비 완료: 합성 200Hz / 2초 파형 및 경계 보정 검사 통과')
