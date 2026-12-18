"""Use the already-downloaded Drive model; never download weights automatically."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from google.colab import drive

server_dir = globals()['server_dir']
sys.path.insert(0, str(server_dir))
from app.model_files import validate_model_folder  # noqa: E402

globals().pop('UPSIST_LOCAL_MODEL_PATH', None)
os.environ.pop('LLM_MODEL_PATH', None)

DRIVE_MODEL_RELATIVE = 'UPsist/models/Qwen3.5-4B'
LOCAL_MODEL_DIR = Path('/content/upsist-model')

# Stop only the server launched by this notebook before touching model files.
old_server = globals().get('server_process')
if old_server is not None and old_server.poll() is None:
    old_server.kill()
    old_server.wait(timeout=10)

# Reuse the working mount from the previous notebook, including its temporary path.
drive_root = None
candidates = [Path('/content/drive'), *Path('/content').glob('upsist-drive-*')]
for candidate in candidates:
    try:
        if (candidate / 'MyDrive').is_dir():
            drive_root = candidate
            break
    except OSError:
        continue
if drive_root is None:
    # Never delete or mount over an occupied/broken directory.
    drive_root = Path(tempfile.mkdtemp(prefix='upsist-drive-', dir='/content'))
    drive.mount(str(drive_root))

drive_model = drive_root / 'MyDrive' / DRIVE_MODEL_RELATIVE
print('Drive 모델 확인:', drive_model, flush=True)
try:
    drive_weights = validate_model_folder(drive_model)
except (OSError, ValueError, KeyError, TypeError) as exc:
    raise RuntimeError('Drive 연결 또는 모델 파일을 확인해 주세요. 모델은 자동으로 다시 다운로드하지 않습니다.\n'
                       + str(exc)) from exc

files = sorted(path for path in drive_model.iterdir() if path.is_file() and not path.name.startswith('.'))
required_bytes = sum(path.stat().st_size for path in files)
print(f'Drive 모델 확인 완료: 가중치 {len(drive_weights)}개, 전체 {required_bytes / 1e9:.2f} GB')
local_valid = False
try:
    validate_model_folder(LOCAL_MODEL_DIR)
    local_valid = all((LOCAL_MODEL_DIR / path.name).stat().st_size == path.stat().st_size for path in files)
except (OSError, ValueError, KeyError, TypeError):
    pass

if local_valid:
    print('현재 런타임의 모델이 준비되어 있어 복사를 생략합니다.')
else:
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # Reserve space for one temporary shard; old files are not removed up front.
    if shutil.disk_usage('/content').free < required_bytes + 512 * 1024**2:
        raise RuntimeError('Colab 로컬 디스크 여유 공간이 부족합니다. 최소 모델 크기 + 512MB가 필요합니다.')
    started_copy = time.monotonic()
    for index, source in enumerate(files, 1):
        print(f'[{index}/{len(files)}] {source.name} ({source.stat().st_size / 1e9:.2f} GB) 복사 중…', flush=True)
        target = LOCAL_MODEL_DIR / source.name
        temporary = LOCAL_MODEL_DIR / (source.name + '.upsist-copying')
        with source.open('rb') as reader, temporary.open('wb') as writer:
            copied = 0
            next_progress = time.monotonic() + 15
            while chunk := reader.read(8 * 1024**2):
                writer.write(chunk)
                copied += len(chunk)
                if time.monotonic() >= next_progress:
                    print(f'  {copied / 1e9:.2f} GB 복사됨', flush=True)
                    next_progress = time.monotonic() + 15
        if temporary.stat().st_size != source.stat().st_size:
            raise RuntimeError(f'복사한 파일 크기가 다릅니다: {source.name}')
        os.replace(temporary, target)
    validate_model_folder(LOCAL_MODEL_DIR)
    print(f'로컬 복사 및 검증 완료: {time.monotonic() - started_copy:.0f}초')

UPSIST_LOCAL_MODEL_PATH = str(LOCAL_MODEL_DIR)
os.environ['HF_HUB_OFFLINE'] = '1'
print('모델 준비 완료. 다음 서버 시작 셀을 실행하세요.')
