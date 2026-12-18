"""Read the server source from the existing Drive folder, never from embedded ZIP bytes."""
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile

from google.colab import drive

VENV_PYTHON = globals()['VENV_PYTHON']
running_server = globals().get('server_process')
if running_server is not None and running_server.poll() is None:
    raise RuntimeError('실행 중인 서버를 중지한 뒤 다시 실행하세요. 실행 중인 코드는 교체하지 않습니다.')

# Reuse a working mount; never remove or mount over an occupied/broken folder.
drive_root = None
for candidate in [Path('/content/drive'), *Path('/content').glob('upsist-drive-*')]:
    try:
        if (candidate / 'MyDrive').is_dir():
            drive_root = candidate
            break
    except OSError:
        continue
if drive_root is None:
    drive_root = Path(tempfile.mkdtemp(prefix='upsist-drive-', dir='/content'))
    drive.mount(str(drive_root))

DRIVE_SERVER_RELATIVE = 'UPsist/UPsist-Drive-Server'
source_dir = drive_root / 'MyDrive' / DRIVE_SERVER_RELATIVE
required_files = [
    'requirements-worker.txt', 'app/__init__.py', 'app/config.py', 'app/schemas.py',
    'app/local_llm.py', 'app/model_files.py', 'app/model_server.py', 'app/speech_worker.py', 'app/alignment.py',
    'app/thread_jobs.py',
]
missing = [name for name in required_files if not (source_dir / name).is_file()]
if missing:
    raise FileNotFoundError(f'Drive 서버 폴더에 필요한 파일이 없습니다: {source_dir}\n누락: {missing}')

# Copy only the known source files; never copy credentials, recordings or weights here.
server_dir = Path('/content/upsist-model-server')
(server_dir / 'app').mkdir(parents=True, exist_ok=True)
for name in required_files:
    shutil.copy2(source_dir / name, server_dir / name)
print('Drive 서버 코드 복사 완료:', source_dir, '→', server_dir, flush=True)

subprocess.run(
    [str(VENV_PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check',
     'torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cu126'], check=True,
)
subprocess.run(
    [str(VENV_PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check',
     '-r', str(server_dir / 'requirements-worker.txt')], check=True,
)
nvidia_libs = sorted(
    {str(p) for p in Path(VENV_PYTHON).parents[1].glob('lib/python*/site-packages/nvidia/*/lib') if p.is_dir()}
)
if nvidia_libs:
    existing_ld = [p for p in os.environ.get('LD_LIBRARY_PATH', '').split(':') if p]
    os.environ['LD_LIBRARY_PATH'] = ':'.join(
        nvidia_libs + [p for p in existing_ld if p not in nvidia_libs]
    )
    print('CUDA 라이브러리 경로 등록:', len(nvidia_libs), '개', flush=True)
subprocess.run(
    [str(VENV_PYTHON), '-c',
     'import torch; from transformers import Qwen3_5ForConditionalGeneration; '
     'assert torch.cuda.is_available(), "CUDA GPU를 사용할 수 없습니다."; '
     'print("Torch:", torch.__version__, "GPU:", torch.cuda.get_device_name(0))'], check=True,
)
print('라이브러리 준비 완료. 다음 셀에서 기존 Drive 모델을 복사합니다.')

# Additional ASR weights stay in the existing Drive model tree; copy to local disk only.
# Default to 'faster_whisper' (large-v3-turbo CTranslate2); set UPSIST_ASR_BACKEND='transformers' to roll back to whisper-small.
ASR_BACKEND = (
    os.environ.get('UPSIST_ASR_BACKEND', 'faster_whisper').strip().lower().replace('-', '_')
    or 'faster_whisper'
)
os.environ['UPSIST_ASR_BACKEND'] = ASR_BACKEND
os.environ.setdefault('UPSIST_ASR_VAD', '1')

if ASR_BACKEND == 'faster_whisper':
    os.environ.setdefault('UPSIST_ASR_COMPUTE_TYPE', 'int8_float16')
    asr_drive = drive_root / 'MyDrive/UPsist/models/faster-whisper-large-v3-turbo'
    asr_local = Path('/content/upsist-faster-whisper-large-v3-turbo')
    required_asr_files = ('model.bin', 'config.json', 'tokenizer.json')
    missing_asr = [name for name in required_asr_files if not (asr_drive / name).is_file()]
    if missing_asr:
        raise FileNotFoundError(
            f'Drive에 faster-whisper-large-v3-turbo 모델 파일이 없습니다: {asr_drive}\n누락: {missing_asr}'
        )
    shutil.copytree(asr_drive, asr_local, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.cache'))
    subprocess.run(
        [str(VENV_PYTHON), '-c',
         'import ctypes, ctranslate2; ctypes.CDLL("libcublas.so.12"); '
         'print("CTranslate2 CUDA compute types:", '
         'sorted(ctranslate2.get_supported_compute_types("cuda")))'],
        check=True,
    )
    os.environ['UPSIST_ASR_MODEL_PATH'] = str(asr_local)
    print('Drive faster-whisper 모델 준비 완료:', asr_local)
else:
    asr_drive = drive_root / 'MyDrive/UPsist/models/whisper-small'
    asr_local = Path('/content/upsist-whisper-small')
    if not (asr_drive / '.upsist-complete').is_file():
        subprocess.run([str(VENV_PYTHON), '-c',
            "from huggingface_hub import snapshot_download; "
            "snapshot_download('openai/whisper-small', local_dir='/content/upsist-whisper-small', "
            "allow_patterns=['*.json','*.txt','*.safetensors'])"], check=True)
        shutil.copytree(asr_local, asr_drive, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.cache'))
        (asr_drive / '.upsist-complete').write_text('complete')
    else:
        shutil.copytree(asr_drive, asr_local, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.cache'))
    os.environ['UPSIST_ASR_MODEL_PATH'] = str(asr_local)
    print('Drive Whisper 받아쓰기 모델 준비 완료:', asr_local)

# Optional alignment candidate: operator-prepared local files only. No new download.
ALIGNMENT_BACKEND = (
    os.environ.get('UPSIST_ALIGNMENT_BACKEND', 'qwen3_forced_aligner').strip().lower().replace('-', '_')
    or 'qwen3_forced_aligner'
)
os.environ.pop('UPSIST_ALIGNMENT_MODEL_PATH', None)


def _ensure_safe_local_dir(base_dir: Path, leaf_name: str) -> Path:
    if base_dir.parent.is_symlink() or base_dir.is_symlink():
        raise ValueError('로컬 스테이징 디렉터리가 심볼릭 링크입니다.')
    base_dir.mkdir(parents=True, exist_ok=True)
    if base_dir.is_symlink() or not base_dir.is_dir():
        raise ValueError('로컬 스테이징 디렉터리가 유효하지 않습니다.')
    dest_dir = base_dir / leaf_name
    if dest_dir.is_symlink():
        raise ValueError('로컬 스테이징 리비전 디렉터리가 심볼릭 링크입니다.')
    dest_dir.mkdir(exist_ok=True)
    if dest_dir.is_symlink() or not dest_dir.is_dir():
        raise ValueError('로컬 스테이징 리비전 디렉터리가 유효하지 않습니다.')
    resolved_base = base_dir.resolve(strict=True)
    resolved_dest = dest_dir.resolve(strict=True)
    try:
        resolved_dest.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError('로컬 스테이징 디렉터리 경계를 벗어났습니다.') from exc
    return dest_dir


def _copy_alignment_file_staged(
    source: Path,
    destination: Path,
    allowed_root: Path,
    allowed_dest_root: Path | None = None,
) -> None:
    if source.is_symlink():
        raise ValueError(f'허용되지 않는 모델 파일 형식: {source.name}')
    source_stat = source.lstat()
    if not stat.S_ISREG(source_stat.st_mode):
        raise ValueError(f'허용되지 않는 모델 파일 형식: {source.name}')
    if source_stat.st_size == 0:
        raise ValueError(f'빈 모델 파일: {source.name}')
    resolved_root = allowed_root.resolve(strict=True)
    resolved_src = source.resolve(strict=True)
    try:
        resolved_src.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError('모델 디렉터리 밖 파일은 복사할 수 없습니다.') from exc
    if destination.parent.is_symlink() or not destination.parent.is_dir():
        raise ValueError('대상 디렉터리가 유효하지 않거나 심볼릭 링크입니다.')
    if allowed_dest_root is not None:
        if allowed_dest_root.is_symlink() or not allowed_dest_root.is_dir():
            raise ValueError('허용된 대상 루트 디렉터리가 유효하지 않습니다.')
        resolved_dest_root = allowed_dest_root.resolve(strict=True)
        resolved_dest_parent = destination.parent.resolve(strict=True)
        try:
            resolved_dest_parent.relative_to(resolved_dest_root)
        except ValueError as exc:
            raise ValueError('대상 디렉터리가 허용된 스테이징 경계를 벗어났습니다.') from exc
    if destination.is_symlink():
        raise ValueError(f'대상 경로가 심볼릭 링크입니다: {destination.name}')
    if destination.is_file():
        copied = destination.lstat()
        if (copied.st_size, copied.st_mtime_ns) == (source_stat.st_size, source_stat.st_mtime_ns):
            return
    staging_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=destination.name + '.',
            suffix='.part',
            delete=False,
        ) as staging_file:
            staging_path = Path(staging_file.name)
            with resolved_src.open('rb') as src_handle:
                shutil.copyfileobj(src_handle, staging_file)
        if staging_path.lstat().st_size != source_stat.st_size:
            raise OSError(f'복사가 완료되지 않은 파일: {source.name}')
        os.utime(staging_path, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        os.replace(staging_path, destination)
        staging_path = None
    finally:
        if staging_path is not None:
            staging_path.unlink(missing_ok=True)


def _stage_qwen3_aligner(root: Path, local_base: Path | None = None) -> Path:
    qwen_drive = root / 'MyDrive/UPsist/models/Qwen3-ForcedAligner-0.6B-hf'
    if qwen_drive.is_symlink():
        raise ValueError('모델 디렉터리가 심볼릭 링크입니다.')
    rev_path = qwen_drive / 'upsist-model-revision.txt'
    cfg_path = qwen_drive / 'config.json'
    st_path = qwen_drive / 'model.safetensors'
    st_idx_path = qwen_drive / 'model.safetensors.index.json'
    for check_path in (rev_path, cfg_path, st_path, st_idx_path):
        if check_path.is_symlink():
            raise ValueError(f'허용되지 않는 모델 파일 형식: {check_path.name}')
    revision = rev_path.read_text().strip()
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('40자리 모델 리비전이 필요합니다.')
    if not cfg_path.is_file():
        raise FileNotFoundError('config.json이 없습니다.')
    if not (st_path.is_file() or st_idx_path.is_file()):
        raise FileNotFoundError('safetensors 모델 파일이 없습니다.')
    base = local_base if local_base is not None else Path('/content/upsist-alignment-qwen3')
    qwen_local = _ensure_safe_local_dir(base, revision)
    print('Qwen3 한국어 시간 정렬 모델의 로컬 사본을 준비합니다.', flush=True)
    for entry in sorted(qwen_drive.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            raise ValueError(f'허용되지 않는 모델 파일 형식: {entry.name}')
        if entry.name.startswith('.') or not entry.is_file():
            continue
        _copy_alignment_file_staged(
            entry,
            qwen_local / entry.name,
            allowed_root=qwen_drive,
            allowed_dest_root=qwen_local,
        )
    return qwen_local


def _stage_wav2vec2_aligner(root: Path, local_base: Path | None = None) -> Path:
    alignment_drive = root / 'MyDrive/UPsist/models/wav2vec2-large-xlsr-korean'
    if alignment_drive.is_symlink():
        raise ValueError('모델 디렉터리가 심볼릭 링크입니다.')
    rev_path = alignment_drive / 'upsist-model-revision.txt'
    if rev_path.is_symlink():
        raise ValueError(f'허용되지 않는 모델 파일 형식: {rev_path.name}')
    revision = rev_path.read_text().strip()
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('40자리 모델 리비전이 필요합니다.')
    base = local_base if local_base is not None else Path('/content/upsist-alignment')
    alignment_local = _ensure_safe_local_dir(base, revision)
    alignment_files = (
        'config.json', 'preprocessor_config.json', 'tokenizer_config.json',
        'vocab.json', 'model.safetensors', 'upsist-model-revision.txt',
    )
    print('한국어 시간 정렬 모델의 로컬 사본을 준비합니다.', flush=True)
    for name in alignment_files:
        src_file = alignment_drive / name
        if src_file.is_symlink():
            raise ValueError(f'허용되지 않는 모델 파일 형식: {name}')
        _copy_alignment_file_staged(
            src_file,
            alignment_local / name,
            allowed_root=alignment_drive,
            allowed_dest_root=alignment_local,
        )
    return alignment_local


if ALIGNMENT_BACKEND in ('qwen3', 'qwen3_forced_aligner'):
    try:
        alignment_local = _stage_qwen3_aligner(drive_root)
    except (OSError, ValueError) as qwen_exc:
        print(f'Qwen3 시간 정렬 모델 미준비({qwen_exc}); wav2vec2_ctc 로컬 사본으로 폴백합니다.', flush=True)
        try:
            alignment_local = _stage_wav2vec2_aligner(drive_root)
        except (OSError, ValueError) as exc:
            print(f'한국어 시간 정렬 모델 미준비: {exc}. 원본 F0 분석을 계속 사용할 수 있습니다.')
        else:
            os.environ['UPSIST_ALIGNMENT_MODEL_PATH'] = str(alignment_local)
            os.environ['UPSIST_ALIGNMENT_BACKEND'] = 'wav2vec2_ctc'
            print('한국어 시간 정렬 모델(wav2vec2_ctc)의 로컬 사본 준비 완료')
    else:
        os.environ['UPSIST_ALIGNMENT_MODEL_PATH'] = str(alignment_local)
        os.environ['UPSIST_ALIGNMENT_BACKEND'] = 'qwen3_forced_aligner'
        print('Qwen3 한국어 시간 정렬 모델의 로컬 사본 준비 완료')
else:
    try:
        alignment_local = _stage_wav2vec2_aligner(drive_root)
    except (OSError, ValueError) as exc:
        print(f'한국어 시간 정렬 모델 미준비: {exc}. 원본 F0 분석을 계속 사용할 수 있습니다.')
    else:
        os.environ['UPSIST_ALIGNMENT_MODEL_PATH'] = str(alignment_local)
        os.environ['UPSIST_ALIGNMENT_BACKEND'] = 'wav2vec2_ctc'
        print('한국어 시간 정렬 모델(wav2vec2_ctc)의 로컬 사본 준비 완료')
