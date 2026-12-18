# SERVER_ZIP_B64 is inserted by build_colab_bundle.py.
import base64
import os
import pathlib
import shutil
import subprocess

VENV_PYTHON = globals()['VENV_PYTHON']
archive_path = pathlib.Path('/content/upsist-server.zip')
archive_path.write_bytes(base64.b64decode(globals()['SERVER_ZIP_B64']))
server_dir = pathlib.Path('/content/upsist-server')
if server_dir.exists():
    shutil.rmtree(server_dir)
server_dir.mkdir()
shutil.unpack_archive(archive_path, server_dir)

subprocess.run(
    [str(VENV_PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check',
     'torch==2.8.0', '--index-url', 'https://download.pytorch.org/whl/cu126'], check=True,
)
subprocess.run(
    [str(VENV_PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check',
     '-r', str(server_dir / 'requirements-llm.txt')], check=True,
)
nvidia_libs = sorted(
    {str(p) for p in pathlib.Path(VENV_PYTHON).parents[1].glob('lib/python*/site-packages/nvidia/*/lib') if p.is_dir()}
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
print('GPU 라이브러리 준비 완료. 다음 셀은 첫 실행 시 모델을 다운로드합니다.')
