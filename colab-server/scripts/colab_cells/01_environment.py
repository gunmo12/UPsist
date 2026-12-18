import pathlib
import shutil
import subprocess
import sys

try:
    gpu_check = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
        capture_output=True, text=True,
    )
except FileNotFoundError as exc:
    raise RuntimeError('Colab 메뉴에서 런타임 → 런타임 유형 변경 → T4 GPU를 선택해 주세요.') from exc
if gpu_check.returncode != 0:
    raise RuntimeError('Colab 메뉴에서 런타임 → 런타임 유형 변경 → T4 GPU를 선택해 주세요.')
print('할당 GPU:', gpu_check.stdout.strip())

VENV = pathlib.Path('/content/upsist-venv')
VENV_PYTHON = VENV / 'bin' / 'python'
VENV_PIP = VENV / 'bin' / 'pip'
if not (VENV_PYTHON.is_file() and VENV_PIP.is_file()):
    if VENV.exists():
        shutil.rmtree(VENV)
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(VENV)], check=True)
    subprocess.run(
        [sys.executable, '-m', 'pip', '--python', str(VENV), 'install', 'pip'], check=True,
    )
subprocess.run([str(VENV_PYTHON), '-m', 'pip', '--version'], check=True)
print('가상환경 준비 완료:', VENV)
