"""Build the model-only notebook, without changing either existing notebook."""
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "UPsist_Colab_Model_Only.ipynb"
ARCHIVE = ROOT / "UPsist-Model-Worker.zip"
WORKER_FILES = ["requirements-worker.txt", "app/__init__.py", "app/config.py",
                "app/schemas.py", "app/local_llm.py", "app/model_files.py", "app/model_server.py",
                "app/speech_worker.py", "app/alignment.py", "app/thread_jobs.py"]


def build() -> dict:
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in WORKER_FILES:
            archive.writestr(name, (ROOT / name).read_text(encoding="utf-8"))
    ARCHIVE.write_bytes(archive_buffer.getvalue())
    cells = []

    def add(kind: str, text: str) -> None:
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True),
                "id": f"upsist-model-{len(cells):02d}"}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", "# UPsist · Drive 모델 전용 Colab\n\n"
        "Flutter → 고정 API 서버(Cloud Run) → 이 Colab의 Qwen 추론 서버.\n\n"
        "**주의: Colab은 상시 앱 서버용 호스팅이 아닙니다. 무료 런타임에서 노트북 UI 대신 "
        "외부 UI로 주로 사용하는 작업은 제한·종료될 수 있습니다. "
        "[공식 정책](https://research.google.com/colaboratory/faq.html)을 확인하세요. "
        "공개 운영에는 전용 GPU 호스팅이 필요합니다.**\n\n"
        "**T4 GPU**를 선택하고 다섯 코드 셀을 위에서부터 실행하세요. "
        "기존 서버 노트북은 먼저 중지하고 새 런타임에서 실행하세요.\n\n"
        "서버 코드 위치: `MyDrive/UPsist/UPsist-Drive-Server`. 2번 셀에서 Drive를 연결하고 "
        "필요한 Python 파일을 로컬로 복사합니다. 노트북에는 서버 ZIP이나 Base64를 넣지 않습니다.\n\n"
        "Drive 모델 위치: `MyDrive/UPsist/models/Qwen3.5-4B`. 모델은 읽기만 하며 "
        "로컬로 복사·검사합니다. 모델이 없거나 불완전하면 다운로드하지 않고 중단합니다.\n\n"
        "4번 셀은 Colab 보안 비밀 `UPSIST_MODEL_TOKEN`을 읽습니다. 없으면 숨김 입력을 요청합니다. "
        "Cloud Run의 **모델 토큰과 같은 값**(32자 이상)을 사용하세요. "
        "앱 접근 토큰과는 다른 값이어야 합니다. 토큰은 출력하지 않습니다.\n\n"
        "이 서버에는 앱 공개 API가 없습니다. 앱에는 이 주소/토큰을 넣지 마세요. "
        "Whisper 받아쓰기와 선택적 한국어 시간 정렬 후보를 처리합니다. 원본 F0 분석과 수동 음정 조절은 API 서버가 처리합니다. "
        "네 구간 자동 억양 변조는 중단했으며, 자연스러운 연속 억양 합성은 실제 녹음 검증 전입니다. "
        "정렬 후보 모델은 자동 다운로드하지 않습니다. docs/prosody-v2-validation.md를 확인하세요.\n")

    environment = (ROOT / "scripts/colab_cells/01_environment.py").read_text(encoding="utf-8")
    install = (ROOT / "scripts/model_cells/02_install_from_drive.py").read_text(encoding="utf-8")
    model = (ROOT / "scripts/drive_cells/03_drive_model.py").read_text(encoding="utf-8")
    start = (ROOT / "scripts/colab_cells/03_server.py").read_text(encoding="utf-8")
    start = start.split("# Warm up acoustic analysis", 1)[0]
    for unused in ["import base64\n", "import io\n", "import math\n", "import secrets\n",
                   "import struct\n", "import wave\n"]:
        start = start.replace(unused, "")
    start = start.replace("# Model weights are public. No DeepSeek or Hugging Face API key is required.",
                          "# Keep this credential stable across runtimes; never print it.")
    start = start.replace("app_token = userdata.get('UPSIST_ACCESS_TOKEN')", "app_token = userdata.get('UPSIST_MODEL_TOKEN')")
    start = start.replace("app_token = (app_token or '').strip() or secrets.token_urlsafe(32)",
                          "from getpass import getpass\napp_token = (app_token or '').strip() or getpass('모델 토큰 (32자 이상): ').strip()\n"
                          "if len(app_token) < 32:\n    raise RuntimeError('모델 토큰은 32자 이상이어야 합니다.')")
    start = start.replace("os.environ['UPSIST_ACCESS_TOKEN'] = app_token", "os.environ['UPSIST_MODEL_TOKEN'] = app_token")
    start = start.replace("'app.main:app'", "'app.model_server:app'")
    start = start.replace("local_url + '/analyze'", "local_url + '/infer/analyze'")
    start = start.replace("local_url + '/rewrite'", "local_url + '/infer/rewrite'")
    start = ("if not globals().get('UPSIST_LOCAL_MODEL_PATH'):\n"
             "    raise RuntimeError('먼저 3번 Drive 모델 준비를 완료하세요.')\n\n") + start
    start += (
        "\n# Health alone cannot detect a stale worker or missing alignment runtime dependencies.\n"
        "v2_probe = requests.post(local_url + '/infer/alignment/v2', "
        "headers=auth_headers, json={}, timeout=10)\n"
        "if v2_probe.status_code != 422:\n"
        "    raise RuntimeError('Colab v2 시간 정렬 경로가 준비되지 않았습니다. "
        "Drive 서버 코드를 갱신하고 2번 셀부터 다시 실행하세요.')\n"
        "subprocess.run(\n"
        "    [str(VENV_PYTHON), '-c',\n"
        "     'import numpy as np, torch; from scipy.signal import butter, sosfiltfilt; '\n"
        "     'from app.alignment import _compute_speech_rms_10ms, _refine_word_spans_with_acoustics, _decode_greedy_char_spans; '\n"
        "     't = np.arange(16000, dtype=np.float32) / 16000.0; '\n"
        "     'y = np.where((t >= 0.15) & (t <= 0.45), 0.25 * np.sin(2 * np.pi * 200.0 * t), 0.0).astype(np.float32); '\n"
        "     'rms = _compute_speech_rms_10ms(y, sr=16000); assert rms.size >= 50 and np.all(np.isfinite(rms)); '\n"
        "     'ref = _refine_word_spans_with_acoustics(y, [(0.24, 0.26)], [\"aligned\"], [], 1.0); '\n"
        "     'assert ref[0] is not None and ref[0][1] > ref[0][0]; '\n"
        "     'dev = \"cuda\" if torch.cuda.is_available() else \"cpu\"; '\n"
        "     'spans = _decode_greedy_char_spans(torch.zeros((8, 4), device=dev), {\"<pad>\": 0, \"|\": 1, \"아\": 2, \"니\": 3}, 0, 1); '\n"
        "     'assert isinstance(spans, list)'],\n"
        "    cwd=server_dir, check=True,\n"
        ")\n"
        "if os.environ.get('UPSIST_ALIGNMENT_MODEL_PATH', '').strip():\n"
        "    import base64 as _b64, io as _io, math as _math, struct as _struct, wave as _wave\n"
        "    _buf = _io.BytesIO()\n"
        "    with _wave.open(_buf, 'wb') as _w:\n"
        "        _w.setnchannels(1); _w.setsampwidth(2); _w.setframerate(16000)\n"
        "        _w.writeframes(b''.join(_struct.pack('<h', int(8000 * _math.sin(2 * _math.pi * 200 * n / 16000))) for n in range(16000)))\n"
        "    _align_smoke = requests.post(\n"
        "        local_url + '/infer/alignment/v2',\n"
        "        headers=auth_headers,\n"
        "        json={'schema_version': 2, 'wav_base64': _b64.b64encode(_buf.getvalue()).decode('ascii'), 'transcript': '안녕하세요', 'language': 'ko'},\n"
        "        timeout=60,\n"
        "    )\n"
        "    if not _align_smoke.ok:\n"
        "        raise RuntimeError(f'시간 정렬 v2 실행 검사 실패: HTTP {_align_smoke.status_code}')\n"
        "    _align_body = _align_smoke.json()\n"
        "    if _align_body.get('status') == 'failed':\n"
        "        raise RuntimeError(f\"시간 정렬 v2 실행 오류: {_align_body.get('error_code')} ({_align_body.get('reason')})\")\n"
        "print('시간 정렬 v2 경로·의존성·경계 보정 검사 통과')\n"
    )
    tunnel = (ROOT / "scripts/colab_cells/04_tunnel.py").read_text(encoding="utf-8")
    tunnel = tunnel[:tunnel.index("print('공개 상태:")]
    tunnel += ("print('모델 서버 상태:', public_health_body)\n"
               "print('Cloud Run에 설정할 UPSIST_MODEL_URL:', public_url)\n"
               "print('모델 토큰은 출력하지 않습니다. 최신 앱은 고정 API에 Firebase 익명 인증으로 자동 연결합니다.')\n"
               "print('Colab 재시작으로 주소가 바뀌면 Cloud Run의 UPSIST_MODEL_URL만 갱신하세요.')\n")
    for title, source in [("1 · GPU와 가상환경", environment), ("2 · Drive 서버 코드와 라이브러리", install),
                          ("3 · Drive 연결 및 모델 복사", model), ("4 · 모델 로딩과 실제 추론 검사", start),
                          ("5 · 모델 서버 연결 주소", tunnel)]:
        add("markdown", "## " + title + "\n")
        add("code", source)
    add("markdown", "## 종료 및 보안\n\n"
        "추론에 사용된 텍스트/모델 토큰을 출력에 남겨 공유하지 마세요. "
        "이 노트북은 예제 문장으로 GPU 추론을 검사합니다. 토큰과 사용자 기록은 Drive에 저장하지 않습니다.\n\n"
        "Cloudflare Quick Tunnel은 임시 개발용입니다. Colab 세션/터널이 종료되면 교정이 중단됩니다. "
        "상용 서비스에는 상시 GPU 호스팅으로 교체해야 합니다. "
        "Google Colab의 사용 제한과 정책을 확인하고, 사용 후 런타임 연결 해제 및 삭제를 실행하세요.\n")
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"name": NOTEBOOK.name, "private_outputs": True},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"},
                             "language_info": {"name": "python"}}}
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return notebook


if __name__ == "__main__":
    build()
    print("Generated model-only notebook and worker archive; existing notebooks are unchanged.")
