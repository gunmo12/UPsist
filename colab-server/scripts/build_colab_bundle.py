import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "UPsist_Colab_Server.ipynb"
ARCHIVE = ROOT / "UPsist-Colab-Server.zip"
DRIVE_NOTEBOOK = ROOT / "UPsist_Colab_Drive_Server.ipynb"


def included_files() -> list[Path]:
    files = [ROOT / "requirements.txt", ROOT / "requirements-llm.txt", ROOT / "README.md"]
    files.extend(sorted((ROOT / "app").glob("*.py")))
    return files


def build_archive() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in included_files():
            archive.writestr(
                path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")
            )
    return buffer.getvalue()


def update_notebook(encoded: str) -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    notebook["cells"] = [{
        "cell_type": "markdown", "metadata": {},
        "source": ["# UPsist · T4 자체 LLM 서버\n",
                   "런타임 유형을 **T4 GPU**로 바꾸고 위에서부터 실행하세요.\n",
                   "**Qwen3.5-4B · 4비트 NF4 · FP16 · thinking 끄기 · 동시 추론 1개** 구성입니다.\n",
                   "DeepSeek 키나 ZIP 업로드가 필요 없습니다. 앱 접근 토큰은 자동 생성됩니다.\n",
                   "모델 첫 다운로드·로딩은 수분 걸릴 수 있습니다. 3번 셀에서 실제 GPU 교정을 검사합니다.\n",
                   "사용 후 **런타임 연결 해제 및 삭제**로 GPU 사용을 종료하세요.\n"],
    }]
    for path in sorted((ROOT / "scripts" / "colab_cells").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if path.name == "02_install.py":
            source = f"SERVER_ZIP_B64 = '{encoded}'\n" + source
        notebook["cells"].append({
            "cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": source.splitlines(keepends=True),
        })
    NOTEBOOK.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    archive = build_archive()
    ARCHIVE.write_bytes(archive)
    update_notebook(base64.b64encode(archive).decode("ascii"))
    update_drive_notebook(base64.b64encode(archive).decode("ascii"))
    print(f"updated: {ARCHIVE.name}, {NOTEBOOK.name}, {DRIVE_NOTEBOOK.name}")


def update_drive_notebook(encoded: str) -> None:
    cells = []

    def markdown(text: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})

    def code(source: str) -> None:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": source.splitlines(keepends=True)})

    markdown(
        "# UPsist · Google Drive 모델 서버\n\n"
        "Drive에 저장한 **Qwen3.5-4B**를 Colab 로컬 디스크로 복사한 뒤 T4 GPU에서 실행합니다.\n\n"
        "1. 이 노트북을 Colab에 업로드합니다.\n"
        "2. **런타임 → 런타임 유형 변경 → T4 GPU**를 선택합니다.\n"
        "3. 아래 **다섯 코드 셀을 위에서부터 실행**합니다. 기존 노트북 셀을 섞어 실행하지 마세요.\n"
        "4. 마지막 셀의 HTTPS 주소와 접근 토큰을 Flutter 앱에 입력합니다.\n\n"
        "모델 위치: **내 드라이브/UPsist/models/Qwen3.5-4B**. 파일이 없거나 불완전하면 중단하며, "
        "모델을 자동으로 다시 다운로드하지 않습니다. 서버 코드는 노트북 안에 포함되어 있습니다.\n\n"
        "모델 파일 복사는 새 런타임마다 필요합니다. 라이브러리 설치와 GPU 로딩도 다시 실행합니다. "
        "현재 런타임에 완전한 로컬 모델이 있으면 복사를 생략합니다.\n\n"
        "**토큰과 실행 출력을 공유하거나 Git에 저장하지 마세요.** 사용 후 런타임 연결을 해제하고 삭제하세요.\n"
    )
    steps = [
        ("1 · GPU 및 가상환경 준비", "colab_cells/01_environment.py"),
        ("2 · 서버 및 라이브러리 설치", "colab_cells/02_install.py"),
        ("3 · Drive 연결 및 모델 복사", "drive_cells/03_drive_model.py"),
        ("4 · 로컬 모델 로딩 및 서버 검사", "colab_cells/03_server.py"),
        ("5 · 앱 연결 주소 및 토큰 확인", "colab_cells/04_tunnel.py"),
    ]
    for title, relative in steps:
        markdown("## " + title + "\n")
        source = (ROOT / "scripts" / relative).read_text(encoding="utf-8")
        if relative.endswith("02_install.py"):
            source = f"SERVER_ZIP_B64 = '{encoded}'\n" + source
        elif relative.endswith("colab_cells/03_server.py"):
            source = ("if not globals().get('UPSIST_LOCAL_MODEL_PATH'):\n"
                      "    raise RuntimeError('먼저 3번 Drive 모델 준비 셀을 완료해 주세요.')\n\n") + source
        code(source)
    markdown(
        "## 문제가 생겼을 때\n\n"
        "- **Drive 연결 오류**: 3번 셀을 다시 실행합니다. 기존 Drive 폴더는 삭제하지 않습니다.\n"
        "- **모델 파일 없음/불완전**: Drive의 모델 폴더와 저장 완료 여부를 확인합니다. "
        "이 노트북은 서버 실행용이며 가중치를 다운로드하거나 Drive에 쓰지 않습니다.\n"
        "- **서버 로딩 지연**: 4번 셀에는 경과 시간과 새 로그만 표시됩니다. "
        "15분 초과 시 서버를 중지하고 마지막 로그를 표시합니다.\n"
        "- **음성 연습**: 최신 Flutter 앱과 연결하면 WAV 분석 API를 사용할 수 있습니다. "
        "사람 음성의 정확도나 기기 동작을 보장하는 검사는 아닙니다.\n"
    )
    document = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"name": DRIVE_NOTEBOOK.name},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"},
                             "language_info": {"name": "python"}}}
    for index, cell in enumerate(cells):
        cell["id"] = f"upsist-drive-{index:02d}"
    DRIVE_NOTEBOOK.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
