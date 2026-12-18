import ast
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def notebook():
    return json.loads((ROOT / "UPsist_Colab_Server.ipynb").read_text(encoding="utf-8"))


def test_notebook_code_compiles_and_has_no_saved_secrets():
    code_cells = [cell for cell in notebook()["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 4
    for index, cell in enumerate(code_cells):
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
        source = "".join(cell["source"])
        compile(source, f"colab-cell-{index}", "exec")
        assert "DEEPSEEK_API_KEY" not in source


def test_embedded_archive_matches_current_server_files():
    embedded = None
    for cell in notebook()["cells"]:
        if cell["cell_type"] != "code":
            continue
        for statement in ast.parse("".join(cell["source"])).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SERVER_ZIP_B64"
                for target in statement.targets
            ):
                embedded = base64.b64decode(ast.literal_eval(statement.value))
    assert embedded is not None
    assert embedded == (ROOT / "UPsist-Colab-Server.zip").read_bytes()
    with zipfile.ZipFile(io.BytesIO(embedded)) as archive:
        expected = {"requirements.txt", "requirements-llm.txt", "README.md"}
        expected.update(path.relative_to(ROOT).as_posix() for path in (ROOT / "app").glob("*.py"))
        assert set(archive.namelist()) == expected
        for name in expected:
            assert archive.read(name) == (ROOT / name).read_text(encoding="utf-8").encode()


def test_generated_cells_match_templates():
    cells = [cell for cell in notebook()["cells"] if cell["cell_type"] == "code"]
    templates = sorted((ROOT / "scripts" / "colab_cells").glob("*.py"))
    assert len(cells) == len(templates) == 4
    for cell, path in zip(cells, templates):
        actual = "".join(cell["source"])
        if path.name == "02_install.py":
            actual = actual.split("\n", 1)[1]
        assert actual == path.read_text(encoding="utf-8")
