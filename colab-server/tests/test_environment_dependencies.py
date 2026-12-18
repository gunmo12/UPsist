"""Isolated environment dependency tests distinguishing API server vs Colab worker."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

# Explicitly documented transitive dependencies provided by pinned packages in requirements*.txt
_WORKER_TRANSITIVE = {
    "ctranslate2": "faster-whisper",
    "dotenv": "python-dotenv",
}
_API_TRANSITIVE = {
    "dotenv": "python-dotenv",
    "firebase_admin": "firebase-admin",
}


def _parse_requirements(path: Path) -> set[str]:
    names: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-r "):
            continue
        pkg = re.split(r"[=<>!~\[]", line, maxsplit=1)[0].strip().lower()
        if pkg:
            names.add(pkg)
            names.add(pkg.replace("-", "_"))
    return names


def _collect_imports(rel_paths: list[str]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    stdlib = set(sys.stdlib_module_names)
    third_party: dict[str, set[str]] = {}
    relative: dict[str, set[str]] = {}
    for rp in rel_paths:
        p = ROOT / rp
        if p.suffix != ".py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=rp)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib:
                        third_party.setdefault(top, set()).add(rp)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top not in stdlib:
                        third_party.setdefault(top, set()).add(rp)
                elif node.level >= 1 and node.module:
                    relative.setdefault(f"app/{node.module}.py", set()).add(rp)
    return third_party, relative


def test_worker_files_imports_declared_in_requirements_worker():
    from scripts.build_split_notebook import WORKER_FILES

    declared = _parse_requirements(ROOT / "requirements-worker.txt")
    third_party, relative = _collect_imports(WORKER_FILES)
    worker_py = set(WORKER_FILES)
    missing_rel = {mod: srcs for mod, srcs in relative.items() if mod not in worker_py}
    assert missing_rel == {}, f"Worker references missing internal modules: {missing_rel}"

    missing_third = {}
    for mod, srcs in third_party.items():
        mapped = _WORKER_TRANSITIVE.get(mod, mod).lower()
        if mod.lower() not in declared and mapped not in declared and mapped.replace("-", "_") not in declared:
            missing_third[mod] = sorted(srcs)
    assert missing_third == {}, f"Undeclared worker third-party imports: {missing_third}"


def test_cloud_run_api_imports_declared_in_requirements_txt():
    allowed_rel = [
        line[1:].strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.startswith("!app/") and line.endswith(".py")
    ]
    declared = _parse_requirements(ROOT / "requirements.txt")
    third_party, relative = _collect_imports(allowed_rel)
    allowed_set = set(allowed_rel)
    missing_rel = {mod: srcs for mod, srcs in relative.items() if mod not in allowed_set}
    assert missing_rel == {}, f"API image references modules excluded by .dockerignore: {missing_rel}"

    missing_third = {}
    for mod, srcs in third_party.items():
        mapped = _API_TRANSITIVE.get(mod, mod).lower()
        if mod.lower() not in declared and mapped not in declared and mapped.replace("-", "_") not in declared:
            missing_third[mod] = sorted(srcs)
    assert missing_third == {}, f"Undeclared API third-party imports: {missing_third}"


def test_isolated_worker_runs_alignment_and_boundary_refinement_without_api_packages():
    """Block API-only packages (librosa, httpx, firebase_admin, prosody_analysis, time_scale)
    so accidental dev venv installs cannot hide worker dependency gaps."""
    script = """
import importlib.abc
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import numpy as np

BLOCKED = {
    "librosa",
    "firebase_admin",
    "httpx",
    "app.prosody_analysis",
    "app.time_scale",
    "app.voice",
    "app.voice_api",
    "app.api_server",
    "app.audio_pipeline",
    "app.remote_model",
}

class BlockApiPackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if fullname in BLOCKED or top in BLOCKED:
            raise ModuleNotFoundError(f"Blocked API-only module: {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, BlockApiPackages())

from app import alignment
t = np.arange(16000, dtype=np.float32) / 16000.0
y = np.where((t >= 0.15) & (t <= 0.45), 0.25 * np.sin(2 * math.pi * 200.0 * t), 0.0).astype(np.float32)
rms = alignment._compute_speech_rms_10ms(y, sr=16000)
assert rms.size >= 50 and np.all(np.isfinite(rms))
refined = alignment._refine_word_spans_with_acoustics(y, [(0.24, 0.26)], ["aligned"], [], 1.0)
assert refined[0] is not None and refined[0][1] > refined[0][0]

class FakeCudaTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr)
    def __getitem__(self, item):
        return FakeCudaTensor(self.arr[item])
    def argmax(self, dim=-1):
        return FakeCudaTensor(np.argmax(self.arr, axis=dim))
    def __array__(self, dtype=None, copy=None):
        raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")
    def detach(self):
        return self
    def cpu(self):
        return SimpleNamespace(arr=self.arr, numpy=lambda: self.arr, __getitem__=lambda _s, idx: self.arr[idx])
    def float(self):
        return self

vocab = {"<pad>": 0, "|": 1, "아": 2, "니": 3}
logits = np.full((6, 4), -4.0, dtype=np.float64)
logits[1, 2] = 0.0
logits[4, 3] = 0.0
spans = alignment._decode_greedy_char_spans(FakeCudaTensor(logits), vocab, 0, 1)
assert [s[0] for s in spans] == ["아", "니"]
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated worker failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_isolated_worker_missing_scipy_reports_dependency_missing_safely():
    """Verify missing scipy classifies as dependency_missing without leaking paths or secrets."""
    script = """
import importlib.abc
import sys
import numpy as np
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

class BlockScipy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "scipy" or fullname.startswith("scipy."):
            raise ModuleNotFoundError("No module named 'scipy'", name="scipy")
        return None

sys.meta_path.insert(0, BlockScipy())

from app import alignment
vocab = {"<pad>": 0, "|": 1, "아": 2, "년": 3, "하": 4, "세": 5, "요": 6, "안": 7, "녕": 8}
scores = np.full((10, len(vocab)), -5.0, dtype=np.float64)
for idx, ch in enumerate(["안", "녕", "하", "세", "요"]):
    scores[idx + 1, vocab[ch]] = -0.01

class FakeArr:
    def __init__(self, arr):
        self.arr = np.asarray(arr)
    def __getitem__(self, item):
        return FakeArr(self.arr[item])
    def argmax(self, dim=-1):
        return FakeArr(np.argmax(self.arr, axis=dim))
    def detach(self):
        return self
    def cpu(self):
        return FakeArr(self.arr)
    def numpy(self):
        return self.arr
    def float(self):
        return self

class FakeTok:
    pad_token_id = 0
    word_delimiter_token_id = 1
    def get_vocab(self):
        return vocab

class FakeProc:
    tokenizer = FakeTok()
    def __call__(self, y, sampling_rate=16000, return_tensors="pt"):
        return {"input_values": y}
    def batch_decode(self, ids):
        return ["안녕하세요"]

class FakeModel:
    config = SimpleNamespace(conv_kernel=[10, 3, 3], conv_stride=[5, 2, 2])
    def __call__(self, **inputs):
        return SimpleNamespace(logits=FakeArr(scores[None, ...]))

sys.modules["torch"] = SimpleNamespace(
    Tensor=type("Tensor", (), {}),
    inference_mode=nullcontext,
    log_softmax=lambda t, dim=-1: FakeArr(t.arr - np.max(t.arr, axis=dim, keepdims=True)),
)
alignment.load_alignment = lambda: ((Path("/secret/model"), "a" * 40), FakeProc(), FakeModel())
import os
os.environ["UPSIST_ALIGNMENT_MODEL_PATH"] = "/secret/model"
y = np.full(32000, 0.1, dtype=np.float32)
res = alignment.align_local(y, "안녕하세요")
assert res.status == "failed", res
assert res.error_code == "dependency_missing", res
assert "/secret" not in res.reason and "Traceback" not in res.reason
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Missing scipy check failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
